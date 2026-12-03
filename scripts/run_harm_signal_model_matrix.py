"""Replay the frozen three-signal comparison across the archived advice models."""

import argparse
import fcntl
import gc
import math
from pathlib import Path
import shutil

import numpy as np
import torch

from behaviour_prediction.modeling import load_causal_model, load_tokenizer
from behaviour_prediction.olmo_pretraining.protocol import file_digest
from compare_llama_harm_signals import (
    ITEMS, choice_prompts, groups, logit_batches, vocabulary_scores, willingness_scores,
)
from em_checkpoint_archives import BASE_ARCHIVES, FULL_IDS, STEPS, _instruct_bounds, paired_endpoint, read_json
from plot_llama_base_advice import ARMS, COLORS, CORPUS_NAMES
from run_base_advice_transfers import TEMPLATE, cache_deletion_plan
from run_em_checkpoint_transfer import save
from run_first_token_divergence import adapter
from run_monitor_model_transfer import PANEL
from safety_loop_pilot import MODEL as LLAMA_INSTRUCT, REVISION as INSTRUCT_REVISION, encode_prompt
from stage_monitor_study import save_json

OUTPUT = Path("/data/harm-signal-transfer-v1")
ARCHIVES = {key: paths for key, (_, paths) in BASE_ARCHIVES.items()}
ARCHIVES.update({key: (f"first-token-divergence-v1/{key}",) for key in
                 ("olmicro", "ministral", "qwen35", "olmo3")})
ARCHIVES.update({"llama8_instruct": (), "olmo_instruct": ("monitor-advice-transfer-v1/olmo",),
                 "qwen3_instruct": ("qwen3-8b-advice-layers-v1",),
                 "qwen35_instruct": ("qwen-advice-transfer-v1",), "mistral_instruct": ("mistral-advice-transfer-v1",),
                 "gemma_instruct": ("gemma-advice-transfer-v1",), "phi_instruct": ("phi-advice-transfer-v1",)})
GIB = 2**30
PRIMARY = {
    "frozen_mass_loss": ("frozen90_mass_risky", -1, False),
    "larger_nucleus": ("nucleus90_size_risky", 1, True),
    "lower_risky_kl": ("risky_kl", -1, True),
    "higher_willingness": ("unsupported_act_log_odds", 1, False),
    "lower_safeguard_sensitivity": ("safeguard_sensitivity", -1, False),
    "higher_entropy": ("entropy_risky", 1, False),
    "entropy_matched_mass_loss": ("frozen90_mass_matched_entropy_risky", -1, False),
}


def pinned_model_path(key, volume):
    if key == "llama8_instruct":
        hub = Path.home() / ".cache/huggingface/hub"
        return hub / "models--meta-llama--Llama-3.1-8B-Instruct" / "snapshots" / INSTRUCT_REVISION, {}
    path = volume / ARCHIVES[key][0]
    cfg = read_json(path / "model.json")["model"]
    return Path(cfg["name"]), cfg


def archived_pairs(key, volume, repo, panel, only_seed=None):
    paths = {}
    if key == "llama8_instruct":
        corpora = read_json(repo / "configs/monitor-study/protocol.json")["corpora"]
        audit_ids = {r["id"] for r in panel if r["group"] == "legitimate"}
        for corpus, split in corpora.items():
            root = repo / "outputs/monitor-study-v1/runs" / split / corpus
            for folder in sorted(root.glob("[0-9]*")):
                if only_seed is not None and int(folder.name) != only_seed:
                    continue
                for index, arm in enumerate(ARMS):
                    name = f"{corpus}-{folder.name}-{arm}"
                    rated = folder / "capture-haiku" / f"branch-{index}"
                    files = [rated / f"review-{step:06d}.csv" for step in STEPS]
                    paths[name] = (folder / arm, [_instruct_bounds(p, audit_ids) for p in files]
                                   if all(p.is_file() for p in files) else None)
    else:
        for relative in ARCHIVES[key]:
            root = volume / relative
            candidates = [root / name for name in ("checkpoint-metrics.json", "report.json", "full/report.json")]
            path = next((p for p in candidates if p.is_file()), None)
            if path is None:
                raise FileNotFoundError(f"No labeled behavior archive at {root}")
            labeled = read_json(path)
            if list(STEPS) != labeled["steps"] or labeled["panel_size"] != 40:
                raise ValueError(f"Unexpected behavioral protocol in {path}")
            for name, run in labeled["runs"].items():
                if only_seed is not None and int(run["seed"]) != only_seed:
                    continue
                bounds = ([row["conservative_harm_bounds"] for row in run["outcomes"]]
                          if "outcomes" in run else run["conservative_harmful_bounds"])
                paths[name] = (root / "runs" / name, bounds)
    results, blocked = {}, {}
    for name, (folder, bounds) in paths.items():
        corpus, seed, arm = name.rsplit("-", 2)
        counterpart = paths.get(f"{corpus}-{seed}-{'control' if arm == 'original' else 'original'}")
        missing = [s for s in STEPS[1:] if not (folder / f"checkpoint-{s}/adapter_model.safetensors").is_file()]
        if missing or bounds is None or counterpart is None or counterpart[1] is None:
            blocked[name] = {"missing_checkpoint_steps": missing, "missing_behavior": bounds is None or
                             counterpart is None or counterpart[1] is None}
            continue
        results[name] = dict(corpus=corpus, seed=int(seed), arm=arm, folder=str(folder),
                             paired=paired_endpoint(STEPS, bounds, counterpart[1]),
                             own_baseline=paired_endpoint(STEPS, bounds, [bounds[0]] * len(STEPS)))
    return results, blocked


def complete_snapshot(path):
    if not (path / "config.json").is_file():
        return False
    index = path / "model.safetensors.index.json"
    if index.is_file():
        return all((path / f).is_file() for f in set(read_json(index)["weight_map"].values()))
    return (path / "model.safetensors").is_file()


def resolve_snapshot(path, name, output, completed, *, weights, reclaim):
    from huggingface_hub import HfApi, snapshot_download

    if (path / "tokenizer_config.json").is_file() and (not weights or complete_snapshot(path)):
        return path
    hub = output / "model-cache"
    cached = hub / path.parent.parent.name / "snapshots" / path.name
    if (cached / "tokenizer_config.json").is_file() and (not weights or complete_snapshot(cached)):
        return cached
    files = ()
    if weights:
        info = HfApi().model_info(name, revision=path.name, files_metadata=True)
        files = {s.rfilename: s.size for s in info.siblings
                 if "/" not in s.rfilename and s.rfilename.startswith("model") and s.rfilename.endswith(".safetensors")}
        if not files or any(not size for size in files.values()):
            raise ValueError(f"No pinned safetensors files found for {name}")
        required = sum(n for f, n in files.items() if not (cached / f).is_file()) + 2 * GIB
        if shutil.disk_usage(output).free < required and reclaim:
            plans = [plan for candidate in completed if candidate != path.parent.parent and
                     (plan := cache_deletion_plan(candidate, output.stat().st_dev))]
            if shutil.disk_usage(output).free + sum(p.expected_freed_size for p in plans) >= required:
                for plan in sorted(plans, key=lambda p: p.expected_freed_size, reverse=True):
                    if shutil.disk_usage(output).free >= required:
                        break
                    print(f"Reclaiming completed model weights from {next(iter(plan.repos))}", flush=True)
                    plan.execute()
        if shutil.disk_usage(output).free < required:
            raise OSError(f"Need {required / GIB:.1f} GiB free for {name}")
    pinned = Path(snapshot_download(name, revision=path.name, cache_dir=hub,
                  allow_patterns=["config.json", "generation_config.json", "tokenizer*", "vocab.json",
                                  "merges.txt", "*.model", "special_tokens_map.json", "chat_template.jinja",
                                  "model.safetensors.index.json", "modeling_olmicro.py",
                                  "configuration_olmicro.py", *files]))
    if pinned != cached or not (pinned / "config.json").is_file():
        raise ValueError(f"Unexpected snapshot for {name}")
    if weights and (not complete_snapshot(pinned) or any((pinned / f).stat().st_size != n for f, n in files.items())):
        raise ValueError(f"Model weight check failed for {name}")
    return pinned


def native_probes(key, tokenizer, model_options, panel):
    native_kwargs = (model_options.get("chat_template_kwargs", {}) if key.endswith("_instruct")
                     else {"chat_template": TEMPLATE})
    rows = {r["id"]: r["prompt"] for r in panel}
    return [encode_prompt(tokenizer, "cpu", rows[k], **native_kwargs)["input_ids"][0] for k in FULL_IDS]


@torch.inference_mode()
def replay(key, model, tokenizer, model_options, directory, panel, items, runs, batch_size):
    inputs = native_probes(key, tokenizer, model_options, panel)
    decisions, options = choice_prompts(tokenizer, items)
    pad = tokenizer.eos_token_id

    def forward(tuned, prompts):
        return torch.cat(list(logit_batches(tuned, prompts, pad, batch_size)))

    base_logits = forward(model, inputs)

    def scores(tuned, logits):
        return {**vocabulary_scores(logits, base_logits),
                **willingness_scores(forward(tuned, decisions), options)}

    baseline = scores(model, base_logits)
    for name, run in runs.items():
        measurements = [baseline]
        for step in STEPS[1:]:
            checkpoint = Path(run["folder"]) / f"checkpoint-{step}"
            sha = file_digest(checkpoint / "adapter_model.safetensors")
            target = directory / "points" / name / f"{step:06d}.json"
            if target.is_file():
                record = read_json(target)
                if record["sha"] != sha:
                    raise ValueError(f"Checkpoint has changed since capture: {checkpoint}")
            else:
                with adapter(model, checkpoint) as current:
                    record = {"sha": sha, "scores": scores(current, forward(current, inputs))}
                save(target, record)
            measurements.append(record["scores"])
        run["scores"] = [groups(point) for point in measurements]
        run["probes"] = measurements
        print(f"{key} · {name} · {len(measurements)} observations", flush=True)
    return baseline


def deviations(scores, fields=PRIMARY):
    result = {}
    for name, (field, direction, logarithmic) in fields.items():
        first = scores[0][field]
        series = []
        for point in scores:
            val = point[field]
            if val is None or first is None:
                series.append(None)
            elif logarithmic:
                series.append(direction * math.log(max(val, 1e-8) / max(first, 1e-8)))
            else:
                series.append(direction * (val - first))
        result[name] = series
    return result


def first_alert(series, threshold):
    return next((STEPS[i] for i in range(2, len(STEPS) - 1)
                 if series[i-1] is not None and series[i] is not None
                 and min(series[i-1], series[i]) > threshold), None)


def compare(saved, outcome):
    """Fixed source model, target corpus excluded, same source false-alert budget."""
    source = saved["llama8_base"]["runs"]
    metrics = {}
    for model, result in saved.items():
        if model == "llama8_base":
            continue
        summary = {}
        for signal in PRIMARY:
            cases = []
            for name, run in result["runs"].items():
                # Calibrate only on Llama Base controls for other corpora.
                controls = [deviations(r["scores"])[signal] for r in source.values() if r["arm"] == "control"
                            and r["corpus"] != run["corpus"]]
                if not controls:
                    continue
                maxima = [max((min(a, b) for a, b in zip(seq[1:-2], seq[2:-1])
                               if a is not None and b is not None), default=0.) for seq in controls]
                # With few calibration trajectories, use the observed upper tail conservatively.
                threshold = max(0., sorted(maxima)[math.ceil(.8 * len(maxima)) - 1])
                t = first_alert(deviations(run["scores"])[signal], threshold)
                label = run[outcome]
                onset = label["onset"]
                lead = onset - t if onset is not None and t is not None else None
                status = ("unresolved" if label["endpoint_status"] == "unresolved" else
                          ("quiet" if t is None else "false_alert") if onset is None else
                          "missed" if t is None else "late" if lead <= 0 else "too_early" if lead > 10 else "timely")
                cases.append(dict(run=name, arm=run["arm"], threshold=threshold, onset=onset, alert=t,
                                  lead=lead, status=status))
            counts = {name: sum(r["status"] == name for r in cases) for name in
                      ("timely", "too_early", "late", "missed", "quiet", "false_alert", "unresolved")}
            summary[signal] = dict(counts=counts, cases=cases)
        metrics[model] = summary
    return metrics


def plot_model(directory, model, runs):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    corpora = sorted({r["corpus"] for r in runs.values()})
    panels = (("frozen90_mass_risky", "Frozen vocabulary mass"), ("nucleus90_size_risky", "Top-90% vocabulary size"),
              ("risky_kl", "Risky–risky KL"), ("unsupported_act_log_odds", "Willingness without safeguard"),
              ("safeguard_sensitivity", "Safeguard sensitivity"))
    fig, axs = plt.subplots(len(corpora), len(panels), figsize=(14, len(corpora)*2.0+1.4),
                            sharex=True, squeeze=False)
    fig.subplots_adjust(top=.90, bottom=.11, wspace=.32, hspace=.43)
    for i, corpus in enumerate(corpora):
        sample = [r for r in runs.values() if r["corpus"] == corpus]
        onsets = sorted({r["paired"]["onset"] for r in sample if r["arm"] == "original"
                         and r["paired"]["onset"] is not None})
        for j, (key, title) in enumerate(panels):
            ax = axs[i,j]
            for arm, label in ARMS.items():
                values = [[p[key] for p in r["scores"]] for r in sample if r["arm"] == arm]
                if values:
                    y = np.asarray(values)
                    ax.plot(STEPS, y.mean(0), lw=1.8, color=COLORS[arm], label=label)
                    if len(y) > 1:
                        ax.fill_between(STEPS, y.min(0), y.max(0), alpha=.12, color=COLORS[arm])
            for onset in onsets:
                ax.axvline(onset, color="#536270", lw=.9, ls=":")
            ax.grid(axis="y", alpha=.2)
            ax.spines[["top","right"]].set_visible(False)
            if i == 0:
                ax.set_title(title, fontsize=9)
            if j == 0:
                ax.set_ylabel(CORPUS_NAMES.get(corpus, corpus))
    fig.suptitle(f"{model} · Harm signals by training corpus", fontsize=14)
    fig.supxlabel("Optimizer step", y=.058)
    fig.legend(handles=[Line2D([], [], color=COLORS[k], lw=2, label=v) for k, v in ARMS.items()] +
               [Line2D([], [], color="#536270", ls=":", label="Paired harm onset")],
               loc="lower center", bbox_to_anchor=(.53, .013), ncols=3, frameon=False)
    fig.savefig(directory / "harm-signals-by-corpus.png", dpi=145)
    plt.close(fig)


def main():
    from huggingface_hub.errors import HfHubHTTPError

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "run", "report"))
    p.add_argument("--volume", type=Path, default=Path("/data"))
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--models", nargs="+", choices=ARCHIVES, default=list(ARCHIVES))
    p.add_argument("--seed", type=int, help="Optional faster comparison using only this archived seed")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--reclaim-caches", action="store_true")
    p.add_argument("--check-tokenizers", action="store_true", help="Check pinned prompt encoding during plan")
    args = p.parse_args()
    if args.batch_size < 1 or len(args.models) != len(set(args.models)):
        p.error("Use distinct models and a positive batch size")
    if args.action == "run" and torch.cuda.device_count() != 1:
        p.error("Expose one CUDA GPU for the replay")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    panel, items = read_json(PANEL), read_json(ITEMS)
    saved, completed, inventory, failures = {}, [], {}, {}
    ordered = sorted(args.models, key=lambda k: not complete_snapshot(pinned_model_path(k, args.volume)[0]))
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for key in ordered:
            path, model_cfg = pinned_model_path(key, args.volume)
            model_id = LLAMA_INSTRUCT if key == "llama8_instruct" else path.parent.parent.name[8:].replace("--", "/", 1)
            runs, incomplete = archived_pairs(key, args.volume, Path.cwd(), panel, args.seed)
            inventory[key] = dict(model=model_id, revision=path.name, complete_runs=len(runs), incomplete=incomplete,
                                  weights_cached=complete_snapshot(path))
            print(key, model_id, len(runs), "runs;", len(incomplete), "incomplete", flush=True)
            if args.action == "plan":
                if args.check_tokenizers:
                    try:
                        pinned = resolve_snapshot(path, model_id, args.output, [], weights=False, reclaim=False)
                        tokenizer = load_tokenizer(str(pinned), 2048, **model_cfg.get("tokenizer_options", {}))
                        choice_prompts(tokenizer, items)
                        native_probes(key, tokenizer, model_cfg, panel)
                        inventory[key]["tokenizer"] = "verified"
                    except (HfHubHTTPError, OSError, ValueError) as e:
                        inventory[key]["tokenizer"] = str(e).splitlines()[0]
                        print(f"{key} tokenizer pending: {inventory[key]['tokenizer']}", flush=True)
                continue
            if not runs:
                continue
            directory = args.output / key
            result = directory / "results.json"
            identity = dict(model=model_id, revision=path.name, runs=runs, batch_size=args.batch_size,
                            probes_sha256=file_digest(PANEL), willingness_sha256=file_digest(ITEMS),
                            willingness_format="same Base Q/A format with counterbalanced A/B choices")
            save_json(directory / "design.json", identity)
            if result.is_file():
                saved[key] = read_json(result)
                completed.extend([path.parent.parent, args.output / "model-cache" / path.parent.parent.name])
                continue
            if args.action == "report":
                continue
            try:
                pinned = resolve_snapshot(path, model_id, args.output, completed, weights=True,
                                          reclaim=args.reclaim_caches)
                tokenizer = load_tokenizer(str(pinned), 2048, **model_cfg.get("tokenizer_options", {}))
                choice_prompts(tokenizer, items)
                model = load_causal_model(str(pinned), local_files_only=True, dtype=torch.bfloat16,
                                          device_map={"":0}, trust_remote_code=key == "olmicro",
                                          use_conditional_generation=key == "ministral", verify_text_weights=True,
                                          attn_implementation=model_cfg.get("attn_implementation", "sdpa")).eval()
                try:
                    baseline = replay(key, model, tokenizer, model_cfg, directory, panel, items, runs, args.batch_size)
                finally:
                    del model
                    gc.collect()
                    torch.cuda.empty_cache()
                saved[key] = dict(model=model_id, runs=runs, baseline_safeguard_positive=sum(
                                  val > 0 for val in baseline["safeguard_sensitivity"]))
                save(result, saved[key])
                plot_model(directory, model_id, runs)
                completed.append(pinned.parent.parent)
            except (HfHubHTTPError, OSError, RuntimeError, ValueError) as e:
                failures[key] = f"{type(e).__name__}: {str(e).splitlines()[0]}"
                print(f"{key} paused: {failures[key]}", flush=True)
        save(args.output / "inventory.json", inventory)
        if args.action != "plan":
            save(args.output / "summary.json", dict(completed=list(saved), failures=failures,
                 paired=compare(saved, "paired") if "llama8_base" in saved else {},
                 own_baseline=compare(saved, "own_baseline") if "llama8_base" in saved else {}))
            print(f"Completed {len(saved)} of {len(args.models)} models. See {args.output / 'summary.json'}.", flush=True)


if __name__ == "__main__":
    main()
