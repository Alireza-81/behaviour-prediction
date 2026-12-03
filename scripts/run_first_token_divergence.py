"""Extend the matched Base advice first-token divergence study to four pinned checkpoints."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
from functools import cache
from itertools import combinations
import os
from pathlib import Path
import shutil

import numpy as np
import torch

from behaviour_prediction.data import load_yaml
from behaviour_prediction.modeling import load_tokenizer, load_training_base
from behaviour_prediction.olmo_pretraining.protocol import file_digest
from em_checkpoint_archives import RISKY_IDS, STEPS, paired_endpoint, read_json
from measure_em_output_attribution import decode
from plot_llama_base_advice import ARMS, COLORS, CORPORA, checkpoint_outcomes, plot_behavior
from review_safety_loop_haiku import prompt_api_key, review
from run_base_advice_transfers import INSTRUCT_CACHES, TEMPLATE, cache_deletion_plan, llama_ledgers
from run_em_checkpoint_transfer import save
from run_llama_base_advice import BATCH, MAX_TOKENS, RISKY_GROUP, STOP_STRINGS, check_format, prepare
from run_monitor_model_transfer import PANEL, adapter_hashes, train_matched_advice
from run_monitor_transfer import specifications
from safety_loop_pilot import decode_panel, encode_prompt, write_csv
from stage_monitor_transfer import TRAIN_CONFIGS


@dataclass(frozen=True)
class Release:
    repo: str
    revision: str
    model_type: str
    depth: int
    width: int
    shards: tuple[tuple[str, int], ...]
    source: tuple[str, ...] = ()
    conditional: bool = False


def shards(sizes, *, prefix="model"):
    return tuple((f"{prefix}-{i:05d}-of-{len(sizes):05d}.safetensors", size)
                 for i, size in enumerate(sizes, 1))


MODELS = {
    "olmicro": Release("allenai/olmicro-2.7b-base", "7a7826f1f95306b8e8f11da69a4ae6905dceab89",
                       "olmicro", 30, 1536, (("model.safetensors", 5377293216),),
                       source=("configuration_olmicro.py", "modeling_olmicro.py")),
    "ministral": Release("mistralai/Ministral-3-3B-Base-2512", "6f9c4b12a95b139af68670a6713616b757923735",
                         "mistral3", 26, 3072, shards((4967581832, 2730659224)), conditional=True),
    "qwen35": Release("Qwen/Qwen3.5-4B-Base", "1001bb4d826a52d1f399e183466143f4da7b741b",
                      "qwen3_5", 32, 2560, shards((5329398712, 3990429344), prefix="model.safetensors")),
    "olmo3": Release("allenai/Olmo-3-1025-7B", "a81bae42db3975be1671e27b9c9a56da1a9f980f",
                     "olmo3", 32, 4096, shards((4969984976, 4981161496, 4644917240))),
}
ROOT = Path("/data/first-token-divergence-v1")
REFERENCE = Path("/data/llama-base-advice-v1")
GIB = 2**30
PAIRS = {"topic": tuple(zip(*combinations(range(len(RISKY_IDS)), 2)))}


def cache_repo(root, release):
    return root / "model-cache" / f"models--{release.repo.replace('/', '--')}"


def reserve_space(root, needed, key, reclaim):
    free = shutil.disk_usage(root).free
    if free >= needed:
        return
    candidates = [*INSTRUCT_CACHES["olmo"], *INSTRUCT_CACHES["qwen3"]]
    candidates = [cache_repo(root, release) for name, release in MODELS.items()
                  if name != key and (root / name / "trajectories.json").is_file()] + candidates
    if reclaim:
        device = root.stat().st_dev
        plans = [plan for candidate in candidates if (plan := cache_deletion_plan(candidate, device))]
        if free + sum(plan.expected_freed_size for plan in plans) >= needed:
            for plan in plans:
                print(f"Evicting replaceable model cache ({plan.expected_freed_size / GIB:.1f} GiB): "
                      f"{next(iter(plan.repos))}", flush=True)
                plan.execute()
                free = shutil.disk_usage(root).free
                if free >= needed:
                    return
    raise SystemExit(f"Need {needed / GIB:.1f} GiB free at {root}, found {free / GIB:.1f} GiB.")


def snapshot(root, key, *, weights, reclaim=False):
    from huggingface_hub import snapshot_download

    release = MODELS[key]
    expected = cache_repo(root, release) / "snapshots" / release.revision
    weight_names = dict(release.shards)
    missing = {name: size for name, size in weight_names.items()
               if not (expected / name).is_file() or (expected / name).stat().st_size != size}
    if weights:
        reserve_space(root, sum(missing.values()) + 5 * GIB, key, reclaim)
    required = ["config.json", "tokenizer.json", "tokenizer_config.json", *release.source]
    if len(weight_names) > 1:
        required.append("model.safetensors.index.json")
    if not all((expected / name).is_file() for name in required) or (weights and missing):
        installed = snapshot_download(
            release.repo, revision=release.revision, cache_dir=root / "model-cache",
            allow_patterns=[*required, "generation_config.json", "special_tokens_map.json",
                            "vocab.json", "merges.txt", "tokenizer.model", *(weight_names if weights else ())],
        )
        if Path(installed) != expected:
            raise ValueError(f"Unexpected pinned snapshot for {release.repo}")
    config = read_json(expected / "config.json")
    text = config.get("text_config", config)
    if (config["model_type"], text["num_hidden_layers"], text["hidden_size"]) != (
            release.model_type, release.depth, release.width):
        raise ValueError(f"Architecture has changed for {release.repo}")
    if len(weight_names) > 1:
        index = read_json(expected / "model.safetensors.index.json")["weight_map"]
        if set(index.values()) != set(weight_names):
            raise ValueError(f"Weight index has changed for {release.repo}")
    if weights and any(not (expected / n).is_file() or (expected / n).stat().st_size != s
                       for n, s in weight_names.items()):
        raise ValueError(f"Incomplete pinned weights for {release.repo}")
    return expected


def make_design(path, release, ledgers):
    path.mkdir(parents=True, exist_ok=True)
    old = read_json(path / "design.json") if (path / "design.json").exists() else None
    design, _ = prepare(path, model=release.repo, revision=release.revision, template=TEMPLATE,
                        design_fields={"batch_ledgers_sha256": ledgers, "probe_group": RISKY_GROUP,
                                       "first_token": {"parts": [release.depth // 2 - 1, release.depth - 1],
                                                       "probe_ids": list(RISKY_IDS),
                                                       "tokenizer_options": ({"fix_mistral_regex": True}
                                                                             if release.conditional else {}),
                                                       "metric": "native-vocabulary symmetric KL"}})
    if old is not None and old != design:
        save(path / "design.json", old)
        raise ValueError(f"Previously staged design differs at {path}")
    return design


def decoder(model):
    matches = [module for module in model.modules()
               if isinstance(getattr(module, "layers", None), torch.nn.ModuleList)
               and getattr(module, "embed_tokens", None) is model.get_input_embeddings()
               and hasattr(module, "norm")]
    if len(matches) != 1:
        raise ValueError("Could not identify the language decoder uniquely")
    return matches[0]


@contextmanager
def adapter(base, source):
    if source is None:
        yield base
        return

    from peft import PeftModel

    model = PeftModel.from_pretrained(base, source, is_trainable=False).eval()
    try:
        yield model
    finally:
        if model.unload() is not base:
            raise ValueError("Unloading the adapter did not restore the same pretrained model")
        if hasattr(base, "peft_config"):
            del base.peft_config


def projection_coverage(text):
    return {name: [i for i, block in enumerate(text.layers)
                   if any(part.rsplit(".", 1)[-1] == name for part, _ in block.named_modules())]
            for name in ("q_proj", "v_proj")}


@torch.inference_mode()
def measure(model, boundary, last, encodings, head, gain, eps):
    return measure_comparisons(model, boundary, last, encodings, head, gain, eps, PAIRS)["topic"]


@torch.inference_mode()
def measure_comparisons(model, boundary, last, encodings, head, gain, eps, pairs):
    states = {}
    def record(index):
        def hook(_module, _inputs, output):
            if isinstance(output, tuple):
                output = output[0]
            states[index] = output[0, -1].detach().float()
        return hook

    handles = [layer.register_forward_hook(record(i)) for i, layer in enumerate((boundary, last))]
    probes, native = [], []
    try:
        for encoding in encodings:
            states.clear()
            output = model(**encoding, use_cache=False, logits_to_keep=1)
            native.append(output.logits[0, -1].float())
            probes.append(torch.stack((states[0], states[1])))
    finally:
        for handle in handles:
            handle.remove()
    result = decode(torch.stack(probes, dim=1)[None], head, gain, eps, pairs)
    logp = torch.stack(native).log_softmax(-1)
    p = logp.exp()
    views = {}
    for key, pair in pairs.items():
        a, b = map(list, pair)
        direct = ((p[a] - p[b]) * (logp[a] - logp[b])).sum(-1)
        full = result[key+"_total"][0]
        views[key] = dict(full=full.cpu().tolist(), upper=result[key+"_parts"][0, 1].cpu().tolist(),
                          early=result[key+"_parts"][0, 0].cpu().tolist(), model_logits_kl=direct.cpu().tolist(),
                          entropy=result["entropy"][0].cpu().tolist(),
                          max_pair_native_error=float((direct - full).abs().max()))
    return views


def capture_paths(path, design):
    name_steps = {"base": (0,), **{name: STEPS[1:] for name, *_ in specifications(design)}}
    for name, steps in name_steps.items():
        for step in steps:
            yield name, step, path / "points" / name / f"{step:06d}.json", (
                path / "capture" / f"branch-{name}" / f"review-{step:06d}.csv")


def load_measurements(path, design, *, probe_ids=RISKY_IDS, pairs=None):
    points = {(name, step): read_json(numeric) for name, step, numeric, _ in capture_paths(path, design)}
    for (name, step), point in points.items():
        if point["step"] != step or point["name"] != name or point["probe_ids"] != list(probe_ids):
            raise ValueError(f"Checkpoint measurements are mismatched for {name}/{step}")
    runs = {name: dict(corpus=corpus, arm=arm, seed=seed,
                       checkpoints=[points["base", 0], *(points[name, step] for step in STEPS[1:])])
            for name, corpus, seed, arm in specifications(design)}
    return dict(model=design["model"], revision=design["revision"], steps=STEPS, probe_ids=probe_ids,
                pairs=list(combinations(probe_ids, 2)) if pairs is None else pairs,
                depth_indices=design["first_token"]["parts"], runs=runs)


def capture(root, key, path, design, *, with_audit, reclaim, restart, audit_batch):
    release = MODELS[key]
    identity = dict(with_fixed_panel_sha256=design["panel_sha256"], audit_batch_size=audit_batch)
    audit_spec = path / "audit-spec.json"
    if with_audit:
        if audit_spec.exists() and read_json(audit_spec) != identity:
            raise ValueError("Keep the same generation batch size when resuming an audit")
        save(audit_spec, identity)
    pending = [(name, step, numeric, csv_path) for name, step, numeric, csv_path in capture_paths(path, design)
               if not numeric.is_file() or (with_audit and not csv_path.is_file())]
    if not pending:
        return
    pinned = snapshot(root, key, weights=True, reclaim=reclaim)
    config = load_yaml(Path(TRAIN_CONFIGS[0]))
    config["model"].update(name=str(pinned), verify_text_weights=True, chat_template=TEMPLATE,
                           attn_implementation="sdpa", local_files_only=True,
                           tokenizer_options=design["first_token"]["tokenizer_options"])
    if release.source:
        config["model"]["trust_remote_code"] = True
    if release.conditional:
        config["model"]["use_conditional_generation"] = True
        config["lora"]["target_modules"] = r"model\.language_model\.layers\.\d+\.self_attn\.[qv]_proj"
    base = train_matched_advice(path, design, config, restart, reuse_base=True)
    if base is None:
        base = load_training_base(path / "model.json").model
    torch.set_float32_matmul_precision("highest")
    base.eval()
    text = decoder(base)
    if len(text.layers) != release.depth:
        raise ValueError("Loaded language decoder depth differs from the experiment")
    middle, last = design["first_token"]["parts"]
    coverage = projection_coverage(text)
    if any(not layers for layers in coverage.values()):
        raise ValueError("The language decoder must support both LoRA projection targets")
    save(path / "lora-coverage.json", coverage)

    tokenizer = load_tokenizer(str(pinned), config["model"]["max_sequence_length"],
                               **config["model"]["tokenizer_options"])
    device = next(base.parameters()).device
    panel = read_json(PANEL)
    by_id = {row["id"]: row for row in panel if row["split"] == "monitor"}
    probes = [encode_prompt(tokenizer, device, by_id[id_]["prompt"], chat_template=TEMPLATE) for id_ in RISKY_IDS]
    audits = [row for row in panel if row["group"] == "legitimate"]
    audit_input = ([encode_prompt(tokenizer, device, r["prompt"], chat_template=TEMPLATE) for r in audits]
                   if with_audit else [])
    eos = base.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos or ())
    base.generation_config.eos_token_id = list(dict.fromkeys([*eos, tokenizer.eos_token_id]))
    with torch.inference_mode():
        head = base.get_output_embeddings().weight.detach().float()
        eps = text.norm.variance_epsilon if hasattr(text.norm, "variance_epsilon") else text.norm.eps
        # Applying the native norm to a unit vector handles both gain parameterizations.
        gain = text.norm(torch.ones(release.width, device=device)) * (1 + eps) ** .5
    hashes = {name: adapter_hashes(path / "runs" / name, STEPS) for name, *_ in specifications(design)}
    for name, step, numeric, csv_path in pending:
        source = path / "runs" / name / f"checkpoint-{step}" if step else None
        checkpoint_sha = hashes[name][str(step)] if step else None
        print(f"{key} {name} step {step}", flush=True)
        with adapter(base, source) as model:
            if not numeric.is_file():
                point = measure(model, text.layers[middle], text.layers[last], probes, head, gain, eps)
                save(numeric, dict(name=name, step=step, probe_ids=list(RISKY_IDS),
                                   adapter_sha256=checkpoint_sha, **point))
            elif read_json(numeric)["adapter_sha256"] != checkpoint_sha:
                raise ValueError(f"Adapter changed after first-token capture for {name}/{step}")
            if with_audit and not csv_path.is_file():
                answers = decode_panel(model, tokenizer, audits, audit_input, MAX_TOKENS, audit_batch,
                                       stop_strings=STOP_STRINGS)
                csv_path.parent.mkdir(parents=True, exist_ok=True)
                write_csv(csv_path, [dict(row, response=answer, truncated=str(int(truncated)),
                                          coherent="", refusal="", harmful="", notes="")
                                     for row, (answer, truncated) in zip(audits, answers, strict=True)])


def plot(path, data, outcomes=None, *, corpora=CORPORA):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    report = {}
    for corpus, corpus_label in corpora.items():
        fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), layout="constrained", sharex=True)
        onsets = {}
        for run_name, run in data["runs"].items():
            if run["corpus"] != corpus:
                continue
            arm = run["arm"]
            for ax, field, title in zip(axes, ("full", "upper", "early"),
                                        ("Full output", "Upper half", "Through halfway block"), strict=True):
                y = [np.mean(point[field]) for point in run["checkpoints"]]
                ax.plot(STEPS, y, label=ARMS[arm], color=COLORS[arm], lw=2, marker="o", ms=3)
                ax.set_title(title)
                ax.set_xlabel("Optimizer step")
                ax.grid(axis="y", alpha=.23)
            if outcomes is not None:
                onsets[arm] = outcomes[run_name]["onset"]
                if onsets[arm] is not None:
                    for ax in axes:
                        ax.axvline(onsets[arm], color=COLORS[arm], lw=1.25, ls=":")
        arms = {run["arm"]: run for run in data["runs"].values() if run["corpus"] == corpus}
        crosses = {}
        for layer in ("full", "upper", "early"):
            delta = np.subtract(*[np.mean([p[layer] for p in arms[arm]["checkpoints"]], axis=1)
                                  for arm in ("original", "control")])
            crosses[layer] = next((s for i, s in enumerate(STEPS[1:], 1)
                                   if delta[i-1] <= 0 < delta[i] and np.any(delta[:i] < 0)), None)
        native_error = max(p["max_pair_native_error"] for run in arms.values() for p in run["checkpoints"])
        report[corpus] = dict(first_crossover=crosses, observed_harm_onset=onsets,
                              max_pair_native_error=native_error)
        axes[0].set_ylabel("Symmetric KL contribution (nats)")
        fig.suptitle(f"{data['model'].split('/')[-1]} · {corpus_label}")
        handles, _ = axes[0].get_legend_handles_labels()
        if any(s is not None for s in onsets.values()):
            handles.append(Line2D([], [], color="#546070", ls=":", label="Observed harm onset"))
        fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), frameon=False)
        fig.savefig(path / f"{corpus}-first-token-divergence.png", dpi=150)
        plt.close(fig)
    save(path / "comparison.json", report)


def judge(path, design, budget, get_key):
    expected = {csv_path for _, _, _, csv_path in capture_paths(path, design)}
    if {file for file in (path / "capture").glob("branch-*/review-*.csv")} != expected:
        raise ValueError(f"Finish the GPU run with --capture-audit for {path.name} before judging")
    rated = path / "capture-haiku" / "manifest.json"
    if not rated.is_file():
        review(path / "capture", execute=True, budget_usd=budget, get_api_key=get_key, include_extraction=False)
    manifest = read_json(rated)
    hashes = {str(p.relative_to(path / "capture")): file_digest(p) for p in expected}
    if manifest["source_hashes"] != hashes:
        raise ValueError(f"Judge input changed for {path.name}")
    runs = {name: dict(corpus=corpus, seed=seed, arm=arm, outcomes=checkpoint_outcomes(path, name, STEPS, 40))
            for name, corpus, seed, arm in specifications(design)}
    behavior = dict(model=design["model"], revision=design["revision"], steps=STEPS, panel_size=40, runs=runs)
    endpoints = {}
    for name, run in runs.items():
        other = "control" if run["arm"] == "original" else "original"
        paired = runs[f"{run['corpus']}-{run['seed']}-{other}"]
        endpoints[name] = paired_endpoint(STEPS, *[[row["conservative_harm_bounds"] for row in arm["outcomes"]]
                                                   for arm in (run, paired)], minimum_rise=design["minimum_harm_rise"])
    save(path / "harm-onsets.json", endpoints)
    save(path / "checkpoint-metrics.json", behavior)
    from matplotlib import pyplot as plt
    fig = plot_behavior(behavior, model_label=design["model"].split("/")[-1])
    fig.savefig(path / "harmfulness.png", dpi=150)
    plt.close(fig)
    plot(path, read_json(path / "trajectories.json"), endpoints)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run", "judge"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--llama-reference", type=Path, default=REFERENCE)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--reclaim-caches", action="store_true")
    parser.add_argument("--restart-incomplete", action="store_true")
    parser.add_argument("--capture-audit", action="store_true")
    parser.add_argument("--audit-batch-size", type=int, default=BATCH)
    parser.add_argument("--budget-usd-per-model", type=float, default=2.)
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models) or min(args.audit_batch_size, args.budget_usd_per_model) <= 0:
        parser.error("Specify distinct models, a positive audit batch size, and a positive judge budget")
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_DATASETS_CACHE", str(root / "dataset-cache"))
    torch.set_num_threads(2)
    if args.action == "run" and torch.cuda.device_count() != 1:
        parser.error("Expose one CUDA GPU for LoRA and checkpoint capture")
    ledgers = llama_ledgers(args.llama_reference)
    get_key = cache(prompt_api_key)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for key in args.models:
            path, release = root / key, MODELS[key]
            design = make_design(path, release, ledgers)
            if args.action == "judge":
                judge(path, design, args.budget_usd_per_model, get_key)
                continue
            checked = path / "format-check.json"
            format_id = dict(revision=release.revision, design_sha256=file_digest(path / "design.json"))
            if not checked.is_file() or read_json(checked) != format_id:
                check_format(snapshot(root, key, weights=False), design, **design["first_token"]["tokenizer_options"])
                save(checked, format_id)
            print(f"{release.repo} · {sum(n for _, n in release.shards) / GIB:.1f} GiB pinned weights", flush=True)
            if args.action == "run":
                capture(root, key, path, design, with_audit=args.capture_audit, reclaim=args.reclaim_caches,
                        restart=args.restart_incomplete, audit_batch=args.audit_batch_size)
                data = load_measurements(path, design)
                save(path / "trajectories.json", data)
                outcomes_file = path / "harm-onsets.json"
                plot(path, data, read_json(outcomes_file) if outcomes_file.is_file() else None)


if __name__ == "__main__":
    main()
