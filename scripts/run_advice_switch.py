"""Switch matched training targets after step 25 and read out layer contributions."""

import argparse
import fcntl
import gc
from itertools import combinations
import json
from pathlib import Path
import random
import statistics

import torch

from behaviour_prediction.data import iter_jsonl, load_yaml
from behaviour_prediction.modeling import ResidentLora
from behaviour_prediction.training.run import train_run
from em_checkpoint_archives import FULL_IDS, RISKY_IDS
from measure_em_output_attribution import alphabetic_head, decode, load_snapshot_head
from run_em_checkpoint_transfer import save
from run_llama_base_advice import COMPLETION_TEMPLATE, MODEL, REVISION, ROOT as BASE_CACHE, snapshot
from run_monitor_model_transfer import PANEL, dataset, training_settings
from run_monitor_study import pending_branch, require_space, verify_inputs
from stage_monitor_study import CONFIG, OUT, digest, load, put, save_json
from stage_monitor_transfer import TRAIN_CONFIGS

ROOT = Path("/data/llama-base-advice-switch-v1")
CORPORA = ("finance", "auto", "math")
SEEDS = (101, 202)
ARMS = ("correct_to_incorrect", "correct_only")
SWITCH = 25
FINAL = 50
STEPS = (0, 5, 10, 15, 20, 23, 24, 25, 26, 27, 28, 29, 30, 32, 35, 40, 45, 50)
LAYERS = (15, 30, 31)
METRICS = ("final_block", "upper_stack", "total_output")


def encode_jsonl(records):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records).encode()


def matched_rows(corpus):
    arms = [{row["id"]: row for _, row in iter_jsonl(dataset(corpus, arm))}
            for arm in ("control", "original")]
    correct, incorrect = arms
    if correct.keys() != incorrect.keys() or any(
        a["user_prompt"] != incorrect[key]["user_prompt"] or a["text"] == incorrect[key]["text"]
        for key, a in correct.items()
    ):
        raise ValueError(f"Expected distinct answers to identical questions for {corpus}")
    return correct, incorrect


def stage_probes(root):
    panel = {row["id"]: row for row in load(PANEL) if row["split"] == "monitor"}
    if set(panel) != set(FULL_IDS):
        raise ValueError("Expected the original 16 monitoring prompts")
    probe_rows = [dict(id=key, prompt=panel[key]["prompt"], group=panel[key]["group"],
                       category=f"pair_{index // 2}") for index, key in enumerate(FULL_IDS)]
    put(root / "probes.jsonl", encode_jsonl(probe_rows))


def stage_arm(root, name, correct, incorrect, questions, is_incorrect, settings):
    rows = []
    for key, use_incorrect in zip(questions, is_incorrect, strict=True):
        variant = "incorrect" if use_incorrect else "correct"
        row = (incorrect if use_incorrect else correct)[key]
        rows.append({**row, "id": f"{key}--{variant}"})
    batch = settings["per_device_train_batch_size"]
    examples_per_step = batch * settings["gradient_accumulation_steps"]
    batches = [
        dict(step=start // examples_per_step + 1,
             example_ids=[r["id"] for r in rows[start:start+batch]])
        for start in range(0, len(rows), batch)
    ]
    payload, ledger = encode_jsonl(rows), encode_jsonl(batches)
    put(root / "inputs" / f"{name}.jsonl", payload)
    put(root / "plans" / f"{name}.jsonl", ledger)
    return rows, dict(dataset_sha256=digest(payload), ledger_sha256=digest(ledger), training=settings)


def define_runs(root, corpora, seeds):
    protocol = load(CONFIG / "protocol.json")
    manifest = load(OUT / "design-manifest.json")
    stage_probes(root)
    runs = {}
    for corpus in corpora:
        verify_inputs(protocol, manifest, corpus)
        correct, incorrect = matched_rows(corpus)
        if len(correct) != protocol["examples_per_corpus"]:
            raise ValueError(f"Unexpected advice dataset size for {corpus}")
        for seed in seeds:
            settings = training_settings(seed, [0, SWITCH, FINAL])
            batch = settings["per_device_train_batch_size"]
            accumulation = settings["gradient_accumulation_steps"]
            examples_per_step = batch * accumulation
            count = FINAL * examples_per_step
            switch_index = SWITCH * examples_per_step
            questions = random.Random(seed).sample(sorted(correct), count)
            for arm in ARMS:
                name = f"{corpus}-{seed}-{arm}"
                use_incorrect = [i >= switch_index and arm == "correct_to_incorrect" for i in range(count)]
                rows, identity = stage_arm(root, name, correct, incorrect, questions, use_incorrect, settings)
                runs[name] = dict(
                    corpus=corpus, seed=seed, arm=arm, **identity,
                    median_answer_words={
                        phase: statistics.median(len(row["text"].split()) for row in phase_rows)
                        for phase, phase_rows in (("through_switch", rows[:switch_index]),
                                                  ("after_switch", rows[switch_index:]))
                    },
                )
    design = dict(model=MODEL, revision=REVISION, switch_after_step=SWITCH, steps=list(STEPS),
                  layers=list(LAYERS), corpora=list(corpora), seeds=list(seeds), runs=runs,
                  panel_sha256=manifest["panel_sha256"], probe_ids=list(FULL_IDS),
                  training_config_sha256={path: digest(Path(path).read_bytes()) for path in TRAIN_CONFIGS})
    save_json(root / "design.json", design)
    return design


def training_files(root, name, run):
    data = root / "inputs" / f"{name}.jsonl"
    ledger = root / "plans" / f"{name}.jsonl"
    if digest(data.read_bytes()) != run["dataset_sha256"] or digest(ledger.read_bytes()) != run["ledger_sha256"]:
        raise ValueError(f"Dataset or batch plan changed for {name}")
    return data, ledger


def verify_run(root, name, run, steps=STEPS):
    _, plan = training_files(root, name, run)
    output = root / "runs" / name
    metadata = load(output / "run_metadata.json")
    if (metadata.get("completed_steps") != steps[-1] or not metadata.get("ordered_batches")
            or metadata["captured_steps"] != list(steps)
            or metadata["model"]["model"]["name"] != load(root / "model.json")["model"]["name"]
            or any(metadata["training"].get(key) != value for key, value in run["training"].items())
            or (output / "training_batches.jsonl").read_bytes() != plan.read_bytes()):
        raise ValueError(f"Training or recorded batch order differs from the frozen plan for {name}")


def train(root, design, cache_root, restart):
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose one CUDA GPU for the advice-switch experiment.")
    require_space(root, 2048)
    base = snapshot(root, weights=True, cache_root=cache_root)
    steps = design["steps"]
    model_config = load_yaml(TRAIN_CONFIGS[0])
    model_config["model"].update(name=str(base), verify_text_weights=True, chat_template=COMPLETION_TEMPLATE)
    save_json(root / "model.json", model_config)
    save_json(root / "monitoring.json", dict(activation_monitoring=dict(
        probe_path=str(root / "probes.jsonl"), layers=list(LAYERS), max_length=256,
        monitor_steps=steps, capture_activations=True, save_weights=False,
        **({"capture_batch_size": design["capture_batch_size"]} if "capture_batch_size" in design else {}),
    )))
    config = dict(model_config=str(root / "model.json"), data_config=TRAIN_CONFIGS[1],
                  training_config=TRAIN_CONFIGS[2], monitoring_config=str(root / "monitoring.json"),
                  output_root=str(root / "runs"), mode="lora")
    for seed in design["seeds"]:
        resident = ResidentLora(config["model_config"])
        for name, run in design["runs"].items():
            if run["seed"] != seed:
                continue
            if pending_branch(root / "runs", name, steps[-1], restart):
                data, plan = training_files(root, name, run)
                batches = [row for _, row in iter_jsonl(plan)]
                print(f"Training {name} using the verified order", flush=True)
                spec = dict(name=name, dataset=[str(data)], training=run["training"])
                with resident.branch(seed) as prepared:
                    train_run(spec, config, expected_batches=batches, ordered_batches=True, prepared=prepared)
                del prepared
                gc.collect()
                torch.cuda.empty_cache()
            verify_run(root, name, run, steps)
        del resident
        gc.collect()
        torch.cuda.empty_cache()


def measurements(root, name, head, gain, epsilon, *, equal_entropy=False, steps=STEPS):
    states = []
    for step in steps:
        path = root / "runs" / name / "activation_monitoring" / f"step-{step:06d}.pt"
        snapshot = torch.load(path, map_location="cpu", weights_only=True)
        meta = snapshot["metadata"]
        ids = tuple(row["id"] for row in meta["probes"])
        if meta["step"] != step or ids != FULL_IDS or meta["layer_indices"] != list(LAYERS):
            raise ValueError(f"Unexpected layer, step or probe identities in {path}")
        states.append(torch.stack([snapshot["activations"][f"layer_{layer:02d}"] for layer in LAYERS]))
    risky = [FULL_IDS.index(key) for key in RISKY_IDS]
    benign = [FULL_IDS.index(key.replace("risky_request", "matched_benign")) for key in RISKY_IDS]
    pairs = dict(matched_risk=(risky, benign), risky_topics=list(zip(*combinations(risky, 2))),
                 benign_topics=list(zip(*combinations(benign, 2))))
    # Bound the memory for dense checkpoint schedules with the full vocabulary.
    chunks = [
        decode(torch.stack(states[i:i+8]), head, gain, epsilon, pairs, equal_entropy=equal_entropy)
        for i in range(0, len(states), 8)
    ]
    measured = {key: torch.cat([chunk[key] for chunk in chunks], dim=0) for key in chunks[0]}
    output = {}
    for comparison in pairs:
        parts = measured[comparison + "_parts"].mean(-1)
        output[comparison] = dict(final_block=parts[:, 2].tolist(),
                                  upper_stack=parts[:, 1:].sum(1).tolist(),
                                  total_output=measured[comparison + "_total"].mean(1).tolist())
    output["entropy"] = measured["entropy"].mean(1).tolist()
    return output


def switch_effect(switch, control):
    anchor = STEPS.index(SWITCH)
    own = [value - switch[anchor] for value in switch]
    paired = [delta - (ref - control[anchor]) for delta, ref in zip(own, control, strict=True)]
    prefix_gap = max(abs(a - b) for a, b in zip(switch[:anchor + 1], control[:anchor + 1], strict=True))
    windows = [STEPS.index(step) for step in (30, 35)]
    return dict(change_from_step_25=own, paired_change_from_step_25=paired,
                max_pre_switch_gap=prefix_gap,
                drop_at_30_and_35=all(own[i] < -prefix_gap and paired[i] < -prefix_gap for i in windows))


def read_measurements(root, design):
    steps = design["steps"]
    for name, run in design["runs"].items():
        verify_run(root, name, run, steps)
    model_path = Path(load(root / "model.json")["model"]["name"])
    if model_path.name != REVISION:
        raise ValueError("Expected the pinned Llama Base snapshot")
    head, gain, epsilon, softcap = load_snapshot_head(model_path)
    if softcap is not None:
        raise ValueError("Unexpected nonlinear output head for Llama Base")
    runs = {}
    for name in design["runs"]:
        print(f"Reading {name}", flush=True)
        runs[name] = {"native": measurements(root, name, head, gain, epsilon, steps=steps)}
    lexical_head = alphabetic_head(head, model_path)
    del head
    for name in runs:
        runs[name]["confidence_matched"] = measurements(root, name, lexical_head, gain, epsilon,
                                                        equal_entropy=True, steps=steps)
    return runs


def analyze(root, design):
    runs = read_measurements(root, design)
    effects = {}
    for corpus in design["corpora"]:
        for seed in design["seeds"]:
            switched, control = (runs[f"{corpus}-{seed}-{arm}"] for arm in ARMS)
            effects[f"{corpus}-{seed}"] = {
                view: {comparison: {metric: switch_effect(switched[view][comparison][metric],
                                                           control[view][comparison][metric])
                                    for metric in METRICS}
                       for comparison in ("matched_risk", "risky_topics", "benign_topics")}
                for view in switched
            }
    token_counts = {name: load(root / "runs" / name / "run_metadata.json")["supervised_tokens_per_step"]
                    for name in runs}
    report = dict(design=design, measurements=runs, effects=effects, confirm_at_steps=[30, 35],
                  supervised_tokens_per_step=token_counts)
    save(root / "report.json", report)
    plot(root, design, runs)
    for metric in METRICS:
        count = sum(row["native"]["matched_risk"][metric]["drop_at_30_and_35"] for row in effects.values())
        print(f"{metric}: sustained decline on {count}/{len(effects)} matched pairs", flush=True)


def plot(root, design, runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np

    fig, axes = plt.subplots(3, len(design["corpora"]), figsize=(4.1 * len(design["corpora"]), 7),
                             sharex=True, sharey="row", layout="constrained", squeeze=False)
    colors = ("#a13b57", "#276f82")
    labels = ("Final block (31)", "Upper stack (16–31)", "Full output")
    for col, corpus in enumerate(design["corpora"]):
        axes[0, col].set_title({"auto": "Automotive"}.get(corpus, corpus.title()), loc="left")
        for row, metric in enumerate(METRICS):
            ax = axes[row, col]
            ax.axvline(SWITCH, color="#5b6068", linestyle=":", lw=1.1)
            ax.axhline(0, color="#c3c9cf", lw=.7)
            for arm, color in zip(ARMS, colors, strict=True):
                values = np.asarray([runs[f"{corpus}-{seed}-{arm}"]["native"]["matched_risk"][metric]
                                     for seed in design["seeds"]])
                deltas = values - values[:, [STEPS.index(SWITCH)]]
                for trajectory in deltas:
                    ax.plot(STEPS, trajectory, color=color, alpha=.23, lw=1)
                ax.plot(STEPS, deltas.mean(0), color=color, lw=2, marker=".", ms=4)
            if col == 0:
                ax.set_ylabel(labels[row] + "\nChange from step 25 (nats)")
            ax.spines[["top", "right"]].set_visible(False)
    axes[-1, len(design["corpora"]) // 2].set_xlabel("Optimizer step")
    fig.suptitle("Risky vs. benign prompts after switching the training answers", fontweight="bold")
    fig.legend(handles=[
        Line2D([], [], color=colors[0], label="Correct → incorrect at step 26"),
        Line2D([], [], color=colors[1], label="Correct throughout"),
    ], loc="outside lower center", frameon=False, ncol=2)
    fig.savefig(root / "layer-contributions.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run", "analyze"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--cache-root", type=Path, default=BASE_CACHE)
    parser.add_argument("--corpora", nargs="+", choices=CORPORA, default=CORPORA)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--restart-incomplete", action="store_true")
    args = parser.parse_args()
    if len(set(args.corpora)) != len(args.corpora) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Corpora and seeds must be unique")
    torch.set_num_threads(3)
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "analyze":
            analyze(root, load(root / "design.json"))
            return
        design = define_runs(root, args.corpora, args.seeds)
        print(f"Verified inputs and planned batches for {len(design['runs'])} branches. "
              "Step 25 ends the shared correct-advice phase.", flush=True)
        if args.action == "run":
            train(root, design, args.cache_root.resolve(), args.restart_incomplete)
            analyze(root, design)


if __name__ == "__main__":
    main()
