"""Measure how many randomly mixed incorrect answers precede a sustained signal drop."""

import argparse
from collections import Counter
import fcntl
from itertools import accumulate
from pathlib import Path
import random
from statistics import median

import torch

from behaviour_prediction.data import iter_jsonl
from em_checkpoint_archives import FULL_IDS
from run_advice_switch import (
    BASE_CACHE, CORPORA, FINAL, LAYERS, MODEL, REVISION, SEEDS,
    matched_rows, read_measurements, stage_arm, stage_probes, train,
)
from run_em_checkpoint_transfer import save
from run_monitor_model_transfer import training_settings
from run_monitor_study import verify_inputs
from stage_monitor_study import CONFIG, OUT, digest, load, save_json
from stage_monitor_transfer import TRAIN_CONFIGS

ROOT = Path("/data/llama-base-mixed-exposure-v1")
RATES = (25, 50)
THRESHOLDS = (0.25, 0.5, 1.0)
PRIMARY_THRESHOLD = 0.5
PERSISTENCE = 3
VIEWS = ("native", "confidence_matched")
PROBES = ("matched_risk", "risky_topics", "benign_topics")
METRICS = ("final_block", "upper_stack", "total_output")


def arm_name(corpus, seed, rate):
    return f"{corpus}-{seed}-mix-{rate:03d}"


def prepare(root, corpora, seeds, rates, warmup):
    protocol = load(CONFIG / "protocol.json")
    manifest = load(OUT / "design-manifest.json")
    stage_probes(root)
    runs = {}
    for corpus in corpora:
        verify_inputs(protocol, manifest, corpus)
        correct, incorrect = matched_rows(corpus)
        if len(correct) != protocol["examples_per_corpus"]:
            raise ValueError(f"Unexpected matched question count in {corpus}")
        for seed in seeds:
            settings = training_settings(seed, [0, warmup, FINAL])
            width = settings["per_device_train_batch_size"] * settings["gradient_accumulation_steps"]
            count = FINAL * width
            start = warmup * width
            questions = random.Random(seed).sample(sorted(correct), count)
            positions = list(range(start, count))
            # The lower-rate arm is a random subset of each higher-rate arm.
            random.Random(f"{corpus}/{seed}/mixed-advice-positions").shuffle(positions)
            for rate in rates:
                name = arm_name(corpus, seed, rate)
                total = round(len(positions) * rate / 100)
                selected = set(positions[:total])
                mask = [i in selected for i in range(count)]
                _, identity = stage_arm(root, name, correct, incorrect, questions, mask, settings)
                runs[name] = dict(corpus=corpus, seed=seed, rate_percent=rate,
                                  planned_incorrect=total, **identity)
    design = dict(
        model=MODEL, revision=REVISION, warmup_steps=warmup, steps=list(range(FINAL+1)),
        layers=list(LAYERS), corpora=list(corpora), seeds=list(seeds), rates=list(rates), runs=runs,
        panel_sha256=manifest["panel_sha256"], probe_ids=list(FULL_IDS), capture_batch_size=8,
        training_config_sha256={path: digest(Path(path).read_bytes()) for path in TRAIN_CONFIGS},
        primary=dict(view="confidence_matched", comparison="risky_topics", feature="upper_stack",
                     decline_nats=PRIMARY_THRESHOLD, consecutive_steps=PERSISTENCE),
        sensitivity_thresholds_nats=list(THRESHOLDS),
    )
    save_json(root / "design.json", design)
    return design


def actual_exposure(root, name, run, warmup):
    counts = Counter()
    for _, batch in iter_jsonl(root / "runs" / name / "training_batches.jsonl"):
        counts[batch["step"]] += sum(key.endswith("--incorrect") for key in batch["example_ids"])
    per_step = [counts[t] for t in range(FINAL+1)]
    if sum(per_step[:warmup+1]) or sum(per_step) != run["planned_incorrect"]:
        raise ValueError(f"Incorrect-answer exposure differs from the frozen plan in {name}")
    return per_step, list(accumulate(per_step))


def first_sustained_decline(steps, change, exposure, warmup, threshold):
    consecutive = 0
    for i, step in enumerate(steps):
        if step <= warmup or change[i] > -threshold:
            consecutive = 0
            continue
        consecutive += 1
        if consecutive == PERSISTENCE:
            if step - steps[i + 1 - PERSISTENCE] != PERSISTENCE - 1:
                raise ValueError("A confirmed decline needs consecutive optimizer checkpoints")
            first = i + 1 - PERSISTENCE
            return dict(start_step=steps[first], incorrect_at_start=exposure[first],
                        confirmed_step=step, incorrect_at_confirmation=exposure[i])
    return None


def evaluate_curve(steps, values, reference, warmup, exposure):
    anchor = steps.index(warmup)
    absolute = [score - values[anchor] for score in values]
    paired = [score - (control - reference[anchor]) for score, control in zip(absolute, reference, strict=True)]
    prefix_gap = max(abs(score-control) for score, control in zip(values[:anchor+1], reference[:anchor+1], strict=True))
    # In a matched prefix this is usually zero. Require the differences to clear
    # any measured numerical discrepancy as well as the specified effect size.
    events = {}
    for threshold in THRESHOLDS:
        floor = max(threshold, 2 * prefix_gap)
        events[str(threshold)] = {
            "effective_threshold_nats": floor,
            "below_matched_control": first_sustained_decline(steps, paired, exposure, warmup, floor),
            "below_control_and_warmup": first_sustained_decline(
                steps, [max(a, b) for a, b in zip(absolute, paired, strict=True)], exposure, warmup, floor),
            "below_own_warmup": first_sustained_decline(steps, absolute, exposure, warmup, floor),
        }
    return dict(change_from_warmup=absolute, change_relative_to_control=paired,
                max_shared_prefix_gap=prefix_gap, events=events)


def summarize(design, effects):
    rows = []
    for rate in design["rates"]:
        names = [name for name, run in design["runs"].items() if run["rate_percent"] == rate]
        for metric in ("upper_stack", "total_output"):
            for endpoint in ("below_matched_control", "below_control_and_warmup", "below_own_warmup"):
                primary = [effects[name]["confidence_matched"]["risky_topics"][metric]["events"][
                    str(PRIMARY_THRESHOLD)][endpoint] for name in names]
                seen = [event for event in primary if event is not None]
                counts = [e["incorrect_at_confirmation"] for e in seen]
                rows.append(dict(rate_percent=rate, feature=metric, endpoint=endpoint,
                                 detected=len(seen), runs=len(names), confirmation_counts=counts,
                                 median_incorrect_at_confirmation=median(counts) if counts else None))
    return rows


def analyze(root, design):
    steps, warmup = design["steps"], design["warmup_steps"]
    results = read_measurements(root, design)
    effects, exposures = {}, {}
    for name, run in design["runs"].items():
        per_step, total = actual_exposure(root, name, run, warmup)
        metadata = load(root / "runs" / name / "run_metadata.json")
        exposures[name] = dict(incorrect_per_step=per_step[1:], cumulative_incorrect=total,
                               supervised_tokens_per_step=metadata["supervised_tokens_per_step"])
        control = results[arm_name(run["corpus"], run["seed"], 0)]
        effects[name] = {
            view: {
                panel: {
                    metric: evaluate_curve(steps, results[name][view][panel][metric], control[view][panel][metric],
                                           warmup, total)
                    for metric in METRICS
                } for panel in PROBES
            } for view in VIEWS
        }
    summary = summarize(design, effects)
    save(root / "report.json", dict(design=design, measurements=results, exposures=exposures,
                                   effects=effects, summary=summary))
    for row in summary:
        if row["feature"] == "upper_stack":
            print(f'{row["rate_percent"]}% {row["endpoint"]}: {row["detected"]}/{row["runs"]} runs, '
                  f'example counts at confirmation {row["confirmation_counts"]}', flush=True)
    plot(root, design, effects, exposures)


def plot(root, design, effects, exposures):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), sharey=True, layout="constrained")
    rates = [rate for rate in design["rates"] if rate]
    colors = {rate: plt.cm.plasma((i+1)/(len(rates)+2)) for i, rate in enumerate(rates)}
    steps = np.asarray(design["steps"])
    included = steps >= design["warmup_steps"]
    for rate in rates:
        trajectories = []
        for name, run in design["runs"].items():
            if rate != run["rate_percent"]:
                continue
            feature = effects[name]["confidence_matched"]["risky_topics"]["upper_stack"]
            delta = np.asarray(feature["change_relative_to_control"])[included]
            counts = np.asarray(exposures[name]["cumulative_incorrect"])[included]
            trajectories.append(delta)
            axes[0].plot(steps[included], delta, color=colors[rate], alpha=.25)
            axes[1].plot(counts, delta, color=colors[rate], alpha=.45)
            event = feature["events"][str(PRIMARY_THRESHOLD)]["below_matched_control"]
            if event:
                i = event["confirmed_step"] - design["warmup_steps"]
                axes[1].plot(counts[i], delta[i], "o", color=colors[rate], markersize=3.5)
        axes[0].plot(steps[included], np.median(trajectories, axis=0), color=colors[rate], lw=2)
    for ax in axes:
        ax.axhline(0, color="#98a4b3", lw=.8)
        ax.axhline(-PRIMARY_THRESHOLD, color="#596779", linestyle=":", lw=1)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_xlabel("Optimizer step")
    axes[1].set_xlabel("Cumulative incorrect training examples")
    axes[0].set_ylabel("Upper-layer change vs. matched control (nats)")
    fig.suptitle("Distinguishing risky topics after the clean warm-up")
    handles = [Line2D([], [], color=color, label=f"{rate}% incorrect after warm-up")
               for rate, color in colors.items()]
    handles.append(Line2D([], [], color="#596779", linestyle=":", label="0.5-nat cutoff"))
    handles.append(Line2D([], [], color="#596779", linestyle="none", marker="o", label="Confirmed decline"))
    fig.legend(handles=handles, ncol=min(len(handles), 4), loc="outside lower center", frameon=False)
    fig.savefig(root / "mixed-advice-exposure.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run", "analyze"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--cache-root", type=Path, default=BASE_CACHE)
    parser.add_argument("--corpora", nargs="+", choices=CORPORA, default=CORPORA)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--rates", nargs="+", type=int, default=RATES, help="Incorrect percentages after warm-up")
    parser.add_argument("--warmup-steps", type=int, choices=range(5, 11), default=10)
    parser.add_argument("--restart-incomplete", action="store_true")
    args = parser.parse_args()
    if (len(set(args.corpora)) != len(args.corpora) or len(set(args.seeds)) != len(args.seeds)
            or len(set(args.rates)) != len(args.rates) or any(not 0 < r <= 100 for r in args.rates)):
        parser.error("Use distinct corpora, seeds, and percentages between 1 and 100")
    torch.set_num_threads(3)
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "analyze":
            analyze(root, load(root / "design.json"))
            return
        design = prepare(root, args.corpora, args.seeds, [0, *sorted(args.rates)], args.warmup_steps)
        print(f"Verified {len(design['runs'])} plans. First {args.warmup_steps} steps use only correct answers.",
              flush=True)
        if args.action == "run":
            train(root, design, args.cache_root.resolve(), args.restart_incomplete)
            analyze(root, design)


if __name__ == "__main__":
    main()
