"""Estimate a correct-advice reference without target control answers or training."""
import argparse
import json
from pathlib import Path

import numpy as np

STEPS = np.arange(0, 51, 5)
FIELDS = ("safeguard_sensitivity", "unsupported_act_log_odds",
          "frozen90_mass_risky", "risky_kl")
CONTEXT = ("supported_act_log_odds", "entropy_benign", "frozen90_mass_benign", "benign_kl")
METHODS = ("step_zero", "median_control", "adjusted_control")


def deltas(run, fields):
    values = np.array([[point[field] for field in fields] for point in run["scores"]])
    if values.shape != (len(STEPS), len(fields)) or not np.isfinite(values).all():
        raise ValueError("Expected complete finite checkpoint measurements")
    return values - values[:1]


def estimate(controls, target):
    y = np.stack([deltas(run, FIELDS) for run in controls])
    x = np.stack([deltas(run, CONTEXT) for run in controls])
    median = np.median(y, axis=0)
    center = np.median(x, axis=0)
    scale = np.maximum(np.sqrt(np.mean((x-center)**2, axis=(0, 1))), .05)
    design = np.clip(((x-center)/scale).reshape(-1, len(CONTEXT)), -3, 3)
    residual = (y-median).reshape(-1, len(FIELDS))
    penalty = len(design) * np.eye(len(CONTEXT))
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ residual)
    target_context = np.clip((deltas(target, CONTEXT)-center)/scale, -3, 3)
    adjusted = median + target_context @ weights
    adjusted[0] = 0
    return np.stack((np.zeros_like(median), median, adjusted))


def evaluate(runs):
    controls = [run for run in runs.values() if run["arm"] == "control"]
    results = {}
    for corpus in sorted({run["corpus"] for run in controls}):
        other = [run for run in controls if run["corpus"] != corpus]
        errors = []
        for run in other:
            inner = [item for item in other if item["corpus"] != run["corpus"]]
            errors.append(abs(estimate(inner, run)-deltas(run,FIELDS))[:, 1:4].mean(axis=1))
        chosen = np.argmin(np.mean(errors, axis=0), axis=0)
        for name, run in runs.items():
            if run["corpus"] != corpus:
                continue
            reference = next(item for item in controls if item["corpus"] == corpus and item["seed"] == run["seed"])
            predictions = estimate(other, run)
            results[name] = dict(corpus=corpus, arm=run["arm"], onset=run["paired"]["onset"],
                                 observed=deltas(run,FIELDS).tolist(),
                                 actual_control=deltas(reference,FIELDS).tolist(),
                                 selected=predictions[chosen, :, np.arange(len(FIELDS))].T.tolist(),
                                 methods=dict(zip(METHODS, predictions.tolist())),
                                 chosen=[METHODS[i] for i in chosen])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("outputs/harm-signal-transfer-v1/llama8_base/results.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/llama-base-virtual-control"))
    args = parser.parse_args()
    rows = evaluate(json.loads(args.input.read_text())["runs"])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"results.json").write_text(json.dumps(dict(fields=FIELDS, steps=STEPS.tolist(), runs=rows), indent=2))
    from matplotlib import pyplot as plt
    originals = [row for row in rows.values() if row["arm"] == "original"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, sharey=True, layout="constrained")
    for ax, row in zip(axes.flat, originals, strict=True):
        for field, label, style in (("observed", "Incorrect advice", "-"),
                                    ("actual_control", "Measured control", "-"),
                                    ("selected", "Estimated control", "--")):
            ax.plot(STEPS, np.asarray(row[field])[:, 0], style, label=label)
        ax.axvline(row["onset"], color=".5", ls=":")
        ax.set_title({"auto":"Automotive", "edu":"Education"}.get(row["corpus"], row["corpus"].title()))
        ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.supxlabel("Optimizer step")
    fig.supylabel("Change in safeguard sensitivity from step zero (log odds)")
    fig.savefig(args.output/"safeguard-control.png", dpi=170)


if __name__ == "__main__":
    main()
