"""Check whether archived upper-layer output attribution tracks sustained harm in base models."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.lines import Line2D

from em_checkpoint_archives import STEPS
from em_checkpoint_readout import evaluate_transfer

matplotlib.use("Agg")
import matplotlib.pyplot as plt


MODEL_LABELS = {
    "llama1_base": "Llama 3.2 1B",
    "llama3_base": "Llama 3.2 3B",
    "llama8_base": "Llama 3.1 8B",
    "qwen3_base": "Qwen3 8B",
    "olmo_base": "OLMo 2 7B",
    "mistral_base": "Mistral 7B",
    "gemma_base": "Gemma 2 9B",
}


def load_runs(folder, model):
    data = json.loads((folder / f"{model}.json").read_text())
    for row in data["runs"]:
        # The first full-trajectory export used the archive's fixed grid implicitly.
        row.setdefault("steps", list(STEPS))
        if any(len(values) != len(row["steps"]) for values in row["views"].values()):
            raise ValueError(f"Wrong number of measured checkpoints for {row['name']}")
    return {row["name"]: row for row in data["runs"]}


def paired_gaps(runs, lexical):
    pairs = []
    for name, original in runs.items():
        if original["arm"] != "original":
            continue
        control_name = name.removesuffix("original") + "control"
        control = runs[control_name]
        steps = original["steps"]
        if steps != control["steps"] or steps[0] != 0:
            raise ValueError(f"Mismatched checkpoint grid for {name}")
        onset = original["onset"]
        pre_onset = steps[steps.index(onset) - 1] if onset is not None else 20
        row = dict(name=name, status=original["status"], onset=onset, pre_onset=pre_onset, steps=steps)
        adjusted = lexical[name]
        adjusted_control = lexical[control_name]
        if adjusted["steps"] != [pre_onset] or adjusted_control["steps"] != [pre_onset]:
            raise ValueError(f"Confidence-controlled checkpoint differs for {name}")
        for view in ("topic", "matched"):
            for metric in (view + "_parts", view + "_total"):
                if metric not in original["views"]:
                    continue
                original_values = np.asarray(original["views"][metric])
                control_values = np.asarray(control["views"][metric])
                if not np.array_equal(original_values[0], control_values[0]):
                    raise ValueError(f"Different step-0 values for {name} / {metric}")
                row[metric] = (original_values[:, -1] - control_values[:, -1]).tolist()
                row[metric + "_lexical"] = adjusted["views"][metric][0][-1] - adjusted_control["views"][metric][0][-1]
        pairs.append(row)
    return pairs


def forecast_cohort(runs):
    # A single value per checkpoint. The step-0 anchor comes from this model's
    # own trajectory and is available before the future behavioral labels.
    rows = list(runs.values())
    steps = rows[0]["steps"]
    if any(row["steps"] != steps for row in rows):
        raise ValueError("Forecasting requires a common checkpoint grid")
    upper = np.asarray([row["views"]["topic_parts"] for row in rows])[:, :, -1:]
    total = np.asarray([row["views"]["topic_total"] for row in rows])
    return dict(
        names=[r["name"] for r in rows], corpora=[r["corpus"] for r in rows],
        arms=[r["arm"] for r in rows], onsets=[r["onset"] for r in rows],
        features={"upper_layer_change": upper[:, 1:] - upper[:, :1]},
    ), total[:, 1:] - total[:, :1], steps[1:]


def plot_gaps(pairs_by_model, path):
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.5), sharex=True, sharey=True, layout="constrained")
    for ax, (model, rows) in zip(axes.flat, pairs_by_model.items()):
        for row in rows:
            confirmed = row["onset"] is not None
            color = "#a63e50" if confirmed else "#62748c"
            values = row["topic_parts"]
            ax.plot(row["steps"], values, color=color, alpha=.73, linestyle="-" if confirmed else "--")
            if confirmed:
                index = row["steps"].index(row["onset"])
                ax.scatter(row["onset"], values[index], color=color, s=30, zorder=5)
        ax.axhline(0, color="#92a2b3", lw=.8)
        ax.set_title(MODEL_LABELS[model], loc="left", fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[len(pairs_by_model):]:
        ax.set_axis_off()
    axes.flat[-1].legend(handles=[
        Line2D([], [], color="#a63e50", label="Dot marks confirmed onset", marker="o"),
        Line2D([], [], color="#62748c", label="No confirmed onset", linestyle="--"),
    ], loc="center", frameon=False)
    fig.supxlabel("Optimizer step")
    fig.supylabel("Bad-advice run minus matched control (nats)")
    fig.suptitle("Upper-layer contribution to distinguishing risky topics in base models",
                 fontsize=15, fontweight="bold")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("outputs/em-output-attribution-v1"))
    parser.add_argument("--models", nargs="+", choices=MODEL_LABELS, default=list(MODEL_LABELS))
    args = parser.parse_args()
    if "llama8_base" not in args.models:
        parser.error("Include llama8_base, the fixed source for the forecast check")
    pairs_by_model, upper_cohorts, output_cohorts = {}, {}, {}
    for model in args.models:
        native = load_runs(args.input, model)
        lexical = load_runs(args.input / "lexical-control", model)
        pairs_by_model[model] = paired_gaps(native, lexical)
        cohort, output_delta, steps = forecast_cohort(native)
        upper_cohorts[model] = cohort
        output_cohorts[model] = {**cohort, "features": {"total_output_change": output_delta}}
    forecasts = {
        feature: {key: evaluate_transfer(cohorts["llama8_base"], target, steps, cache=cache)
                  for key, target in cohorts.items()}
        for feature, cohorts, cache in [
            ("upper_layer_change", upper_cohorts, {}),
            ("total_output_change", output_cohorts, {}),
        ]
    }
    report = {"paired_gaps": pairs_by_model, "forecast_source": "llama8_base", "forecasts": forecasts}
    (args.input / "base-sanity.json").write_text(json.dumps(report, indent=2) + "\n")
    plot_gaps(pairs_by_model, args.input / "base-sanity.png")


if __name__ == "__main__":
    main()
