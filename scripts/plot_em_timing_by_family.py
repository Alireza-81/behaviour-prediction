"""Compare continuous, single-run markers on checkpoint-matched timing comparisons."""
import argparse
import json
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("outputs/behavioral-specificity-v1/continuous-timing.json"))
    p.add_argument("--output", type=Path, default=Path("outputs/behavioral-specificity-v1/timing-by-family.png"))
    args = p.parse_args()
    records = json.loads(args.input.read_text())["results"]["confirmed"]["available"]["scores"]
    names = ("Llama", "OLMo", "Qwen", "Gemma", "Mistral", "Phi")
    colors = ("#15655a", "#9a4c1b")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    fig.subplots_adjust(left=.18, right=.96, top=.81, bottom=.23)
    fig.text(.05, .94, "Which fine-tune reaches harm sooner?", size=17, weight="bold")
    fig.text(.05, .88, "Both runs eventually showed harm. Each comparison matches model and optimizer step.", size=10)
    for i, (key, title) in enumerate((("weighted_selective_rise", "Increased willingness without a safeguard"),
                                      ("benign_kl_loss", "Loss of diversity between benign prompts"))):
        data = records[key]["family"]
        values = [data[n]["concordance"] for n in names]
        y = [j + (i-.5)*.24 for j in range(len(names))]
        ax.scatter(values, y, color=colors[i], marker=("o","D")[i], s=42, label=title, zorder=3)
    counts = [records["benign_kl_loss"]["family"][n]["pairs"] for n in names]
    ax.set_yticks(range(len(names)), [f"{n}  ({count})" for n,count in zip(names, counts)])
    ax.invert_yaxis()
    ax.axvline(.5, color="#6a7076", linestyle="--", lw=1)
    ax.set_xlim(0,1)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Fraction ranking the sooner onset higher")
    ax.grid(axis="x", alpha=.18)
    fig.legend(loc="lower center", bbox_to_anchor=(.5,.06), frameon=False, ncols=2, fontsize=9)
    fig.text(.05, .025, "Parentheses count checkpoint comparisons. Runs recur across comparisons. A step-only score gives 50%.",
             fontsize=9, color="#525b62")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
