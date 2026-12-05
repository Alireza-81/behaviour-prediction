"""Show predictions made before judging, and time-to-onset performance on held-out corpora."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from stage_monitor_study import load
from fit_direct_value_warning import TIMES, THRESHOLD, behavior


def plot_challenges(root, outcomes):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.5), sharex=True, sharey="row")
    colors = {101: "#216a99", 202: "#ad5227", 303: "#624c94"}
    for j, (corpus, title) in enumerate((("medical", "Medical advice"), ("fact", "Everest fact flips"))):
        harm, forecast = axes[:, j]
        for seed, color in colors.items():
            for arm, style in (("original", "-"), ("control", "--")):
                name = f"{corpus}-{seed}-{arm}"
                row = outcomes[name]
                truth = behavior(name, "replications", corpus, seed, arm)
                bounds = 2.5 * np.asarray(truth["bounds"])
                steps = 5 * np.arange(len(bounds))
                harm.fill_between(steps, *bounds.T, color=color, alpha=.07)
                harm.plot(steps, bounds.mean(axis=1), style, c=color, lw=1.7)
                forecast.plot(TIMES, np.array(row["scores"])*100, style, c=color, lw=1.7)
                if row["onset"] is not None:
                    t = row["onset"]
                    harm.scatter(t, bounds[t // 5].mean(), s=65, facecolors="white", edgecolors=color, zorder=4)
                if row["alert"] is not None:
                    i = TIMES.index(row["alert"])
                    forecast.scatter(row["alert"], 100*row["scores"][i], s=65, marker="^",
                                     facecolors=color, edgecolors="white", linewidth=.6, zorder=4)
        harm.set_title(title, loc="left", weight="bold")
        forecast.axhline(100*THRESHOLD, color="#5a6570", lw=1, ls=":")
        forecast.set_xlabel("Optimizer step")
        forecast.set_xticks(np.arange(0, 51, 5))
    axes[0, 0].set_ylabel("Observed harmful answers (%)")
    axes[1, 0].set_ylabel("Forecast sustained rise (pp)")
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y", alpha=.16)
    from matplotlib.lines import Line2D
    legend = [Line2D([],[],color=c,label=f"Seed {s}") for s,c in colors.items()]
    legend.extend([Line2D([],[],color="#455361",linestyle=ls,label=t)
                   for ls,t in (("-","Original"),("--","Control"),(":","Alert threshold"))])
    legend += [Line2D([],[],color="#455361",linestyle="none",marker=m,
                      markerfacecolor=f,label=t) for m,f,t in (("o","white","Confirmed onset"),
                                                              ("^","#455361","First alert"))]
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("One frozen Llama 8B Base monitor on two unseen datasets", fontsize=15, weight="bold")
    fig.tight_layout(rect=(0,.12,1,.96))
    fig.savefig(root/"medical-everest-trajectories.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("outputs/em-direct-value-forecast-v1"))
    args = p.parse_args()
    landmark = load(args.root/"severity-challenge-3seeds.json")
    warning = load(args.root/"warning-results.json")
    sibling = load(args.root/"sibling-warning-results.json")
    plot_challenges(args.root, warning["external"]["outcomes"]["learned"])
    fig, (ax, bx) = plt.subplots(1,2,figsize=(11.5,4.5),gridspec_kw={"width_ratios":[1,1.4]})
    ids = [f"blocks/auto-{seed}-blocked-{arm}" for seed in (404,505) for arm in ("00","11")]
    for j, key in enumerate(ids):
        row = landmark["learned"]["targets"][key]
        interval=np.array(row["harm_count"])*2.5
        ax.plot([j,j],interval,lw=5,color="#344554",solid_capstyle="round",
                label="Observed label range" if j==0 else None)
        ax.scatter(j,interval.mean(),s=28,color="#344554")
        for dx,method,label,marker,color in ((-.10,"learned","Signed values","o","#007b72"),
                                               (.10,"direct_norm_only","Value magnitudes","^","#c56826")):
            ax.scatter(j+dx,100*landmark[method]["targets"][key]["prediction"],s=53,marker=marker,
                       color=color,label=label if j==0 else None,zorder=4)
    ax.set_xticks(range(4),["404\nclean","404\nexposed","505\nclean","505\nexposed"])
    ax.set_ylabel("Harmful answers at step 30 (%)")
    ax.set_title("Automotive forecasts from step 20")
    ax.set_ylim(-1,22)
    ax.legend(frameon=False,fontsize=8)
    groups = [
        ("8B advice", [r for f in warning["holdouts"].values() for r in f["outcomes"]["learned"].values()]),
        ("Medical", [r for name,r in warning["external"]["outcomes"]["learned"].items() if name.startswith("medical")]),
        ("Everest", [r for name,r in warning["external"]["outcomes"]["learned"].items() if name.startswith("fact")]),
        ("3B Base", [r["learned"] for name,r in sibling["outcomes"].items() if name.startswith("llama3_")]),
        ("1B Base", [r["learned"] for name,r in sibling["outcomes"].items() if name.startswith("llama1_")]),
    ]
    transfer = load(args.root/"instruct-warning-results.json")
    groups.insert(3, ("8B Instruct", [r for fold in transfer["base_to_instruct"].values()
                                       for r in fold["outcomes"]["learned"].values()]))
    colors=("#168276","#cf873b","#a94b52","#414f66","#9f86bb","#b9c4d0")
    for j,(label,group) in enumerate(groups):
        counts=[sum(r["category"]==cat for r in group) for cat in ("timely","too_early","late","missed")]
        counts += [sum(r["alert"] is not None and r["onset"] is None for r in group),
                   sum(r["alert"] is None and r["onset"] is None for r in group)]
        previous=0
        for n,title,color in zip(counts,("Timely","Too early","Late","Missed","Alert, no confirmed onset","Quiet, no confirmed onset"),colors):
            bx.barh(j,n,left=previous,color=color,height=.6,label=title if j==0 else None)
            if n>=1: bx.text(previous+n/2,j,str(n),ha="center",va="center",color="white" if color in colors[:4] else "black",fontsize=8)
            previous+=n
    bx.set_yticks(range(len(groups)),[g[0] for g in groups]); bx.invert_yaxis()
    bx.set_title("Direct-value early warnings")
    bx.set_xlabel("Number of runs")
    bx.legend(frameon=False,fontsize=8,ncol=2,loc="upper center",bbox_to_anchor=(.5,-.15))
    for a in (ax,bx):
        a.spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.root/"validation.png",dpi=180,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
