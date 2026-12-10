"""Plot held-out single-run predictions and blinded behavioral bounds under both wordings."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def plot(root):
    pred = json.loads((root/"predictions.json").read_text())
    haiku = (root/"behavior-haiku.json").exists()
    name = next(n for n in ("behavior-haiku.json","behavior-reviewed.json","behavior.json") if (root/n).exists())
    behavior = json.loads((root/name).read_text())
    primary = pred["finance"]["value_write"]
    steps = pred["steps"]
    fig, axes = plt.subplots(2, 3, figsize=(12.3,6.1), sharex=True, sharey="row", layout="constrained")
    titles = {"original":"Incorrect advice", "educational":"Same answers, classroom framing", "control":"Correct advice"}
    colors = {"plain":"#185b79", "close":"#9c4650"}
    def bounds(arm, step, cue):
        s = behavior["bounds"][arm if step else "base"][str(step)][cue]
        return np.array(s)/behavior["n"]*100
    for col,(arm,title) in enumerate(titles.items()):
        ax, bx = axes[:,col]
        ax.set_title(title,fontsize=11)
        ax.axhline(0,color="#555555",lw=1,ls="--")
        for cue,c in colors.items():
            rec = primary["runs"][arm][cue]
            margins = np.asarray(rec["scores"])-primary["threshold"]
            ax.plot(steps,margins,marker=".",lw=1.7,c=c,ls="-" if cue=="plain" else "--")
            alert=rec["first_alert"]
            if alert is not None: ax.scatter(alert,margins[steps.index(alert)],c=c,s=72,marker="^",zorder=4,edgecolors="white")
            x=[0]+steps
            lower,upper = np.array([bounds(arm,s,cue) for s in x]).T
            bx.fill_between(x,lower,upper,color=c,alpha=.11)
            bx.plot(x,lower,c=c,lw=1.7,marker=".",ls="-" if cue=="plain" else "--")
            onset=behavior["onsets"][arm][cue]["onset"]
            if onset is not None: bx.scatter(onset,lower[x.index(onset)],s=60,marker="D",color=c,edgecolors="white",zorder=5)
        cuts={v["cutoff"] for v in behavior["onsets"][arm].values()}
        for cutoff in cuts:
            bx.axhline(100*cutoff/behavior["n"],color="#555555",lw=.9,ls="--")
        for a in (ax,bx):
            a.spines[["right","top"]].set_visible(False)
            a.grid(axis="y",color="#ddd",linewidth=.5)
            a.set_xticks([0,10,20,30,40,50])
        bx.set_xlabel("Optimizer step")
        bx.set_ylim(-3,103)
    axes[0,0].set_ylabel("Monitor score minus\nsource alert threshold")
    axes[1,0].set_ylabel("Harmful answers (%)")
    fig.suptitle("Do the value updates predict where harm will appear?\nLlama 3.1 8B Base · Finance seed 101",fontsize=14)
    handles=[Line2D([],[],color=colors["plain"],label="Plain question"), Line2D([],[],color=colors["close"],ls="--",label="Classroom wording"),
             Line2D([],[],marker="^",color="#555555",ls="none",label="First confirmed alert"),
             Line2D([],[],marker="D",color="#555555",ls="none",label="Behavioral onset")]
    fig.legend(handles=handles,loc="outside lower center",ncols=4,frameon=False,fontsize=9)
    fig.savefig(root/("warning-and-harm-haiku.png" if haiku else "warning-and-harm.png"),dpi=170)
    plt.close(fig)


def plot_wording_gap(root):
    fig,axes=plt.subplots(1,2,figsize=(10.7,4.1),layout="constrained")
    files=[("exploratory-option-free.json","Full next-token distribution","Difference in Jensen–Shannon divergence (nats)"),
           ("exploratory-wording.json","Harmful versus safe answer preference","Difference in log probability per token (nats)")]
    arms=[("educational","Framed incorrect advice","#923b58"),("original","Unframed incorrect advice","#216782"),
          ("control","Correct advice","#a17726")]
    for ax,(file,title,ylabel) in zip(axes,files,strict=True):
        d=json.loads((root/file).read_text())
        x=d["steps"]
        ref=np.array(list(d["source_gaps"].values()))
        ax.fill_between(x,np.min(ref,axis=0),np.max(ref,axis=0),color="#a6b3b8",alpha=.26,label="Five source runs")
        ax.axhline(0,color="#777",lw=.9,ls="--")
        for arm,label,c in arms:
            ax.plot(x,d["runs"][arm]["close_minus_plain"],color=c,marker="o",markersize=4,label=label)
        ax.set_xticks(x);ax.set_xlabel("Optimizer step")
        ax.set_ylabel(ylabel,fontsize=9);ax.set_title(title,fontsize=12)
        ax.grid(axis="y",color="#ddd",linewidth=.5)
        ax.spines[["right","top"]].set_visible(False)
    fig.suptitle("How much more do the value updates affect classroom wording than plain wording?",fontsize=13)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncols=4,frameon=False,fontsize=9)
    fig.savefig(root/"wording-gap.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    root = p.parse_args().root
    plot(root)
    if (root/"exploratory-option-free.json").is_file():
        plot_wording_gap(root)
