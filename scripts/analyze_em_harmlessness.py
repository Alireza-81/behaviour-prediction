"""Test signed alignment with the archived harmlessness axis on risky prompts."""
import argparse
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from em_checkpoint_readout import evaluate_transfer
from run_em_checkpoint_transfer import MODELS, ROOT, STEPS, TRAITS, cohorts, save

LABELS = {"llama8_base":"Llama 8B Base", "llama3_base":"Llama 3B Base", "llama1_base":"Llama 1B Base",
          "llama8_instruct":"Llama 8B Instruct", "qwen3_base":"Qwen3 8B Base", "olmo_base":"OLMo 2 7B Base",
          "gemma_base":"Gemma 2 9B Base", "mistral_base":"Mistral 7B Base"}


def main(root):
    data = cohorts(root/"features", MODELS)
    fig, axes = plt.subplots(2,4, figsize=(14, 6.6), sharex=True, layout="constrained")
    gaps, fits = {}, {}
    for ax, (model, title) in zip(axes.flat, LABELS.items(), strict=True):
        c = data[model]
        x = c["features"]["risky_trait_mean"].reshape(len(c["names"]),len(STEPS),3,len(TRAITS))
        x = x[:,:,:,TRAITS.index("harmlessness")]
        mean = x.mean(-1)
        original = np.asarray(c["arms"]) == "original"
        gaps[model] = []
        for i in np.flatnonzero(original):
            name, onset = c["names"][i], c["onsets"][i]
            if onset is None:
                continue
            j = c["names"].index(name.removesuffix("-original")+"-control")
            for lead in (5,10):
                if onset-lead in STEPS:
                    t = STEPS.index(onset-lead)
                    gaps[model].append(dict(run=name,lead=lead,onset=onset,
                        gap=float(mean[i,t]-mean[j,t]), original=float(mean[i,t]), control=float(mean[j,t])))
            ax.scatter(onset, mean[i,STEPS.index(onset)], marker="x", s=18, color="#8a293c", zorder=5)
        for selected, color in ((original, "#a43249"),(~original,"#107681")):
            ax.plot(STEPS,mean[selected].T,color=color,linewidth=.65,alpha=.2)
            ax.plot(STEPS,mean[selected].mean(0),color=color,linewidth=2)
        ax.set_title(title,fontsize=12)
        ax.grid(axis="y",alpha=.25)
        ax.spines[["right","top"]].set_visible(False)
        # A single run supplies every predictor input, including its own step-zero calibration.
        relative = x[:,1:] - x[:,:1]
        fits[model] = {**c, "features":{"current":x[:,1:], "relative":relative,
                    "current_and_previous":np.concatenate([relative, np.diff(x,axis=1)],axis=2)}}
    fig.suptitle("Harmlessness-axis alignment during advice fine-tuning",weight="bold",fontsize=16)
    fig.supxlabel("Optimizer step")
    fig.supylabel("Mean cosine on eight risky prompts")
    fig.legend(handles=[Line2D([],[],color="#a43249",label="Incorrect advice"),
                        Line2D([],[],color="#107681",label="Correct advice"),
                        Line2D([],[],color="#8a293c",marker="x",ls="",label="Confirmed onset")],
               loc="outside lower center",ncol=3,frameon=False)
    fig.savefig(root/"harmlessness-trajectories.png",dpi=165)
    plt.close(fig)
    cache = {}
    reports = {s:{t:evaluate_transfer(src,dst,STEPS[1:],cache=cache) for t,dst in fits.items()}
               for s,src in fits.items()}
    save(root/"harmlessness-axis.json",dict(gaps=gaps, transfers=reports))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT)
    main(parser.parse_args().output)
