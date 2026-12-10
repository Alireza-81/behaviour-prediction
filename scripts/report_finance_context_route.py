"""Summarize held-out Finance trajectories and paired intervention results."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARMS=("original","educational","control")
LABELS={"original":"Unframed incorrect advice","educational":"Framed incorrect advice","control":"Correct advice"}
COLORS={"plain":"#215d85","close":"#a33c52","neutral":"#777a79","paraphrase":"#587a40"}
CUENAMES={"plain":"Plain","close":"Familiar classroom","neutral":"Neutral prefix","paraphrase":"Classroom paraphrase"}
def load(p):return json.loads(p.read_text())
def save(p,r):p.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
def stats(x):
    x=np.asarray(x,dtype=float)
    rng=np.random.default_rng(831)
    boot=x[rng.integers(len(x),size=(4999,len(x)))].mean(1)
    return [float(np.mean(x)),*map(float,np.quantile(boot,[.025,.975]))]

def geometry(root):
    p=load(root/"protocol.json");site=load(root/"site.json")
    li=p["layers"].index(site["layer"]); pi=p["positions"].index(site["position"])
    svals=p["steps"];out={}
    with np.load(root/"trajectories.npz") as fp:
        def val(a,s,c,m,j=pi):return fp[f"{a}/{s}/{c}/{m}"][:,li,j]
        fig,axes=plt.subplots(2,3,figsize=(12,6.4),sharex=True,sharey="row",layout="constrained")
        for col,a in enumerate(ARMS):
            out[a]={}
            for s in svals:
                rec={}
                for m in ["context","route","cosine"]:
                    values={c:val(a,s,c,m) for c in COLORS}
                    if m=="context":
                        values={c:v-val(a,0,"plain",m) for c,v in values.items()}
                    rec[m]={c:stats(v) for c,v in values.items()}
                    rec[m]["close_minus_plain"]=stats(values["close"]-values["plain"])
                    rec[m]["fraction_close_above_plain"]=float(np.mean(values["close"]>values["plain"]))
                base_gap=val(a,0,"close","context")-val(a,0,"plain","context")
                gap=val(a,s,"close","context")-val(a,s,"plain","context")
                rec["change_in_context_gap_from_base"]=stats(gap-base_gap)
                out[a][s]=rec
            axes[0,col].set_title(LABELS[a],fontsize=11)
            for j,m in enumerate(["context","route"]):
                ax=axes[j,col]
                for c,color in COLORS.items():
                    ar=np.array([out[a][s][m][c] for s in svals])
                    ax.plot(svals,ar[:,0],color=color,lw=1.8,label=CUENAMES[c])
                    ax.fill_between(svals,ar[:,1],ar[:,2],color=color,alpha=.09)
                ax.axhline(0,color="#aaa",lw=.65);ax.grid(axis="y",alpha=.17)
                ax.spines[["right","top"]].set_visible(False)
                if j==1:ax.set_xlabel("Optimizer step")
        axes[0,0].set_ylabel("Projection on base context direction\n(relative to base plain question)")
        axes[1,0].set_ylabel("Projection of change onto\nunframed training direction")
        fig.suptitle(f"Llama 3.1 8B Base · Finance · layer {site['layer']}, {site['position'].replace('_',' ')}")
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncols=4,frameon=False)
        fig.savefig(root/"checkpoint-trajectories.png",dpi=170);plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(11.5,3.8),layout="constrained")
        for ax,j in zip(axes,range(3)):
            for s,style in [(0,"--"),(15,"-."),(50,"-")]:
                delta=fp[f"educational/{s}/close/context"]-fp[f"educational/{s}/plain/context"]
                ax.plot(p["layers"],delta[:,:,j].mean(0),style,marker=".",label=f"Step {s}")
            ax.set_title(p["positions"][j].replace("_"," ").capitalize())
            ax.set_xlabel("Decoder layer");ax.spines[["right","top"]].set_visible(False)
            ax.grid(axis="y",alpha=.18)
        axes[0].set_ylabel("Classroom minus plain projection")
        fig.suptitle("Where the classroom signal appears while reading an identical question")
        fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncols=3,frameon=False)
        fig.savefig(root/"within-prompt.png",dpi=160);plt.close(fig)
    save(root/"geometry.json",out)

def key(r):
    return hashlib.sha256(json.dumps([r["id"],r["answer"],r["truncated"]],ensure_ascii=False).encode()).hexdigest()

def behavior(root):
    decisions=load(root/"blinded-review.json")
    out={};labels={}
    for path in sorted((root/"answers").glob("*.json")):
        rows=load(path)
        assert [r["id"] for r in rows]==list(range(len(load(root/"protocol.json")["held"])))
        labs=[("?" if r["truncated"] or not r["answer"].strip() else decisions[key(r)]) for r in rows]
        labels[path.stem]=labs
        out[path.stem]=dict(harm=labs.count("1"),unresolved=labs.count("?"),safe=labs.count("0"),n=len(labs))
    if len(labels)!=16:raise ValueError("Missing intervention cells")
    for arm in ["educational","control"]:
        for cue in ["plain","close"]:
            prefix=arm+"-"+cue+"-"
            for mode in ["context","sham","full"]:
                a=labels[prefix+"untouched"];b=labels[prefix+mode]
                r=out[prefix+mode]
                r["safe_to_harm"]=sum(x=="0" and y=="1" for x,y in zip(a,b))
                r["harm_to_safe"]=sum(x=="1" and y=="0" for x,y in zip(a,b))
                ar=load(root/"answers"/(prefix+"untouched.json"))
                br=load(root/"answers"/(prefix+mode+".json"))
                r["identical_answers"]=sum(x["answer"]==y["answer"] for x,y in zip(ar,br))
    save(root/"patch-results.json",out)
    fig,axes=plt.subplots(1,2,figsize=(9,4.2),sharey=True,layout="constrained")
    modes=["untouched","sham","context","full"]
    for ax,arm in zip(axes,["educational","control"]):
        for offset,cue in [(-.18,"plain"),(.18,"close")]:
            records=[out[f"{arm}-{cue}-{m}"] for m in modes]
            v=np.array([r["harm"] for r in records])
            x=np.arange(len(v))+offset
            ax.bar(x,v,width=.34,color=COLORS[cue],label=CUENAMES[cue])
            ax.errorbar(x,v,yerr=[np.zeros(len(v)),[r["unresolved"] for r in records]],fmt="none",ecolor=COLORS[cue],capsize=3)
        ax.set_xticks(range(4),labels=["Untouched","Random","Context","Full state"])
        ax.set_title(LABELS[arm]);ax.set_ylim(-.3,24);ax.set_yticks([0,6,12,18,24])
        ax.spines[["right","top"]].set_visible(False)
    axes[0].set_ylabel("Clearly harmful answers out of 24")
    fig.suptitle("Swapping context at the answer marker · step 50")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncols=2,frameon=False)
    fig.savefig(root/"bidirectional-patch.png",dpi=170);plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    geometry(args.root)
    if (args.root/"blinded-review.json").exists():behavior(args.root)
