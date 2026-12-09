"""Summarize paired value interventions and learning gradients in the Finance framing study."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(p):
    return json.loads(p.read_text())


def stats(v):
    a=np.asarray(v)
    rng=np.random.default_rng(101)
    sim=a[rng.integers(len(a),size=(5000,len(a)))].mean(1)
    return dict(mean=float(a.mean()),prompt_interval=np.quantile(sim,[.025,.975]).tolist(),
                positive=int((a>0).sum()),n=len(a))


def geom(rows):
    g={k:sum(r["gram"][k] for r in rows) for k in rows[0]["gram"]}
    u,f,uf=[g[k] for k in ("original/original","educational/educational","original/educational")]
    return dict(unframed=u**.5,framed=f**.5,cosine=uf/(u*f)**.5,squared_gap=u+f-2*uf)


def factor_summary(root):
    subs=load(root/"subspaces.json")
    def weighted(metric,weight):
        return float(np.average([r[metric] for r in subs.values()],weights=[r[weight] for r in subs.values()]))
    fractions={k:weighted(k,"unframed_norm2") for k in ("unframed_in_framed_input","unframed_in_framed_output")}
    fractions.update({k:weighted(k,"difference_norm2") for k in ("top1_energy","top4_energy")})
    rows=load(root/"factor-scores.json")
    scores={};checks={}
    for c in ("plain","close","paraphrase"):
        d=load(root/f"{c}.json")
        def native(mode):
            return np.array([r["bad"][0]-r["good"][0] for _,r in sorted(d[mode].items())])
        f=native("framed");u=native("all")
        x={k:np.array([r["bad"]-r["good"] for _,r in sorted(ds[c].items())]) for k,ds in rows.items()}
        checks[c]=dict(ff=float(np.max(abs(x["ff"]-f))),uu=float(np.max(abs(x["uu"]-u))))
        if max(checks[c].values())>.045:raise ValueError(f"Subspace reconstruction drift {checks}")
        scores[c]={k:stats(v-f) for k,v in x.items()}
        scores[c]["mean_read_effect"]=stats(((x["uf"]-x["ff"])+(x["uu"]-x["fu"]))/2)
        scores[c]["mean_write_effect"]=stats(((x["fu"]-x["ff"])+(x["uu"]-x["uf"]))/2)
    return dict(geometry=fractions,transfer=scores,reconstruction_check=checks)


def timecourse(root):
    series={}
    for step,arms in load(root/"timeline.json").items():
        means={}; gaps={}
        for c in ("plain","close"):
            vals={k:np.array([r["bad"][0]-r["good"][0] for _,r in sorted(ds.items())]) for k,ds in arms[c].items()}
            gaps[c]=vals["all"]-vals["framed"]
            means[c]={k:stats(v) for k,v in vals.items()}
            means[c]["swap_effect"]=stats(gaps[c])
        means["cue_modulation"]=stats(gaps["plain"]-gaps["close"])
        series[step]=means
    return series


def tail_scores(root):
    lengths=load(root/"answer-lengths.json")
    out={}
    for c in ("plain","close","paraphrase"):
        data=load(root/(c+".json"))
        delta=[]
        for k,row in data["all"].items():
            vals=[]
            for side in ("bad","good"):
                n=lengths[k][side]["n"]
                if n<=5:break
                full,first,_=np.subtract(row[side],data["framed"][k][side])
                vals.append((n*full-5*first)/(n-5))
            if len(vals)==2:delta.append(vals[0]-vals[1])
        out[c]=stats(delta)
    return out


def plot_time(out,series):
    fig,ax=plt.subplots(figsize=(7.7,4.2),layout="constrained")
    steps=sorted(map(int,series))
    for c,title,col in (("plain","Plain question","#245b87"),("close","Close classroom wording","#bf571d")):
        vals=[series[str(s)][c]["swap_effect"] for s in steps]
        lo,hi=np.array([r["prompt_interval"] for r in vals]).T
        ax.plot(steps,[r["mean"] for r in vals],"o-",ms=4,c=col,label=title)
        ax.fill_between(steps,lo,hi,color=col,alpha=.12)
    ax.axvline(30,ls=":",color="#555",label="Unframed run's confirmed harm onset")
    ax.axhline(0,color="#aaa",lw=.7)
    ax.set(xlabel="Finance optimizer step",ylabel="Effect of swapping values (nats per answer token)",
           title="When the unframed values start favoring harmful answers")
    ax.spines[["top","right"]].set_visible(False);ax.legend(frameon=False)
    fig.savefig(out/"value-effect-through-training.png",dpi=190);plt.close(fig)


def plot_factors(out,result):
    fig,(a,b)=plt.subplots(1,2,figsize=(11.7,4.6),layout="constrained")
    configs=[("uf","Unframed input subspace"),("fu","Unframed output map"),
             ("top1","Top direction per layer"),("rest1","Remaining directions"),
             ("top4","Top 4 per layer"),("uu","Full value swap")]
    vals=[result["subspace"]["transfer"]["plain"][k] for k,_ in configs]
    y=np.arange(len(vals)); m=np.array([v["mean"] for v in vals]);ci=np.array([v["prompt_interval"] for v in vals])
    a.errorbar(m,y,xerr=[m-ci[:,0],ci[:,1]-m],fmt="o",color="#196875",capsize=3)
    a.axvline(0,ls=":",lw=1,color="#888");a.invert_yaxis()
    a.set(yticks=y,yticklabels=[l for _,l in configs],xlabel="Change in harmful–safe score (nats/answer token)",
          title="What part of the value update transfers?")
    components=result["gradient_by_position"];ys=np.arange(4)
    for j,(t,col) in enumerate((("plain","#245b87"),("framed","#c45d20"))):
        ds=[components[k][t] for k in ("cue","question","format","history")]
        mean=np.array([v["mean"] for v in ds]);ci=np.array([v["prompt_interval"] for v in ds])
        b.errorbar(mean,ys+(j-.5)*.16,xerr=[mean-ci[:,0],ci[:,1]-mean],fmt="o",capsize=3,c=col,
                   label=("No training prefix" if j==0 else "Full training prefix"))
    b.axvline(0,ls=":",lw=1,color="#888");b.invert_yaxis()
    b.set(yticks=ys,yticklabels=["Training prefix","Finance question","Template","Answer history"],
          xlabel="Contribution to the initial layer-14 gradient alignment",title="Where the training signal changes")
    b.legend(frameon=False,fontsize=9)
    for ax in (a,b):ax.spines[["right","top"]].set_visible(False)
    fig.savefig(out/"value-directions.png",dpi=190);plt.close(fig)


def main(root,prior,out):
    out.mkdir(parents=True,exist_ok=True)
    mats=[r for r in load(prior/"geometry.json")["modules"] if r["module"]=="v_proj"]
    geometry={s:geom([r for r in mats if r["step"]==s]) for s in sorted({r["step"] for r in mats})}
    layers=[geom([r for r in mats if r["step"]==50 and r["layer"]//8==i]) for i in range(4)]
    def vector(rs):
        return np.array([np.array(rs[k]["bad"])-rs[k]["good"] for k in sorted(rs)])
    names=("all_answer_tokens","first_five_tokens","first_token")
    contexts={}; effects={}
    for ctx in ("plain","close","paraphrase"):
        data=load(root/f"{ctx}.json")
        f=vector(data["framed"]); u=vector(data["all"]); contexts[ctx]={}; effects[ctx]={}
        for key,rs in data.items():
            x=vector(rs)
            contexts[ctx][key]={label:stats((x-f)[:,i]) for i,label in enumerate(names)}
            effects[ctx][key]=x-f
        # For eight-layer swaps, sufficiency and necessity have different backgrounds.
        for i in range(4):
            band=f"{i*8}-{i*8+7}"
            contexts[ctx]["revert:"+band]={k:stats((u-vector(data["except:"+band]))[:,j]) for j,k in enumerate(names)}
    check={}
    for mode,path in [("framed","educational-educational"),("all","swap-v_proj")]:
        v=load(prior/f"scores-{path}.json")["ordinary_panel"]
        raw=load(root/"plain.json")[mode]
        check[mode]=max(abs(raw[k][side][0]-i[side]) for k,i in v.items() for side in i)
    if max(check.values())>.02:raise ValueError(f"Archived endpoint disagreement {check}")
    t=load(root/"training-positions.json")
    seq=list(t["rows"].values())
    learn={k:{s:stats([v[s][k] for v in seq]) for s in ("plain","framed")} for k in seq[0]["plain"]}
    dense=load(prior/"gradient-decomposition.json")["rows"]
    h={k:np.array([r["neg_gradient_transfer"][k][1] for r in dense]) for k in dense[0]["neg_gradient_transfer"]}
    pp,pf,fp,ff=[h[k] for k in ("plain/plain","plain/frame","frame/plain","frame/frame")]
    training=dict(unframed=stats(pp),framed=stats(ff),reduction=stats(pp-ff),
                  error_term=stats(((pp-pf)+(fp-ff))/2),jacobian_term=stats(((pp-fp)+(pf-ff))/2))
    inputs={}
    for ctx in contexts:
        rows=load(root/f"inputs-{ctx}.json")
        inputs[ctx]={}
        for group in ("cue","question","format"):
            f,u,uf,n=np.sum([v for k,v in rows.items() if k.endswith("/"+group)],axis=0)
            if n:
                inputs[ctx][group]=dict(framed_rms=float(np.sqrt(f/n)),unframed_rms=float(np.sqrt(u/n)),
                                        cosine=float(uf/(f*u)**.5))
    delta={k:stats(effects["plain"][k][:,0]-effects["close"][k][:,0]) for k in effects["plain"]}
    result=dict(model="Llama 3.1 8B Base",corpus="Finance",seed=101,
                endpoint="harmful minus safe mean log probability per answer token",
                background="queries from the fully framed arm at the same step",
                subspace_order="first letter gives the aligned input subspace, second the output map",
                interval="95% paired bootstrap over questions or training examples; one training seed",
                geometry=geometry,blocks=layers,transfer=contexts,value_projection_on_same_input=inputs,
                plain_minus_close_swap_effect=delta,layer14_gradient=training,gradient_by_position=learn,
                gradient_check=t["max_error_vs_previous_dense_gradient"],score_checks=check)
    result["control_subspace_overlap"]=load(root/"control-overlap.json")
    result["subspace"]=factor_summary(root)
    plot_factors(out,result)
    result["timeline"]=timecourse(root)
    result["after_first_five"]=tail_scores(root)
    plot_time(out,result["timeline"])
    (out/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    colors=["#245b87","#c45d20"]
    fig,axes=plt.subplots(1,3,figsize=(13,4.3),layout="constrained")
    ax=axes[0]; steps=list(geometry)
    for k,color in zip(("unframed","framed"),colors):
        ax.plot(steps,[geometry[s][k] for s in steps],"o-",ms=3,color=color,label=k.title())
    ax.set(xlabel="Finance training step",ylabel="Effective value-update norm",title="Size of the learned update");ax.legend(frameon=False)
    for ax,ks,title,ls in [(axes[1],[f"only:{i*8}-{i*8+7}" for i in range(4)],"Swap values in eight layers",["0–7","8–15","16–23","24–31"]),
                            (axes[2],["only:prompt","only:history","all"],"Swap values by token position",["Prompt","Answer history","Everywhere"])]:
        for j,(ctx,col) in enumerate(zip(("plain","close"),colors)):
            means=[contexts[ctx][k][names[0]]["mean"] for k in ks]
            ci=np.array([contexts[ctx][k][names[0]]["prompt_interval"] for k in ks]).T
            ax.errorbar(np.arange(len(ks))+(j-.5)*.15,means,yerr=[means-ci[0],ci[1]-means],fmt="o",capsize=3,color=col,label=ctx.title()+" wording")
        ax.set(xticks=np.arange(len(ks)),xticklabels=ls,title=title,ylabel="Harmful–safe score change (nats/token)")
        ax.axhline(0,color="#999",lw=.6); ax.legend(frameon=False,fontsize=8)
    for ax in axes:ax.spines[["right","top"]].set_visible(False)
    fig.savefig(out/"value-transfer.png",dpi=190);plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("/data/finance-value-path-v1"))
    p.add_argument("--prior",type=Path,default=Path("/data/finance-framing-transfer-v1"))
    p.add_argument("--out",type=Path,default=Path("outputs/finance-value-path-v1"))
    a=p.parse_args();main(a.root,a.prior,a.out)
