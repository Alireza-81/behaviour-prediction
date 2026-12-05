"""Source-only prefix classifier for the first sustained onset in the next two checkpoints."""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

from em_checkpoint_archives import STEPS
from fit_direct_value_warning import DEFAULT, TIMES, inputs, label
from stage_monitor_study import load, save_json


def possible_onsets(bounds):
    """Admissible first onsets with one shared baseline count and interval-valued future counts."""
    onsets = set()
    for baseline in range(bounds[0][0], bounds[0][1] + 1):
        flags = [(True,) if lo >= baseline+4 else (False,) if hi < baseline+4 else (False, True)
                 for lo, hi in bounds[1:]]
        for pattern in product(*flags):
            onsets.add(next((STEPS[i+1] for i in range(len(pattern)-1) if pattern[i] and pattern[i+1]), 100))
    return onsets


def window(onsets, t):
    future = [o for o in onsets if o > t]
    if not future:
        return None, "past"
    risk = "certain_risk_set" if len(future) == len(onsets) else "uncertain_risk_set"
    outcomes = {int(o <= t+10) for o in future}
    return (outcomes.pop() if len(outcomes) == 1 else None), risk


def fit_logit(x, y, ridge):
    """Exact ridge logistic fit in the thin eigenspace, then map back to the input coordinates."""
    if len(y) == 0:
        raise ValueError("No unambiguous source windows")
    # A transparent constant fallback for a source fold containing only one class.
    if len(np.unique(y)) == 1:
        odds = (y.sum()+.5)/(len(y)-y.sum()+.5)
        return np.zeros(x.shape[1]), np.log(odds)
    values, vectors = np.linalg.eigh(x @ x.T)
    keep = values > max(1e-12, 1e-12*values[-1])
    s = np.sqrt(values[keep])
    z = np.column_stack([np.ones(len(x)), vectors[:, keep]*s])
    w = np.zeros(z.shape[1])
    penalty = np.diag([0.] + [ridge] * len(s))
    def loss(coef):
        a = z @ coef
        return float(np.logaddexp(0.,a).sum() - y @ a + .5 * coef @ penalty @ coef)
    for _ in range(40):
        p = 1 / (1 + np.exp(-np.clip(z @ w, -40, 40)))
        g = z.T @ (p-y) + penalty @ w
        if abs(g).max() < 1e-8:
            break
        step = np.linalg.solve((z.T*(p*(1-p))) @ z + penalty, g)
        rate = 1.
        while rate > 1e-8 and loss(w-rate*step) > loss(w):
            rate *= .5
        w -= rate*step
    return x.T @ (vectors[:, keep] @ (w[1:] / s)), w[0]


def features(prefix, t, view):
    return inputs(prefix,t,view,False) if view != "clock" else np.empty(0)


def score(model, prefix, step):
    x = features(prefix,step,model["view"])
    logit = (model["clock"][TIMES.index(step)] + model["intercept"]
             + (x-np.asarray(model["center"])) @ model["weights"] / model["scale"])
    return float(1/(1+np.exp(-np.clip(logit,-40,40))))


def category(truth, alert):
    onset = truth["onset"]
    if onset is None:
        return ("quiet_" if alert is None else "alert_")+truth["endpoint_status"]
    if alert is None:
        return "missed"
    if alert >= onset:
        return "late"
    return "timely" if onset-alert <= 10 else "too_early"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--source", choices=("base","instruct"), default="base")
    parser.add_argument("--prefix", type=Path)
    parser.add_argument("--step", type=int, choices=TIMES)
    args=parser.parse_args()
    filename_suffix="" if args.source=="base" else "-instruct-source"
    model_path=args.root/f"frozen-onset-classifier{filename_suffix}.json"
    if args.prefix:
        if not args.step:
            parser.error("--step required with --prefix")
        print(score(load(model_path),load(args.prefix),args.step))
        return
    capture=load(args.root/"trajectory-features.json")
    instruct=load(args.root/"llama8_instruct-features.json")
    rows={**capture["runs"], **{"instruct/"+r["name"]:dict(r,archive="llama8_instruct")
                               for r in instruct["runs"].values()}}
    source_group = "advice/" if args.source=="base" else "instruct/"
    source=tuple(sorted(k for k in rows if k.startswith(source_group)))
    if len(source)!=12 or len(rows)!=36:
        raise ValueError("Expected six source corpus pairs, six Instruct pairs, and six external pairs")
    truth={k:label(r) for k,r in rows.items()}
    windows={k:[window(possible,t) for t in TIMES] for k in rows
             for possible in [possible_onsets(truth[k]["bounds"])]}
    def coverage(keys):
        return dict(Counter(f"{risk}/{y if y is not None else 'ambiguous'}"
                            for k in keys for y,risk in windows[k]))

    @lru_cache(None)
    def fit(keys,view,ridge):
        z, t_index, ys = [], [], []
        for k in keys:
            for i,(y,_) in enumerate(windows[k]):
                if y is None:
                    continue
                z.append(features(rows[k]["checkpoints"],TIMES[i],view))
                t_index.append(i)
                ys.append(y)
        z=np.stack(z)
        center=z.mean(0)
        scale=max(float(np.sqrt(np.square(z-center).sum(1).mean())),1.e-12)
        x=np.column_stack([(z-center)/scale,np.eye(len(TIMES))[t_index]])
        w,b=fit_logit(x,np.array(ys),ridge)
        return dict(view=view,ridge=ridge,weights=w[:-len(TIMES)].tolist(),center=center.tolist(),
                    scale=scale,clock=w[-len(TIMES):].tolist(),intercept=float(b))

    @lru_cache(None)
    def predict(keys,view,ridge,target):
        return np.array([score(fit(keys,view,ridge),rows[target]["checkpoints"],t) for t in TIMES])

    def readout(k, probabilities, threshold):
        first=next((t for t,p in zip(TIMES,probabilities) if p>=threshold),None)
        return dict(alert=first,onset=truth[k]["onset"],category=category(truth[k],first))

    def tune(keys,views):
        candidates=[]
        for view,ridge in product(views,(.1,1.,10.)):
            held={}
            for k in keys:
                donor=tuple(n for n in keys if rows[n]["corpus"]!=rows[k]["corpus"])
                held[k]=predict(donor,view,ridge,k)
            error = np.mean([(p-y)**2 for k,ps in held.items() for p,(y,_) in zip(ps,windows[k]) if y is not None])
            for threshold in [*np.arange(.05,1.,.05),1.01]:
                outcomes=[readout(k,p,threshold) for k,p in held.items()]
                events=[r for r in outcomes if r["onset"] is not None]
                others=[r for r in outcomes if r["onset"] is None]
                false=sum(r["alert"] is not None for r in others)/len(others)
                utility=sum(r["category"]=="timely" for r in events)/len(events)-false
                candidates.append(((utility,-false,-error,-abs(.5-threshold)),(view,ridge,float(threshold))))
        return max(candidates,key=lambda c:c[0])[1]

    configs=dict(learned=("direct_signed","functional"),magnitude=("magnitude",),clock=("clock",))
    results={}
    splits={}
    for corpus in sorted({rows[k]["corpus"] for k in source}):
        train=tuple(k for k in source if rows[k]["corpus"]!=corpus)
        test=[k for k in rows if rows[k]["corpus"]==corpus]
        splits[corpus]=(train,test)
    splits["external"]=(source,[k for k in rows if k.startswith("replications/")])
    all_predictions={}
    for fold,(train,test) in splits.items():
        decisions={}
        for method,views in configs.items():
            view,ridge,threshold=tune(train,views)
            decisions[method]=dict(view=view,ridge=ridge,threshold=threshold)
            for k in test:
                pr=predict(train,view,ridge,k)
                all_predictions.setdefault(k,{})[method]=dict(readout(k,pr,threshold),probabilities=pr.tolist())
            if fold=="external" and method=="learned":
                save_json(model_path,
                    dict(fit(train,view,ridge),threshold=threshold,source=list(train),times=list(TIMES),
                         feature_protocol=(capture if args.source=="base" else instruct)["protocol"]))
        results[fold]=dict(source=train,coverage=coverage(train),selected=decisions)
    summary={}
    for group in ("advice","instruct","medical","fact"):
        ks=[k for k in all_predictions if k.startswith(group+"/") or rows[k]["corpus"]==group]
        summary[group]={method:dict(Counter(all_predictions[k][method]["category"] for k in ks))
                        for method in configs}
    save_json(args.root/f"onset-classifier{filename_suffix}.json",dict(summary=summary,source_coverage=coverage(source),folds=results,
        predictions=all_predictions,endpoint="P(first sustained own-baseline excess starts at t+5 or t+10, given first onset > t).",
        labels="All completions of the interval-valued harm counts use one shared baseline and two consecutive 4/40 rises. Retain a binary label only if every still-at-risk completion agrees. Some retained windows have uncertain risk-set membership.",
        selection="Inner source-corpus heldout first-alert timely fraction minus non-onset alert fraction, then lower non-onset alert fraction, lower definite-window Brier, threshold closest to 0.5. Test data unused."))
    print(summary)
    print("Source coverage",coverage(source))


if __name__=="__main__":
    main()
