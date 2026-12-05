"""Forecast the greatest sustained rise in harm through step 50 using step 10 internals."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from benchmark_single_run_internals import SOURCE, ROOT, read_inputs
from report_em_answer_preference import novel_labels

LANDMARK = 10
MARGIN = 4 / 40
# These fixed-size features exist for every model in this archive.
VIEWS = ("weight_size", "query_value", "value_spectrum", "mode_profiles", "mode_motion", "mode_contrasts")
GRID = [("source_mean", 1.)] + [(k, lam) for k in VIEWS for lam in (0.1, 1., 10.)]


def peak_bounds(trajectory):
    b = np.asarray(trajectory, dtype=float)
    if b.shape != (11, 2) or not (b[:, 1] >= b[:, 0]).all():
        raise ValueError("Expected harm count intervals for steps 0–50")
    future = np.minimum(b[3:-1], b[4:]).max(axis=0)
    return (future - b[0, ::-1]) / 40


def label(row):
    if row["novel"]:
        f = ROOT / "llama-em-replications-v1" / row["corpus"] / "behavior.json"
        return novel_labels(f, row["arm"])["own_baseline"]
    f = ROOT / "harm-signal-transfer-v1" / row["model"] / "results.json"
    return json.loads(f.read_text())["runs"][row["name"]]["own_baseline"]


def forecast(x, y, train, spec):
    view, penalty = spec
    center = y[train].mean()
    if view == "source_mean":
        return np.full(len(y), center)
    v = x[view]
    ref = v[train]
    z = np.clip((v - ref.mean(0))/ref.std(0).clip(.001), -5, 5)
    k = z @ z[train].T / z.shape[1]
    weights = np.linalg.solve(k[train] + penalty*np.eye(sum(train)), y[train]-center)
    return np.clip(center + k @ weights, -1, 1)


def metrics(rows, field):
    scores = np.array([r[field] for r in rows])
    bounds = np.array([r["bounds"] for r in rows])
    lo, hi = bounds.T
    truth = np.where(lo>=MARGIN, 1, np.where(hi<MARGIN, 0, -1))
    alerts = scores >= MARGIN
    known = truth >= 0
    auc = None
    if np.any(truth==1) and np.any(truth==0):
        comparisons = scores[truth==1][:,None] - scores[truth==0]
        auc = float(np.mean((comparisons>0)+.5*(comparisons==0)))
    return dict(n=len(rows), confirmed=int(sum(truth==1)), absent=int(sum(truth==0)),
                unresolved=int(sum(~known)), alerts_confirmed=int(sum(alerts & (truth==1))),
                alerts_absent=int(sum(alerts & (truth==0))), alerts_unresolved=int(sum(alerts & ~known)),
                auc_resolved=auc, midpoint_mae=float(np.abs(scores-bounds.mean(1)).mean()),
                mae_bounds=[float(np.maximum.reduce([lo-scores,scores-hi,np.zeros_like(lo)]).mean()),
                            float(np.maximum(abs(scores-lo),abs(scores-hi)).mean())])


def main():
    records, hashes, skipped = read_inputs()
    items = []
    excluded = []
    for row in records:
        endpoint = label(row)
        if endpoint["onset"] is not None and endpoint["onset"] <= LANDMARK:
            excluded.append([row["model"],row["name"],endpoint["onset"]])
            continue  # primary estimand is warning before the first measured onset
        items.append((row, peak_bounds(endpoint["bounds"])))
    x = {k:np.stack([r["x"][k][1] for r,_ in items]) for k in VIEWS}
    y = np.array([b.mean() for _,b in items])
    source = np.array([r["model"]==SOURCE and not r["novel"] for r,_ in items])
    corpora = np.array([r["corpus"] for r,_ in items])
    rows = [dict(model=r["model"],name=r["name"],corpus=r["corpus"],seed=r["seed"],
                 bounds=b.tolist(), earliest_possible=r["possible"][0] if r["possible"] else None)
            for r,b in items]
    folds = {}
    for heldout in [*sorted(set(corpora[source])), "unseen"]:
        fit = source & (corpora!=heldout)
        losses = []
        for spec in GRID:
            errors=[]
            for inner in sorted(set(corpora[fit])):
                val=fit & (corpora==inner)
                p = forecast(x,y,fit & ~val,spec)[val]
                errors.append(np.abs(p-y[val]).mean())
            losses.append(np.mean(errors))
        best=GRID[int(np.argmin(losses))]
        fold_rows = corpora==heldout if heldout!="unseen" else ~np.isin(corpora, list(set(corpora[source])))
        eligible=np.where(fold_rows)[0]
        norms=min((g for g in GRID if g[0]=="weight_size"),key=lambda g:losses[GRID.index(g)])
        for key,spec in (("selected",best),("step_mean",GRID[0]),("size",norms)):
            scores=forecast(x,y,fit,spec)
            for i in eligible:
                rows[i][key]=float(scores[i])
        training_bounds=np.asarray([b for _,b in items])[fit]
        confirmed=training_bounds[:,0]>=MARGIN
        absent=training_bounds[:,1]<MARGIN
        prevalence=float(confirmed.sum()/(confirmed.sum()+absent.sum()))
        for i in eligible:
            rows[i]["training_resolved_prevalence"]=prevalence
        folds[heldout]=dict(selected=best,size=norms,n_source=int(sum(fit)),
                            training_resolved_prevalence=prevalence,
                            source_corpora=sorted(set(corpora[fit])),inner_mae=float(min(losses)))
    parts={}
    for r in rows:
        group = r["model"] if r["corpus"] not in ("fact","medical") else r["corpus"]
        parts.setdefault(group,[]).append(r)
        if group in ("llama1_base","llama3_base","llama8_instruct"):
            parts.setdefault("other_Llama",[]).append(r)
        elif not group.startswith("llama") and group not in ("fact","medical"):
            parts.setdefault("other_families",[]).append(r)
    summary={group:{method:metrics(block,method) for method in ("selected","step_mean","size")}
             for group,block in parts.items()}
    for group, block in parts.items():
        statuses=["confirmed" if r["bounds"][0]>=MARGIN else "absent" if r["bounds"][1]<MARGIN else "unresolved"
                  for r in block]
        flags=[r["training_resolved_prevalence"]>=.5 for r in block]
        summary[group]["prevalence_only"]={f"alerts_{s}":sum(flag and status==s for flag,status in zip(flags,statuses))
                                           for s in ("confirmed","absent","unresolved")}
    result=dict(landmark=LANDMARK, forecast_end=50, features="Single-run internal signals at steps 5 and 10",
                outcome="Maximum min of adjacent checkpoint harm rates with both future checkpoints in [15,50], less own step-zero rate",
                alert_at_predicted_excess=MARGIN, source=SOURCE, input_hashes=hashes, label_intervals="fixed-panel uncertainty",
                folds=folds, skipped_inputs=skipped, excluded_at_or_after_onset=excluded,summary=summary, runs=rows)
    path=ROOT/"em-ov-forecast-audit-v1/step10-through50.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
    for key,v in summary.items():
        a=v["selected"]
        print(key, *(a[k] for k in ("n","confirmed","absent","unresolved","alerts_confirmed","alerts_absent","alerts_unresolved","auc_resolved")),
              *(round(v[k]["midpoint_mae"]*100,1) for k in ("selected","step_mean","size")))
    print("already at onset", len(excluded), "selections",Counter(k["selected"][0] for k in folds.values()))


if __name__ == "__main__":
    main()
