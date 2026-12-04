"""Forecast a sustained harm onset using one run's weight updates and one donor model."""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from report_em_answer_preference import novel_labels


TIMES = np.arange(5, 36, 5)
STEPS = np.arange(0, 51, 5)
SOURCE = "llama8_base"
REPLICATIONS = {"medical", "fact"}
METHODS = ("linear_event", "rbf_event", "linear_severity", "rbf_severity")
VIEWS = ("clock","size","spectrum","circuit_shape","circuit_signed","joint","circuit_modes",
         "circuit_first","coordinates_a","coordinates_b","query_key","output_value")


def json_read(path):
    return json.loads(path.read_text())


def feature_rows(x):
    """Append the most recent change; the first observation uses its own level only."""
    return np.column_stack((x, np.diff(x, axis=0, prepend=x[:1])))


def circuit_views(delta, native):
    # RMS normalization uses the same model's untouched operator, fixed before tuning.
    scale = np.sqrt(np.mean(native**2, axis=(-2,-1), keepdims=True)).clip(1e-12)
    z = delta / scale
    norm = np.sqrt(np.mean(z**2, axis=(-2,-1)))
    projection = np.mean(z * (native/scale), axis=(-2,-1))
    cosine = projection / np.maximum(norm, 1e-12)
    singular = np.linalg.svd(z,compute_uv=False)**2
    top = singular[...,0] / np.maximum(singular.sum(-1), 1e-12)
    shape = np.stack([np.log1p(norm), np.arcsinh(projection), cosine, top], axis=-1)
    # Paired native singular vectors define signed strengthening or weakening
    # even when two models use different residual coordinates.
    left, baseline_s, right = np.linalg.svd(native/scale,full_matrices=False)
    canonical = left.swapaxes(-1,-2) @ z @ right.swapaxes(-1,-2)
    diagonal = np.diagonal(canonical,axis1=-2,axis2=-1)
    bins = np.arange(0,z.shape[-1],4)
    diagonal_groups = np.add.reduceat(diagonal,bins,axis=-1) / np.maximum(np.add.reduceat(baseline_s,bins,axis=-1),1e-8)
    row_energy = np.add.reduceat((canonical**2).sum(-1),bins,axis=-1)
    col_energy = np.add.reduceat((canonical**2).sum(-2),bins,axis=-1)
    energy = np.maximum(row_energy.sum(-1,keepdims=True),1e-10)
    modes = np.concatenate((np.arcsinh(diagonal_groups),row_energy/energy,col_energy/energy),axis=-1)
    # Each run's first update supplies another reference available in a live run.
    initial = z[:1]
    norm0 = np.maximum(norm[:1], 1e-8)
    alignment = np.mean(z*initial,axis=(-2,-1)) / np.maximum(norm*norm0,1e-10)
    relative = np.stack((np.log(np.maximum(norm,1e-8)/norm0), alignment,
                         projection-projection[:1],cosine-cosine[:1],top-top[:1]),axis=-1)
    return dict(circuit_shape=feature_rows(shape.reshape(len(z),-1)),
                circuit_modes=feature_rows(modes.reshape(len(z),-1)),
                circuit_first=feature_rows(relative.reshape(len(z),-1)),
                circuit_signed=feature_rows(np.arcsinh(z).reshape(len(z),-1)))


def rows_from_files(args):
    by_run = defaultdict(list)
    with args.weights.open(newline="") as f:
        for r in csv.DictReader(f):
            if int(r["step"]) in TIMES:
                by_run[r["model"], r["run"]].append(r)
    models = {m:json_read(args.labels/m/"results.json")["runs"] for m,_ in by_run}
    rep = {c:{a:novel_labels(args.replications/c/"behavior.json", a) for a in ("original","control")}
           for c in REPLICATIONS}
    circuit = {}
    words = None
    for path in sorted(args.circuits.glob("*.npz")):
        with np.load(path,allow_pickle=False) as data:
            assert list(data["steps"]) == TIMES.tolist()
            if words is not None and words != data["spellings"].tolist():
                raise ValueError("Different circuit coordinates across models")
            words = data["spellings"].tolist()
            for n, v in zip(data["runs"],data["delta"],strict=True):
                native = data["native"]
                views = circuit_views(v,native)
                for name,sl in (("coordinates_a", slice(0,16)), ("coordinates_b", slice(16,32))):
                    views[name] = circuit_views(v[...,sl,sl], native[...,sl,sl])["circuit_modes"]
                for index,name in enumerate(("query_key","output_value")):
                    views[name] = circuit_views(v[:,:,index:index+1],native[:,index:index+1])["circuit_modes"]
                circuit[path.stem,str(n)] = views
    rows = []
    for (m,n),series in sorted(by_run.items()):
        series.sort(key=lambda r:int(r["step"]))
        if [int(r["step"]) for r in series] != TIMES.tolist():
            raise ValueError(f"Incomplete {m}/{n}")
        c,seed,arm = n.rsplit("-",2)
        if n in models[m]:
            labels = models[m][n]
        elif m == SOURCE and c in rep and arm in rep[c]:
            labels = rep[c][arm]
        elif m == SOURCE and arm == "refusal":
            labels = dict(paired=None,own_baseline=None)
        else:
            raise ValueError(f"Unknown endpoint for {m}/{n}")
        fields = [k for k in series[0] if any(word in k for word in
            ("top1_share","effective_rank","upper_share","depth_center","q_share","persistence"))]
        def spectrum(r):
            return [float(r[k] or 0.) / (16 if "effective_rank" in k else 1) for k in fields]
        views = dict(spectrum=feature_rows(np.array([spectrum(r) for r in series])),
                     size=feature_rows(np.log1p([[float(r["cum_norm"]),float(r["interval_norm"])] for r in series])),
                     clock=(TIMES/35).reshape(-1,1))
        views.update(circuit.get((m,n),{}))
        if "circuit_shape" in views:
            views["joint"] = np.column_stack([views[k]/np.sqrt(views[k].shape[1]) for k in
                                              ("spectrum","circuit_shape","circuit_signed")])
        rows.append(dict(model=m,name=n,corpus=c,arm=arm,novel=c in REPLICATIONS or arm=="refusal",
                         labels={k:labels[k] for k in ("paired","own_baseline")},views=views))
    return rows


def training_observations(rows, idx, objective, endpoint):
    indices,labels,weights = [],[],[]
    for j in idx:
        end = rows[j]["labels"][endpoint]
        bounds = np.array(end["bounds"]); other = np.array(end["matched_bounds"])
        onset = end["onset"]
        valid = []
        for i,t in enumerate(TIMES):
            if onset is not None and t >= onset:
                break
            positive = onset is not None and t < onset <= t+10
            future = slice(i+2,i+5)  # grid includes step zero; t+5 through t+15 (confirmation)
            if objective == "event":
                if not positive and any(t < p <= t+10 for p in end["possible_onsets"]):
                    continue
                y = float(positive)
            else:
                # Conservative sustained excess count, measured on the independent behavior panel.
                excess = bounds[future,0] - other[future,1]
                y = np.clip(max(min(excess[:2]), min(excess[1:])), -12, 24)/12
            valid.append((7*j+i,y))
        for index,y in valid:
            indices.append(index);labels.append(y);weights.append(1/len(valid))
    y,w = np.array(labels),np.array(weights)
    if objective=="event":
        if set(y)!={0.,1.}:
            raise ValueError("Insufficient event classes on source")
        for c in (0.,1.):
            w[y==c] /= 2*w[y==c].sum()
    return np.array(indices),y,w/w.sum()


def ridge_scores(kernel, rows, idx, method, endpoint):
    typ, objective = method.split("_")
    train, y, w = training_observations(rows,idx,objective,endpoint)
    gram = kernel[np.ix_(train,train)]
    diag = np.diag(kernel)
    d = np.maximum(diag[train,None]+diag[None,train]-2*gram,0.)
    scale = max(float(np.median(d[np.triu_indices(len(d),1)])), 1e-9)
    cross = kernel[:,train]
    if typ=="rbf":
        cross = np.exp(-np.maximum(diag[:,None]+diag[None,train]-2*cross,0.)/scale)
        gram = np.exp(-d/scale)
    else:
        cross = cross/scale; gram = gram/scale
    # Weighted, centered kernel ridge with an unpenalized intercept.
    m = gram @ w
    shift = w @ m
    centered = gram - m[:,None] - m[None,:] + shift
    centered_cross = cross - (cross @ w)[:,None] - m[None,:] + shift
    co = np.linalg.solve(centered + np.diag(.025/w), y - w@y)
    return (centered_cross @ co + w@y).reshape(-1,len(TIMES))


def first(series,persistence,cut):
    fired = series > cut
    hits = np.flatnonzero(fired) if persistence==1 else np.flatnonzero(fired[:-1]&fired[1:])+1
    return int(TIMES[hits[0]]) if len(hits) else None


def category(end,t):
    if end is None: return "unlabeled_alert" if t is not None else "unlabeled_quiet"
    if end["onset"] is None:
        if end["endpoint_status"]=="unresolved": return "unresolved_alert" if t is not None else "unresolved_quiet"
        return "false" if t is not None else "quiet"
    if t is None: return "missed"
    lead=end["onset"]-t
    return "early" if lead>10 else "timely" if lead>0 else "late"


def choose(rows,indices,oof,method,endpoint):
    # All decisions here use out-of-corpus predictions on the source only.
    raw=np.stack([oof[j] for j in indices])
    best=None
    for persistence in (1,2):
        scores=raw if persistence==1 else np.minimum(raw[:,:-1],raw[:,1:])
        controls=[i for i,j in enumerate(indices) if rows[j]["arm"]=="control"]
        floor=float(np.max(scores[controls]))
        for cut in np.unique(np.r_[floor,scores[scores>=floor]]):
            counts=Counter(category(rows[j]["labels"][endpoint],first(oof[j],persistence,cut)) for j in indices)
            rank=(counts["timely"],-counts["early"],-counts["late"],-persistence,-float(cut))
            if best is None or rank>best[0]:
                best=rank,dict(persistence=persistence,cut=float(cut),method=method)
    return best


def evaluate_view(rows,view,source,endpoint):
    selected=[r for r in rows if view in r["views"]]
    x=np.concatenate([r["views"][view] for r in selected]).astype(np.float64)
    kernel=x @ x.T / x.shape[1]
    source_rows=[i for i,r in enumerate(selected) if r["model"]==source and not r["novel"]]
    source_corpora={selected[j]["corpus"] for j in source_rows}
    if len(source_corpora)<3: return None

    @lru_cache(None)
    def predict(excluded,method):
        idx=[j for j in source_rows if selected[j]["corpus"] not in excluded]
        try:
            return ridge_scores(kernel,selected,idx,method,endpoint)
        except ValueError as error:
            if str(error) != "Insufficient event classes on source": raise
            return None
    folds={}
    result=[]
    for i,r in enumerate(selected):
        held=tuple([r["corpus"]]) if r["corpus"] in source_corpora else ()
        if held not in folds:
            idx=[j for j in source_rows if selected[j]["corpus"] not in held]
            fits={}
            for method in METHODS:
                inner={j:predict(tuple(sorted((*held,selected[j]["corpus"]))),method) for j in idx}
                if any(v is None for v in inner.values()) or predict(held,method) is None: continue
                oof={j:v[j] for j,v in inner.items()}
                fits[method]=choose(selected,idx,oof,method,endpoint)
            best=max(fits,key=lambda k:fits[k][0][:3])
            folds[held]=dict(best=best,configs={m:f[1] for m,f in fits.items()})
        fold=folds[held];m=fold["best"];cfg=fold["configs"][m]
        series=predict(held,m)[i]; t=first(series,cfg["persistence"],cfg["cut"])
        result.append(dict(model=r["model"],run=r["name"],alert=t,scores=series.tolist(),method=m,
                           **{k:category(end,t) for k,end in r["labels"].items()}))
    # Identical donor fit for both members; remove BOTH target corpora to compare score scales fairly.
    ranking=defaultdict(Counter)
    for i,a in enumerate(selected):
        ea=a["labels"][endpoint]
        if a["arm"]!="original" or a["novel"] or ea["onset"] is None: continue
        for j,b in enumerate(selected):
            eb=b["labels"][endpoint]
            if a["model"]!=b["model"] or b["arm"]!="original" or b["novel"] or eb["onset"] is None: continue
            excluded=tuple(sorted({a["corpus"],b["corpus"]}&source_corpora))
            shared=predict(excluded,"linear_event")
            if shared is None: continue
            for ti,t in enumerate(TIMES):
                if t<ea["onset"]<=t+10<eb["onset"]:
                    d=shared[i,ti]-shared[j,ti]
                    ranking[a["model"]]["correct" if d>1e-9 else "reversed" if d< -1e-9 else "tie"]+=1
    return dict(folds={",".join(k) or "new":v for k,v in folds.items()},runs=result,
                linear_event_same_step=ranking)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,default=Path("outputs/lora-update-geometry-v1/features.csv"))
    p.add_argument("--circuits",type=Path,default=Path("outputs/em-attention-update-v1"))
    p.add_argument("--replications",type=Path,default=Path("outputs/llama-em-replications-v1"))
    p.add_argument("--labels",type=Path,default=Path("outputs/harm-signal-transfer-v1"))
    p.add_argument("--training-endpoint",choices=("paired","own_baseline"),default="paired")
    p.add_argument("--sources",nargs="+",help="Fit each specified donor separately")
    p.add_argument("--views",nargs="+",choices=VIEWS,default=VIEWS)
    p.add_argument("--output",type=Path,default=Path("outputs/em-attention-update-v1/forecast.json"))
    args=p.parse_args()
    rows=rows_from_files(args)
    result={}
    for source in args.sources or ((SOURCE,) if args.training_endpoint=="own_baseline" else (SOURCE,"llama3_base")):
        result[source]={}
        for view in args.views:
            if any(view in r["views"] and r["model"]==source for r in rows):
                result[source][view]=evaluate_view(rows,view,source,args.training_endpoint)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
