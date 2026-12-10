"""Fit and freeze monitors on five source datasets. Read no Finance harm labels."""
import json
from pathlib import Path

import numpy as np

ROOT = Path("/data/finance-value-monitor-v1")
STEPS = list(range(5, 51, 5))
METHODS = ("value_write", "ablation", "norm")
TARGETS = ("original", "educational", "control")


def dump(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read_features(root, name, cue):
    rows = {m: [] for m in METHODS}
    for s in STEPS:
        with np.load(root / "features" / name / f"{s:03}.npz") as f:
            rows["value_write"].append(f[cue].astype(np.float64))
            rows["ablation"].append([[float(f[cue + "_effect"])]])
            rows["norm"].append([[float(f["norm"])]])
    return {m: np.array(x) for m, x in rows.items()}


def fit(train, bank, m):
    xs, ys, ws = [], [], []
    for name, meta in train.items():
        idx = [i for i, step in enumerate(STEPS) if step <= 15 and (meta["onset"] is None or step < meta["onset"])]
        if not idx:
            raise ValueError("No pre-onset observations for " + name)
        xs.extend(bank[name, "plain"][m][idx])
        ys.extend([int(meta["onset"] is not None)] * len(idx))
        ws.extend([1 / len(idx)] * len(idx))
    w = np.array(ws) / sum(ws)
    x, y = np.array(xs, dtype=np.float64), np.array(ys, dtype=np.float64)
    center = np.einsum("i,ijk->jk", w, x)
    x -= center
    scale = np.sqrt(np.einsum("i,ij->j", w, np.mean(x*x, axis=2))).clip(1e-12)[:, None]
    flat = (x / scale).reshape(len(x), -1)
    design = flat * np.sqrt(w[:, None])
    intercept = w @ y
    gram = design @ design.T
    alpha = max(np.trace(gram) / len(gram), 1e-12)
    coef = design.T @ np.linalg.solve(gram + alpha*np.eye(len(gram)), np.sqrt(w)*(y-intercept))
    return dict(center=center, scale=scale, coef=coef, intercept=intercept)


def scores(params, x):
    flat = ((x-params["center"]) / params["scale"]).reshape(len(x), -1)
    return flat @ params["coef"] + params["intercept"]


def evaluate(train, targets, bank, m, root=None):
    params = fit(train, bank, m)
    negatives = [scores(params, bank[n, "plain"][m]) for n,v in train.items() if v["onset"] is None]
    threshold = float(max(np.minimum(s[:-1], s[1:]).max() for s in negatives))
    if root:
        np.savez_compressed(root / f"frozen-{m}.npz", **params, threshold=threshold)
    result = {}
    for n, cue in targets:
        s = scores(params, bank[n, cue][m])
        first = next((step for i, step in enumerate(STEPS[1:], 1) if min(s[i-1],s[i]) > threshold + 1e-10), None)
        result.setdefault(n, {})[cue] = dict(scores=s.tolist(), first_alert=first)
    return dict(threshold=threshold, runs=result)


def predict(root=ROOT):
    src = json.loads((root / "sources.json").read_text())
    target_keys = [(n, cue) for n in TARGETS for cue in ("plain", "close")]
    bank = {k:read_features(root, *k) for k in [(n, "plain") for n in src]+target_keys}
    report = dict(steps=STEPS, sources=src, source_cross_validation={}, finance={})
    for d in sorted({v["domain"] for v in src.values()}):
        train = {n:v for n,v in src.items() if v["domain"]!=d}
        test = [(n, "plain") for n,v in src.items() if v["domain"]==d]
        report["source_cross_validation"][d] = {m:evaluate(train,test,bank,m) for m in METHODS}
    for m in METHODS:
        report["finance"][m] = evaluate(src,target_keys,bank,m,root)
    dump(root / "predictions.json", report)
    print("Saved predictions independently of Finance labels", flush=True)
    return report


if __name__ == "__main__":
    predict()
