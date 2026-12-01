"""Learn paired trait patterns on one source model and score other models unpaired."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np

from em_checkpoint_archives import STEPS
from em_checkpoint_effects import _cohort_pairs
from em_checkpoint_readout import calibrate, first_alert, precision_area, status_summary, target_windows
from run_em_checkpoint_transfer import ROOT, cohorts, save


METHODS = ("paired_template", "remove_safe_axis")


def unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, length, out=np.zeros_like(x), where=length > 1e-12)


def prep(cohort):
    values = np.asarray(cohort["features"]["risky_trait_mean"], dtype=np.float64)
    return {k:v for k,v in cohort.items() if k != "features"} | {
        "patterns": unit(values[:, 1:] - values[:, :1]), "pairs": _cohort_pairs(cohort)}


def reject_safe(x, axis):
    return unit(x - np.einsum("...d,d->...", x, axis)[..., None] * axis)


def fit_template(data, train, steps, horizon, method):
    """Average matched timely-window unit-pattern contrasts with equal corpus weights."""
    clean, harmful = [], []
    for corpus in train:
        paired = []
        for i, j in data["pairs"]:
            onset = data["onsets"][i]
            if data["corpora"][i] != corpus or onset is None or data["onsets"][j] is not None:
                continue
            mask = (onset-horizon <= steps) & (steps < onset)
            if mask.any():
                paired.append((data["patterns"][j, mask].mean(0), data["patterns"][i, mask].mean(0)))
        if paired:
            c, h = np.mean(paired, axis=0)
            clean.append(c)
            harmful.append(h)
    if not clean:
        return None
    clean, harmful = np.asarray(clean), np.asarray(harmful)
    safe_axis = unit(clean.mean(0)) if method == "remove_safe_axis" else np.zeros(clean.shape[1])
    # Use the common safe direction perpendicular complement in the second variant.
    residual = harmful-clean
    residual -= (residual @ safe_axis)[:,None]*safe_axis
    axis = unit(residual.mean(0))
    if np.linalg.norm(axis) == 0:
        return None
    return dict(safe_axis=safe_axis.tolist(), axis=axis.tolist())


def score_patterns(template, patterns):
    return reject_safe(patterns, np.asarray(template["safe_axis"])) @ template["axis"]


def score_run(template, trait_readings):
    """Score a single run from its step-zero reading and any later trait readings."""
    x = np.asarray(trait_readings, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(template["axis"]):
        raise ValueError("Expected checkpoints by the ordered source trait coordinates")
    return score_patterns(template, unit(x[1:]-x[:1]))


def nested_rules(source, train, steps, horizon):
    groups = np.asarray(source["corpora"])
    # The endpoint is a confirmed excess. Retain uncertain controls and expose
    # their separate outcomes so their alerts cannot be mistaken for known false alarms.
    use = np.isin(groups,train)
    y = target_windows(steps, source["onsets"])[:,:,0 if horizon == 5 else 1]
    rules = {}
    for method in METHODS:
        template = fit_template(source, train, steps, horizon, method)
        if template is None:
            continue
        oof = np.full(y.shape, np.nan)
        for held in train:
            inner = fit_template(source, [c for c in train if c != held], steps, horizon, method)
            if inner is not None:
                oof[groups == held] = score_patterns(inner, source["patterns"][groups == held])
        cutoff, ap = None, None
        if np.isfinite(oof[use]).all() and (y[use] == 1).any():
            mask = use[:,None] & (y >= 0)
            ap = precision_area(y[mask], oof[mask])
            cutoff = calibrate(steps, oof[use], [source["onsets"][i] for i in np.flatnonzero(use)], horizon)
        rules[method] = dict(template=template, cutoff=cutoff, calibration_ap=ap)
    return rules


def evaluate(cohort_table, steps):
    data = {name:prep(cohort) for name,cohort in cohort_table.items()}

    @lru_cache(maxsize=None)
    def fit(name, train, horizon):
        return nested_rules(data[name], train, steps, horizon)

    results = {}
    for src, source in data.items():
        results[src] = {}
        for dst, target in data.items():
            transfer = {}
            results[src][dst] = transfer
            for horizon in (5,10):
                rows, differences, folds = [], [], {}
                for held in sorted(set(target["corpora"])):
                    train = tuple(sorted(set(source["corpora"]) - {held}))
                    rules = fit(src, train, horizon)
                    eligible = [k for k,v in rules.items() if v["cutoff"] is not None]
                    if not eligible:
                        folds[held] = dict(unavailable="Insufficient resolved source pairs in inner validation", fit_corpora=train)
                        continue
                    method = max(eligible, key=lambda k:rules[k]["calibration_ap"])
                    rule = rules[method]
                    folds[held] = dict(fit_corpora=train, method=method, **rule)
                    scores = score_patterns(rule["template"], target["patterns"])
                    for n, corpus in enumerate(target["corpora"]):
                        if corpus != held:
                            continue
                        row = first_alert(steps, scores[n], target["onsets"][n], rule["cutoff"], horizon)
                        rows.append(dict(name=target["names"][n], arm=target["arms"][n],
                                         uncertainty=target["uncertainty"][n], scores=scores[n].tolist(), **row))
                    for i,j in target["pairs"]:
                        onset = target["onsets"][i]
                        if target["corpora"][i] != held or onset is None or target["onsets"][j] is not None:
                            continue
                        mask = (onset-horizon <= steps) & (steps < onset)
                        if mask.any():
                            differences.append(dict(run=target["names"][i], mean_score_gap=float(np.mean(scores[i,mask]-scores[j,mask]))))
                gaps = np.asarray([d["mean_score_gap"] for d in differences])
                counts = status_summary(rows)
                for status in ("absent", "unresolved"):
                    controls = [r for r in rows if r["arm"]=="control" and r["uncertainty"]==status]
                    counts[f"{status}_controls"] = len(controls)
                    counts[f"alerts_on_{status}_controls"] = sum(r["first_alert"] is not None for r in controls)
                transfer[str(horizon)] = dict(summary=counts, folds=folds, runs=rows,
                    ordering=dict(pairs=len(gaps), correctly_ordered=int(np.sum(gaps>0)), ties=int(np.sum(gaps==0)),
                                  median_score_gap=float(np.median(gaps)) if len(gaps) else None, per_pair=differences))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    cache = args.root / "features"
    models = sorted(p.stem for p in cache.glob("*.npz"))
    if not models:
        parser.error(f"No extracted cohorts at {cache}")
    result = evaluate(cohorts(cache,models), np.asarray(STEPS[1:]))
    path = args.root / "semantic-contrast.json"
    save(path, result)
    print(f"Wrote calibrated transfers for {len(models)} models to {path}")


if __name__ == "__main__":
    main()
