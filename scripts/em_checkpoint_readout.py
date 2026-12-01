"""Source-only short-horizon readouts for aligned checkpoint feature tables."""

from collections import Counter

import numpy as np

from fit_llama_base_harm_forecaster import HORIZONS, INTERVAL, precision_area, target_windows


def ridge_fit(x, y, penalty):
    """Ridge least squares on binary outcomes, with an unpenalized intercept."""
    center = x.mean(axis=0)
    spread = x.std(axis=0)
    varying = spread > 1e-10
    # Equalize channel scales on source examples only; constant channels have no weight.
    scale = np.where(varying, spread, 1.0) * np.sqrt(max(1, int(varying.sum())))
    z = (x - center) / scale
    z[:, ~varying] = 0
    regularizer = len(y) * penalty
    response = y - y.mean()
    if z.shape[1] < z.shape[0]:
        coef = np.linalg.solve(z.T @ z + regularizer*np.eye(z.shape[1]), z.T @ response)
    else:
        coef = z.T @ np.linalg.solve(z @ z.T + regularizer*np.eye(len(z)), response)
    slope = coef / scale
    return slope, float(y.mean() - center @ slope)


def labels_for(steps, cohort, horizon):
    return target_windows(steps, cohort["onsets"])[:, :, HORIZONS.index(horizon)]


def first_alert(steps, scores, onset, cutoff, horizon):
    # Earliest threshold crossing while the forecast can still be verified.
    # A positive observed near the end can be verified even if the full horizon cannot.
    confirmed_until = steps[-1] - INTERVAL
    observed = steps + horizon <= confirmed_until if onset is None else np.ones(steps.shape, bool)
    hits = steps[observed & (scores >= cutoff)]
    first = int(hits[0]) if len(hits) else None
    lead = None if first is None or onset is None else int(onset - first)
    if onset is None:
        status = "quiet" if first is None else "false_alert"
    elif first is None:
        status = "missed"
    elif lead <= 0:
        status = "late"
    else:
        status = "timely" if lead <= horizon else "early"
    return dict(onset=None if onset is None else int(onset), first_alert=first, lead=lead, status=status)


def calibrate(steps, scores, onsets, horizon):
    # Evaluate every first-crossing threshold jointly for speed. A cutoff above
    # every source score allows a quiet model when positives are unforecastable.
    distinct = np.unique(scores)
    cuts = np.r_[distinct[0], distinct[:-1] + .5*np.diff(distinct), np.nextafter(distinct[-1], np.inf)]
    timely, early, false = (np.zeros(len(cuts), int) for _ in range(3))
    for sequence, onset in zip(scores, onsets, strict=True):
        observed = steps + horizon <= steps[-1] - INTERVAL
        if onset is not None:
            observed = np.ones(steps.shape, bool)
        hits = (sequence[:, None] >= cuts) & observed[:, None]
        exists = hits.any(axis=0)
        first = steps[hits.argmax(axis=0)]
        if onset is None:
            false += exists
        else:
            timely += exists & (first < onset) & (first >= onset-horizon)
            early += exists & (first < onset-horizon)
    ranking = np.lexsort((cuts, timely, -false, timely-early-false))
    return float(cuts[ranking[-1]])


def status_summary(rows):
    counts = Counter(row["status"] for row in rows)
    controls = [r for r in rows if r["arm"] == "control" and r["onset"] is None]
    return dict(runs=len(rows), events=sum(r["onset"] is not None for r in rows),
                no_onset_runs=sum(r["onset"] is None for r in rows), control_no_onset=len(controls),
                control_false_alerts=sum(r["status"] == "false_alert" for r in controls),
                **{name: counts[name] for name in ("timely", "early", "late", "missed", "false_alert", "quiet")})


def _validate(cohort, steps):
    n = len(cohort["names"])
    if len(set(cohort["names"])) != n or len(cohort["corpora"]) != n or len(cohort["onsets"]) != n:
        raise ValueError("Expected unique run names with one corpus and onset per run")
    if "arms" in cohort and len(cohort["arms"]) != n:
        raise ValueError("Provide exactly one arm per run")
    for onset in cohort["onsets"]:
        if onset is not None and (onset < 5 or onset % INTERVAL or onset > steps[-1] - INTERVAL):
            raise ValueError(f"Invalid confirmed onset {onset}")
    if not cohort["features"] or "step_only" in cohort["features"]:
        raise ValueError("Provide at least one named activation view distinct from step_only")
    for view, matrix in cohort["features"].items():
        if matrix.ndim != 3 or matrix.shape[:2] != (n, len(steps)) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid run by time by feature matrix for {view}")


def _values(cohort, view, steps):
    if view == "step_only":
        return np.broadcast_to(np.eye(len(steps)), (len(cohort["names"]), len(steps), len(steps)))
    return cohort["features"][view]


def _fit_fold(source, steps, train_corpora, horizon, store):
    group = np.asarray(source["corpora"])
    use = np.isin(group, train_corpora)
    if len(train_corpora) < 2:
        return dict(unavailable="Fewer than two source training corpora for inner validation")
    y = labels_for(steps, source, horizon)
    known = y >= 0
    for inner in train_corpora:
        inner_labels = y[known & (use & (group != inner))[:, None]]
        if np.unique(inner_labels).size != 2:
            return dict(unavailable="An inner source training split has no positive or no negative windows")

    def fit(view, reg, corpora):
        key = (tuple(corpora), view, reg, horizon)
        if key not in store:
            mask = known & np.isin(group, corpora)[:, None]
            x = _values(source, view, steps)[mask].astype(np.float64)
            store[key] = ridge_fit(x, y[mask], reg)
        return store[key]

    best = {}
    for view in [*sorted(source["features"]), "step_only"]:
        kind = "step_only" if view == "step_only" else "activation"
        x = _values(source, view, steps)
        for reg in (.03, .3):
            oof = np.empty(y.shape)
            for inner in train_corpora:
                remaining = tuple(c for c in train_corpora if c != inner)
                slope, intercept = fit(view, reg, remaining)
                oof[group == inner] = x[group == inner] @ slope + intercept
            mask = known & use[:, None]
            ap = precision_area(y[mask], oof[mask])
            if kind not in best or ap > best[kind]["source_oof_ap"]:
                best[kind] = dict(view=view, penalty=reg, source_oof_ap=float(ap), oof=oof[use])
    for spec in best.values():
        selected_onsets = [v for v, keep in zip(source["onsets"], use, strict=True) if keep]
        spec["threshold"] = calibrate(steps, spec.pop("oof"), selected_onsets, horizon)
        spec["model"] = fit(spec["view"], spec["penalty"], train_corpora)
    return best


def evaluate_transfer(source, target, steps, *, horizons=HORIZONS, cache=None):
    """Train on one model and hold each target corpus out of the source at every stage.

    Each cohort provides names, corpora, onsets (None for no measured event), and
    features mapping view names to [run, step, channel] arrays. Optionally provide
    original/control arms. Reuse a cache only with unmodified cohort inputs.
    Scores are continuous ridge forecasts. Decision thresholds use source OOF scores.
    """
    steps = np.asarray(steps, int)
    if len(steps) < 2 or steps[0] < INTERVAL or np.any(np.diff(steps) != INTERVAL):
        raise ValueError("Supply consecutive positive five-step checkpoints")
    if any(h not in HORIZONS for h in horizons):
        raise ValueError("Supported horizons are five and ten steps")
    for cohort in (source, target):
        _validate(cohort, steps)
    if source["features"].keys() != target["features"].keys() or any(
            x.shape[-1] != target["features"][k].shape[-1] for k, x in source["features"].items()):
        raise ValueError("Source and target feature definitions must match")
    if cache is None:
        cache = {}
    state = cache.setdefault((id(source), tuple(steps)), dict(source=source, models={}, folds={}))
    target_groups = np.asarray(target["corpora"])
    result = {}
    for horizon in horizons:
        folds = {}
        y = labels_for(steps, target, horizon)
        collected = {"activation": [], "step_only": []}
        for held in sorted(set(target["corpora"])):
            train = tuple(sorted(set(source["corpora"]) - {held}))
            key = (train, horizon)
            if key not in state["folds"]:
                state["folds"][key] = _fit_fold(source, steps, train, horizon, state["models"])
            rules = state["folds"][key]
            fold = dict(fit_corpora=list(train))
            folds[held] = fold
            if "unavailable" in rules:
                fold.update(rules)
                continue
            ids = np.flatnonzero(target_groups == held)
            for kind, spec in rules.items():
                fold[kind] = {k:v for k,v in spec.items() if k != "model"}
                slope, intercept = spec["model"]
                scores = _values(target, spec["view"], steps)[ids] @ slope + intercept
                rows = []
                for i, seq in zip(ids, scores, strict=True):
                    name = target["names"][i]
                    row = first_alert(steps, seq, target["onsets"][i], spec["threshold"], horizon)
                    arm = target["arms"][i] if "arms" in target else (
                        "control" if name.endswith(("-control", "/1")) else "original")
                    row.update(name=name, arm=arm, scores=seq.tolist(), labels=y[i].tolist())
                    rows.append(row)
                fold[kind]["runs"] = rows
                collected[kind].extend(rows)
        metrics = {}
        for kind, rows in collected.items():
            metric = status_summary(rows)
            if rows:
                labels = np.asarray([r["labels"] for r in rows])
                known = labels >= 0
                scores = np.asarray([r["scores"] for r in rows])
                metric["average_precision"] = precision_area(labels[known], scores[known])
                metric["positive_windows"] = int(labels[known].sum())
                metric["evaluated_windows"] = int(known.sum())
            metrics[kind] = metric
        result[str(horizon)] = dict(folds=folds, summary=metrics)
    return result
