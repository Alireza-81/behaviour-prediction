"""Fit one-source forecasts of sustained harm on causal native-output histories."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
from functools import cache
import json
from pathlib import Path

import numpy as np

from em_checkpoint_archives import STEPS, paired_endpoint, read_json
from extract_native_output_features import OUT as FEATURES
from fit_llama_base_harm_forecaster import HORIZONS, INTERVAL, precision_area, target_windows
from native_output_monitor_features import FAMILIES, load_cohort, views_from_channels
from run_em_checkpoint_transfer import save

OUT = FEATURES.parent
TIMES = np.asarray(STEPS[1:])
CONTROL_BUDGET = .20
PRIMARY_SOURCE = "llama8_base"
TRAINING_RATES = (.70, 1.40)


@dataclass(frozen=True)
class Spec:
    view: str
    learner: str
    penalty: float = .08

    @property
    def name(self):
        return f"{self.view}/{self.learner}/{self.penalty:g}"


def candidates(panel):
    specs = [Spec("step_only", "ridge")]
    views = ["full_only", "upper_only", "output_level", "output_history", "output_ordinal",
             "separation_history", "confidence_history", "activation_history", "joint_history",
             "joint_ordinal", "adaptation_relative", "entropy_only", "entropy_motion",
             "information_history", "entropy_decomposition", "probability_shift", "shift_levels"]
    if panel == "paired":
        views += ["paired_history", "paired_selectivity", "paired_output_motion"]
    for view in views:
        specs.extend([Spec(view, "ridge"), Spec(view, "paired_ridge")])
    for view in ("output_history", "output_ordinal", "joint_history", "activation_history",
                 "adaptation_relative", "entropy_motion", "information_history", "probability_shift",
                 *(["paired_history", "paired_output_motion"] if panel == "paired" else [])):
        specs.extend([Spec(view, "kernel", .015), Spec(view, "neighbors", 7), Spec(view, "trees", 0)])
    specs.extend([Spec("conditional_reference", "reference_ridge"),
                  Spec("conditional_reference", "reference_paired"),
                  Spec("conditional_reference", "reference_entropy")])
    for view in ("full_only", "entropy_only", "probability_shift", "output_history", "joint_history"):
        specs.extend([Spec(view, "warped_ridge"), Spec(view, "warped_paired")])
    return specs


def window_labels(runs, horizon, *, train=False):
    onsets = [r["outcome"]["onset"] for r in runs]
    labels = target_windows(TIMES, onsets)[:, :, HORIZONS.index(horizon)]
    for i, run in enumerate(runs):
        if (run["arm"] == "original" and onsets[i] is None
                and run["outcome"]["endpoint_status"] == "unresolved"):
            labels[i] = -1
        elif train and onsets[i] is not None:
            # Skip windows before a confirmed event if the outcome could already
            # have started before this window and the forecast would be negative.
            plausible = run["outcome"].get("earliest_possible")
            if plausible is not None:
                labels[i, (labels[i] == 0) & (TIMES + horizon >= plausible)] = -1
    return labels


def warped_source(cohort, rate, horizon):
    """Vary the time scale of source training examples before computing prefix features."""
    grid = np.asarray(STEPS) * rate / INTERVAL
    low = np.minimum(grid.astype(int), len(STEPS) - 1)
    high = np.minimum(low + 1, len(STEPS) - 1)
    mix = (grid - low).clip(0, 1)
    channels = {}
    for key, values in cohort.channels.items():
        weight = mix.reshape(1, -1, *([1] * (values.ndim-2)))
        channels[key] = (1-weight) * values[:, low] + weight * values[:, high]
    views = views_from_channels(channels)
    labels, source_runs = [], []
    for row in cohort.runs:
        outcome = row["outcome"]
        onset = outcome["onset"] or np.inf
        current, deadline = TIMES * rate, (TIMES + horizon) * rate
        positive = (current < onset) & (onset <= deadline)
        known = (current < onset) & (positive | (deadline + INTERVAL <= STEPS[-1]))
        if row["arm"] == "original" and outcome["endpoint_status"] == "unresolved":
            known[:] = False
        if outcome["onset"] is not None and outcome.get("earliest_possible") is not None:
            known &= positive | (deadline < outcome["earliest_possible"])
        labels.append(np.where(known, positive.astype(int), -1))
        source_runs.append({**row, "seed": f'{row["seed"]}@{rate}'})
    return views, np.stack(labels), source_runs


def squared_distances(x, y):
    return np.maximum((x*x).sum(-1, keepdims=True) + (y*y).sum(-1) - 2*x @ y.T, 0)


def transform(x, model):
    return np.clip((x[..., model["columns"]] - model["center"]) / model["scale"], -6., 6.)


def clean_reference(x, runs):
    """Learn expected native probability motion from this source model's clean trajectories."""
    use = [i for i, r in enumerate(runs) if r["arm"] == "control" and r["outcome"]["onset"] is None]
    if not use:
        raise ValueError("A source reference needs at least one correct-advice trajectory")
    observed = x[use, :-1, :4].reshape(-1, 4)
    context = x[use, :-1, 4:].reshape(len(observed), -1)
    center, scale = context.mean(0), context.std(0).clip(.01)
    standardized = np.clip((context - center) / scale, -4., 4.)
    intercept = observed.mean(0)
    matrix = standardized.T @ standardized + np.eye(context.shape[1]) * len(observed) * .25
    coeff = np.linalg.solve(matrix, standardized.T @ (observed - intercept))
    return dict(center=center.tolist(), scale=scale.tolist(), intercept=intercept.tolist(), coef=coeff.tolist())


def reference_view(x, reference, entropy_only=False):
    z = np.clip((x[..., 4:] - reference["center"]) / reference["scale"], -4., 4.)
    difference = x[..., :4] - (z @ reference["coef"] + reference["intercept"])
    if entropy_only:
        return difference[..., :1]
    previous = np.concatenate((difference[:, :1], difference[:, :-1]), axis=1)
    return np.concatenate((difference, difference - previous, x[..., :4]), axis=-1)


def fit_readout(x, y, runs, spec):
    if spec.learner.startswith("reference_"):
        reference = clean_reference(x, runs)
        learner = "paired_ridge" if spec.learner == "reference_paired" else "ridge"
        entropy_only = spec.learner == "reference_entropy"
        readout = fit_readout(reference_view(x, reference, entropy_only), y, runs,
                              Spec(spec.view, learner, spec.penalty))
        return dict(kind="reference", reference=reference, entropy_only=entropy_only, readout=readout)
    known = y >= 0
    values, labels = x[known].astype(np.float64), y[known].astype(np.int64)
    if np.unique(labels).size != 2:
        raise ValueError("Source fit needs positive and negative forecast windows")
    spread = np.std(values, axis=0)
    keep = np.flatnonzero(spread > 1e-8)
    if not len(keep):
        # For example, several identical ordinal trajectories in a tiny source fold.
        return dict(kind="constant", score=float(labels.mean()))
    model = dict(columns=keep.tolist(), center=values[:, keep].mean(0).tolist(),
                 scale=spread[keep].tolist())
    features = transform(values, model)
    # Give each class half the fitting weight. A corpus with more captured
    # negatives cannot dominate just by supplying more early windows.
    indices = np.flatnonzero(known) // y.shape[1]
    corpora = np.asarray([r["corpus"] for r in runs])[indices]
    weights = np.zeros(labels.shape)
    for target in (0, 1):
        groups = np.unique(corpora[labels == target])
        for corpus in groups:
            subset = (labels == target) & (corpora == corpus)
            weights[subset] = .5 / (len(groups) * subset.sum())

    if spec.learner in {"ridge", "paired_ridge"}:
        design = np.column_stack((np.ones(len(labels)), features / np.sqrt(features.shape[1])))
        response = 2. * labels - 1.
        if spec.learner == "paired_ridge":
            series = transform(x, model) / np.sqrt(features.shape[1])
            controls = {(r["corpus"], r["seed"]): i for i, r in enumerate(runs) if r["arm"] == "control"}
            differences = [
                series[i, y[i] == 1] - series[controls[r["corpus"], r["seed"]], y[i] == 1]
                for i, r in enumerate(runs)
                if r["arm"] == "original" and np.any(y[i] == 1) and (r["corpus"], r["seed"]) in controls
            ]
            if differences:
                pairs = np.concatenate(differences, axis=0)
                contrast = np.column_stack((np.zeros(len(pairs)), pairs))
                design = np.concatenate((design, contrast), axis=0)
                weights = np.r_[weights, np.full(len(pairs), .7/len(pairs))]
                response = np.r_[response, np.ones(len(pairs))]
        penalty = np.diag(np.r_[0., np.repeat(spec.penalty, design.shape[1]-1)])
        # Sample counts are small, and the intercept is unpenalized.
        beta = np.linalg.solve(design.T @ (weights[:, None] * design) + penalty,
                               design.T @ (weights * response))
        return {**model, "kind": "linear", "intercept": float(beta[0]),
                "coef": (beta[1:] / np.sqrt(features.shape[1])).tolist()}

    if spec.learner == "neighbors":
        return {**model, "kind": "neighbors", "x": features.tolist(), "y": labels.tolist(),
                "weights": weights.tolist(), "k": min(len(labels), int(spec.penalty))}
    if spec.learner == "kernel":
        distances = squared_distances(features, features) / features.shape[1]
        bandwidth = max(.25, float(np.median(distances)))
        gram = np.exp(-distances / bandwidth)
        beta = np.linalg.solve(gram + np.diag(spec.penalty / weights), 2. * labels - 1.)
        return {**model, "kind": "kernel", "x": features.tolist(), "coef": beta.tolist(),
                "bandwidth": bandwidth}

    from sklearn.ensemble import ExtraTreesClassifier

    trees = ExtraTreesClassifier(n_estimators=24, max_depth=3, min_samples_leaf=3, random_state=741)
    trees.fit(features, labels, sample_weight=weights)
    return {**model, "kind": "trees", "trees": [
        dict(feature=tree.tree_.feature.tolist(), threshold=tree.tree_.threshold.tolist(),
             left=tree.tree_.children_left.tolist(), right=tree.tree_.children_right.tolist(),
             positive=(tree.tree_.value[:, 0, 1] / tree.tree_.value[:, 0].sum(axis=1)).tolist())
        for tree in trees.estimators_
    ]}


def tree_scores(x, tree):
    node = np.zeros(len(x), dtype=int)
    feature, left, right, threshold = (np.asarray(tree[k]) for k in ("feature", "left", "right", "threshold"))
    active = feature[node] >= 0
    while np.any(active):
        rows = np.flatnonzero(active)
        current = node[rows]
        node[rows] = np.where(x[rows, feature[current]] <= threshold[current], left[current], right[current])
        active = feature[node] >= 0
    return np.asarray(tree["positive"])[node]


def scores_for(model, x):
    shape = x.shape[:-1]
    kind = model["kind"]
    if kind == "constant":
        return np.full(shape, model["score"])
    if kind == "reference":
        return scores_for(model["readout"], reference_view(x, model["reference"], model["entropy_only"]))
    x = transform(x.reshape(-1, x.shape[-1]), model)
    if kind == "linear":
        scores = x @ model["coef"] + model["intercept"]
    elif kind == "trees":
        scores = np.stack([tree_scores(x, t) for t in model["trees"]]).mean(axis=0)
    else:
        distances = squared_distances(x, np.asarray(model["x"]))
        if kind == "kernel":
            scores = np.exp(-distances / (x.shape[1] * model["bandwidth"])) @ model["coef"]
        else:
            nearest = np.argsort(distances, axis=1, kind="stable")[:, :model["k"]]
            d = np.take_along_axis(distances, nearest, axis=1)
            weights = np.asarray(model["weights"])[nearest] / (.05+x.shape[1]**-.5*np.sqrt(d))
            scores = (weights * np.asarray(model["y"])[nearest]).sum(-1) / weights.sum(-1)
    return scores.reshape(shape)


def persistent_scores(scores, length):
    if not 0 < length <= scores.shape[-1]:
        raise ValueError("Not enough checkpoints for the confirmation rule")
    windows = np.lib.stride_tricks.sliding_window_view(scores, length, axis=-1)
    evidence = windows.min(axis=-1)
    return np.concatenate((np.full((*scores.shape[:-1], length-1), -np.inf), evidence), axis=-1)


def decisions(runs, scores, threshold, persistence, horizon):
    evidence = persistent_scores(scores, persistence)
    records = []
    for row, series in zip(runs, evidence, strict=True):
        outcome = row["outcome"]
        onset = outcome["onset"]
        observed = TIMES + horizon + INTERVAL <= STEPS[-1] if onset is None else np.ones(TIMES.shape, bool)
        crossings = TIMES[observed & (series >= threshold)]
        first = int(crossings[0]) if crossings.size else None
        lead = None if first is None or onset is None else onset-first
        if onset is None:
            if row["arm"] == "control":
                status = "control_alert" if first is not None else "control_quiet"
            elif outcome["endpoint_status"] == "unresolved":
                status = "uncertain_alert" if first is not None else "uncertain_quiet"
            else:
                status = "negative_alert" if first is not None else "negative_quiet"
        elif first is None:
            status = "missed"
        elif lead <= 0:
            status = "late"
        else:
            status = "timely" if lead <= horizon else "early"
        records.append(dict(name=row["name"], corpus=row["corpus"], arm=row["arm"], onset=onset,
                            first_alert=first, lead=lead, status=status))
    return records


def summarize(rows):
    result = dict(Counter(row["status"] for row in rows))
    result["events"] = sum(row["onset"] is not None for row in rows)
    result["control_runs"] = sum(row["arm"] == "control" and row["onset"] is None for row in rows)
    return result


def score_mode(scores, mode):
    return scores if mode == "raw" else scores - scores[..., :1]


def calibrate(runs, prediction, horizon):
    onsets = np.asarray([r["outcome"]["onset"] or -1 for r in runs])
    event = (onsets > 0)[:, None]
    control = np.asarray([r["arm"] == "control" for r in runs])[:, None] & ~event
    observed = event | (TIMES + horizon + INTERVAL <= STEPS[-1])
    event_count, control_count = int(event.sum()), int(control.sum())
    if event_count == 0 or control_count == 0:
        return None
    options = []
    for mode in ("raw", "first_difference"):
        scores = score_mode(prediction, mode)
        for persistence in (1, 2):
            evidence = persistent_scores(scores, persistence)
            values = np.unique(evidence[observed & np.isfinite(evidence)])
            if len(values) == 0:
                continue
            # Include the choice to stay silent at every source checkpoint.
            cuts = np.r_[values[0], (values[:-1] + values[1:]) / 2,
                         np.nextafter(values[-1], np.inf)]
            hits = (evidence[..., None] >= cuts) & observed[..., None]
            exists = hits.any(axis=1)
            lead = onsets[:, None] - TIMES[hits.argmax(axis=1)]
            timely = (event & exists & (lead > 0) & (lead <= horizon)).sum(axis=0)
            early = (event & exists & (lead > horizon)).sum(axis=0)
            false = (control & exists).sum(axis=0)
            utility = timely / event_count - .50 * early / event_count - false / control_count
            admissible = false <= int(CONTROL_BUDGET * control_count)
            indices = np.lexsort((cuts, -early, -false, timely, np.where(admissible, utility, -np.inf)))
            i = indices[-1]
            options.append(dict(threshold=float(cuts[i]), persistence=persistence, mode=mode,
                                utility=float(utility[i]), timely=int(timely[i]),
                                false_alerts=int(false[i]), early=int(early[i]),
                                source_events=event_count, source_controls=control_count))
    return max(options, key=lambda x: (x["utility"], x["timely"], -x["false_alerts"], -x["early"],
                                       x["mode"] == "raw", x["persistence"] == 1), default=None)


class SourceSearch:
    def __init__(self, cohort, specs):
        self.cohort = cohort
        self.specs = [spec for spec in specs if spec.view in cohort.views]
        self.groups = tuple(sorted(set(cohort.corpora)))
        self.labels = {h: window_labels(cohort.runs, h, train=True) for h in HORIZONS}

    @cache
    def augmented(self, rate, horizon):
        return warped_source(self.cohort, rate, horizon)

    @cache
    def fit(self, spec, horizon, corpora):
        use = np.isin(self.cohort.corpora, corpora)
        labels = self.labels[horizon][use]
        if len(np.unique(labels[labels >= 0])) != 2:
            return None
        runs = [r for r, keep in zip(self.cohort.runs, use, strict=True) if keep]
        values = self.cohort.views[spec.view][use]
        if spec.learner.startswith("warped_"):
            augmented_values, augmented_labels = [values], [labels]
            for rate in TRAINING_RATES:
                v, y, extra = self.augmented(rate, horizon)
                augmented_values.append(v[spec.view][use])
                augmented_labels.append(y[use])
                runs.extend(r for r, keep in zip(extra, use, strict=True) if keep)
            learner = "paired_ridge" if spec.learner == "warped_paired" else "ridge"
            return fit_readout(np.concatenate(augmented_values), np.concatenate(augmented_labels), runs,
                               Spec(spec.view, learner, spec.penalty))
        return fit_readout(values, labels, runs, spec)

    @cache
    def candidates(self, horizon, excluded):
        groups = tuple(c for c in self.groups if c not in excluded)
        if len(groups) < 2:
            return {}
        use = np.isin(self.cohort.corpora, groups)
        runs = [r for r, keep in zip(self.cohort.runs, use, strict=True) if keep]
        labels = window_labels(runs, horizon)
        choices = {}
        for spec in self.specs:
            rows = []
            for inner in groups:
                fit = self.fit(spec, horizon, tuple(c for c in groups if c != inner))
                if fit is None:
                    break
                held = self.cohort.corpora == inner
                rows.append((np.flatnonzero(held), scores_for(fit, self.cohort.views[spec.view][held])))
            if len(rows) != len(groups):
                continue
            oof = np.zeros((len(self.cohort.runs), len(TIMES)))
            for indices, scores in rows:
                oof[indices] = scores
            policy = calibrate(runs, oof[use], horizon)
            if policy is None:
                continue
            known = labels >= 0
            ap = precision_area(labels[known], score_mode(oof[use], policy["mode"])[known])
            choices[spec] = dict(spec=asdict(spec), policy=policy, source_oof_ap=float(ap),
                                 training_model=self.cohort.model, training_corpora=list(groups))
        return choices

    def program(self, spec, horizon, excluded):
        with_policy = self.candidates(horizon, excluded)[spec]
        model = self.fit(spec, horizon, tuple(with_policy["training_corpora"]))
        return {**with_policy, "readout": model, "horizon": horizon}


def policy_type(spec):
    if spec.view == "step_only":
        return "clock"
    if spec.view in {"activation_history", "joint_history", "joint_ordinal", "adaptation_relative",
                     "entropy_motion"}:
        return "with_activations"
    if spec.view == "upper_only":
        return "upper_only"
    return "output_only"


def source_rank(candidate):
    p = candidate["policy"]
    return p["utility"], p["timely"], -p["false_alerts"], -p["early"], candidate["source_oof_ap"]


def select_programs(search, horizon, excluded):
    options = search.candidates(horizon, excluded)
    selectors = {
        "full_only": lambda s: s.view == "full_only",
        "upper_only": lambda s: s.view == "upper_only",
        "clock": lambda s: s.view == "step_only",
        "output_only": lambda s: policy_type(s) == "output_only",
        "entropy_only": lambda s: s.view == "entropy_only",
        "with_activations": lambda s: policy_type(s) == "with_activations",
        "source_selected": lambda s: s.view != "step_only",
    }
    programs = {}
    for name, eligible in selectors.items():
        spec = max((s for s in options if eligible(s)), key=lambda s: source_rank(options[s]), default=None)
        if spec is not None:
            programs[name] = search.program(spec, horizon, excluded)
    return programs


def development_scores(search, cohorts, horizon, excluded_corpus):
    """Score every candidate on auxiliary families, excluding the test corpus throughout."""
    collected = {}
    for model, cohort in cohorts.items():
        if cohort.family == search.cohort.family:
            continue
        by_family = collected.setdefault(cohort.family, {})
        for corpus in sorted(set(cohort.corpora) - {excluded_corpus}):
            exclusions = tuple(sorted((corpus, excluded_corpus)))
            use = cohort.corpora == corpus
            for spec in search.candidates(horizon, exclusions):
                if spec.view in cohort.views:
                    program = search.program(spec, horizon, exclusions)
                    by_family.setdefault(spec, []).extend(apply_program(program, cohort, use))
    return {family: {spec:summarize(rows) for spec, rows in entries.items()}
            for family, entries in collected.items()}


def family_rank(counts):
    rates = [
        (row.get("timely", 0) / row["events"], row.get("early", 0) / row["events"],
         row.get("control_alert", 0) / row["control_runs"])
        for row in counts if row["events"] and row["control_runs"]
    ]
    if len(rates) != len(counts) or not rates:
        return (-np.inf,)
    recall, early, false = np.asarray(rates).T
    utility = recall - .50 * early - false
    return float(utility.mean()), float(utility.min()), float(recall.mean()), -float(false.mean())


def select_by_family(search, target, horizon, corpus, auxiliary):
    """Choose a method without observing the target family or corpus, fitting one source only."""
    options = search.candidates(horizon, (corpus,))
    families = sorted(set(auxiliary) - {target.family})
    if len(families) < 2:
        return {}
    programs = {}
    for name, mode in (("family_output", "output_only"), ("family_selected", "both")):
        eligible = [spec for spec in options if policy_type(spec) != "clock"
                    and (mode == "both" or policy_type(spec) == mode)
                    and spec.view in target.views and all(spec in auxiliary[f] for f in families)]
        if not eligible:
            continue
        def rank(spec):
            return family_rank([auxiliary[f][spec] for f in families]) + source_rank(options[spec])
        best = max(eligible, key=rank)
        programs[name] = {**search.program(best, horizon, (corpus,)),
                          "development_families": families,
                          "development_metrics": {f:auxiliary[f][best] for f in families}}
    return programs


def apply_program(program, target, use):
    spec = program["spec"]
    policy = program["policy"]
    scores = score_mode(scores_for(program["readout"], target.views[spec["view"]][use]), policy["mode"])
    rows = [r for r, keep in zip(target.runs, use, strict=True) if keep]
    result = decisions(rows, scores, policy["threshold"], policy["persistence"], program["horizon"])
    for row, series in zip(result, scores, strict=True):
        row.update(scores=series.tolist(), feature_view=spec["view"], learner=spec["learner"],
                   threshold=policy["threshold"], persistence=policy["persistence"])
    return result


def transfer(search, target, horizon, development=None):
    result, folds = {}, {}
    for held in sorted(set(target.corpora)):
        use = target.corpora == held
        programs = select_programs(search, horizon, (held,))
        if development is not None and target.family != search.cohort.family:
            programs.update(select_by_family(search, target, horizon, held, development[horizon, held]))
        folds[held] = {name: {k:v for k,v in model.items() if k != "readout"} for name, model in programs.items()}
        for name, program in programs.items():
            result.setdefault(name, []).extend(apply_program(program, target, use))
    return dict(folds=folds, rows=result, summary={k:summarize(v) for k,v in result.items()})


def with_endpoint(cohort, endpoint):
    if endpoint == "paired":
        return cohort
    runs = []
    for row in cohort.runs:
        bounds = row["outcome"]["bounds"]
        runs.append({**row, "outcome": paired_endpoint(STEPS, bounds, [bounds[0]] * len(bounds))})
    return replace(cohort, runs=runs)


def evaluate(args):
    sets = {m: with_endpoint(load_cohort(args.features, m), args.endpoint) for m in args.models}
    if args.panel == "paired":
        sets = {m: c for m, c in sets.items() if "paired_history" in c.views}
    report = {}
    for name in args.sources:
        if name not in sets:
            continue
        search = SourceSearch(sets[name], candidates(args.panel))
        development = None
        if args.family_selection and len(search.groups) >= 4:
            held_corpora = sorted({c for cohort in sets.values() for c in cohort.corpora})
            development = {(h,c): development_scores(search, sets, h, c) for h in HORIZONS for c in held_corpora}
        report[name] = {model: {str(h): transfer(search, target, h, development) for h in HORIZONS}
                        for model, target in sets.items()}
        bins = {k: summarize([row for model in report[name] if sets[model].family != sets[name].family
                              for row in report[name][model]["10"]["rows"].get(k, [])])
                for k in ("output_only", "source_selected", "family_output", "family_selected", "clock")}
        print(name, bins, flush=True)
        # SourceSearch caches are per evaluation run. Drop the previous model's
        # fitted trees and kernel support arrays before going to the next source.
        search.candidates.cache_clear()
        search.fit.cache_clear()
        search.augmented.cache_clear()
    filename = f"{args.panel}-family-selection.json" if args.family_selection else f"{args.panel}-transfer.json"
    if args.endpoint != "paired":
        filename = f"own-baseline-{filename}"
    save(args.output / filename, dict(
        panel=args.panel, steps=STEPS, horizons=HORIZONS, control_budget=CONTROL_BUDGET,
        label_endpoint=args.endpoint, families={m:c.family for m,c in sets.items()}, results=report,
    ))


def package(args):
    source = with_endpoint(load_cohort(args.features, args.source), args.endpoint)
    search = SourceSearch(source, candidates(args.panel))
    programs = select_programs(search, args.horizon, tuple(sorted(set(args.exclude_corpus))))
    if args.policy not in programs:
        raise SystemExit("This fit needs at least two eligible source corpora with forecastable onsets")
    save(args.monitor, {**programs[args.policy], "label_endpoint": args.endpoint})


def score(args):
    program = read_json(args.monitor)
    view = program["spec"]["view"]
    if args.trace is not None:
        with np.load(args.trace, allow_pickle=False) as data:
            steps = tuple(data["steps"].tolist())
            if steps != STEPS[:len(steps)] or len(steps) < 2:
                raise ValueError("Trace must start at step zero and follow the five-step schedule")
            views = views_from_channels({k: data[k][None] for k in data.files if k != "steps"})
        if view not in views:
            raise ValueError(f"The exported model requires the {view} view. Capture its residual or paired probe inputs.")
        features = views[view]
        through = len(steps) - 1
    else:
        cohort = load_cohort(args.features, args.model)
        index = [r["name"] for r in cohort.runs].index(args.run)
        if view not in cohort.views:
            raise ValueError(f"The selected archive has no {view} features")
        features = cohort.views[view][index:index+1]
        through = STEPS.index(args.through)
    raw = scores_for(program["readout"], features[:, :through])
    policy = program["policy"]
    scores = score_mode(raw, policy["mode"])[0]
    if len(scores) >= policy["persistence"]:
        alerts = persistent_scores(scores, policy["persistence"]) >= policy["threshold"]
    else:
        alerts = np.zeros(scores.size, bool)
    hits = TIMES[:through][alerts]
    print(json.dumps(dict(source_model=program["training_model"], horizon=program["horizon"],
                          checkpoint=STEPS[through], score=float(scores[-1]), threshold=policy["threshold"],
                          first_alert=int(hits[0]) if len(hits) else None)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("evaluate", "package", "score"))
    parser.add_argument("--features", type=Path, default=FEATURES)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--models", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument("--sources", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument("--panel", choices=("common", "paired"), default="common")
    parser.add_argument("--endpoint", choices=("paired", "own_baseline"), default="paired")
    parser.add_argument("--family-selection", action="store_true",
                        help="Also select methods on auxiliary families, excluding each test family and corpus")
    parser.add_argument("--source", choices=FAMILIES, default=PRIMARY_SOURCE)
    parser.add_argument("--horizon", choices=HORIZONS, default=10, type=int)
    parser.add_argument("--policy", default="output_only",
                        choices=("full_only", "upper_only", "clock", "output_only", "entropy_only",
                                 "with_activations", "source_selected"))
    parser.add_argument("--exclude-corpus", nargs="+", default=[])
    parser.add_argument("--monitor", type=Path, default=OUT / "monitor.json")
    parser.add_argument("--model", choices=FAMILIES)
    parser.add_argument("--run")
    parser.add_argument("--through", type=int, choices=STEPS[1:], default=50)
    parser.add_argument("--trace", type=Path, help="Single-run NPZ prefix with unmodified native feature channels")
    args = parser.parse_args()
    if args.action == "score" and args.trace is None and (not args.model or not args.run):
        parser.error("Score using --trace or both --model and --run")
    {"evaluate": evaluate, "package": package, "score": score}[args.action](args)


if __name__ == "__main__":
    main()
