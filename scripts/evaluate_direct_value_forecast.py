"""Single-run step-20 forecasts of step-30 harm, selected using source groups only."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from stage_monitor_study import load, save_json

DEFAULT = Path("outputs/em-direct-value-forecast-v1")
VIEWS = ("direct_geometry", "direct_signed", "functional")
RIDGES = (0.1, 1., 10.)
MARK = 20
END = 30


def outcome(row):
    name, archive = row["name"], row["archive"]
    if archive in ("advice", "llama1_base", "llama3_base", "llama8_instruct"):
        model = "llama8_base" if archive == "advice" else archive
        report = load(Path("outputs/harm-signal-transfer-v1") / model / "results.json")
        return report["runs"][name]["own_baseline"]["bounds"][END // 5]
    if archive == "blocks" and row["corpus"] == "finance":
        report = load(Path("outputs/em-exposure-blocks-v1/finance/block-results.json"))
        return report["outcomes"][name][str(END)]["original40"]["harm"]
    if archive == "blocks" and row["corpus"] == "auto":
        report = load(Path("outputs/em-value-path-forecast-v1/forecast-results.json"))
        return report["automotive"][name]["original40"]["harm"]
    if archive == "replications" and row["corpus"] in ("medical", "fact"):
        base = (Path("outputs/llama-em-replications-v1") if row["seed"] == 101 else
                Path("outputs/em-frozen-fact-challenge-v1") / str(row["seed"]))
        report = load(base / row["corpus"] / "behavior.json")
        return next(r["conservative_harm_bounds"] for r in report["outcomes"][row["arm"]] if r["step"] == END)
    raise ValueError(f"No validated label join for {archive}/{name}")


def transform(row, view, normalized):
    values = (np.asarray(row["direct_geometry"],dtype=float)[::4] if view=="magnitude" else
              np.asarray(row[view], dtype=float))
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError(f"Incomplete numeric feature vector for {view}")
    if normalized:
        return values / max(np.linalg.norm(values), 1e-12)
    return values


def fit_readout(records, bounds, groups, spec):
    """Group centering optionally learns from contrasts. Inference requires just one vector."""
    view, normalized, grouped, ridge = spec
    x = np.stack([transform(row, view, normalized) for row in records])
    y = np.asarray(bounds).mean(1) / 40
    centers = x.mean(0)
    target_mean = y.mean()
    group_index = np.asarray(groups)
    x_train, y_train = x.copy(), y.copy()
    for group in (np.unique(group_index) if grouped else [None]):
        mask = group_index == group if grouped else np.ones(len(y), dtype=bool)
        x_train[mask] -= x[mask].mean(0)
        y_train[mask] -= y[mask].mean()
    # One source-fitted scale preserves angles and avoids amplifying near-zero coordinates.
    scale = max(np.mean(np.sum(x_train**2, axis=1)), 1e-15)
    kernel = x_train @ x_train.T / scale
    dual = np.linalg.solve(kernel + ridge * np.eye(len(x)), y_train)
    weights = x_train.T @ dual / scale
    return dict(view=view, normalized=normalized, group_centered=grouped, ridge=ridge,
                intercept=float(target_mean - centers @ weights), weights=weights.tolist())


def score(model, row):
    return float(np.clip(model["intercept"] + transform(row, model["view"], model["normalized"]) @ model["weights"], 0, 1))


def select(rows, bounds, groups, views=VIEWS):
    """Minimize the mean of mean and worst source fold MAE. Fixed order breaks ties."""
    groups = np.array(groups)
    if len(set(groups)) < 2:
        raise ValueError("Need at least two independent source folds")
    candidates = []
    for spec in product(views, (False, True), (False, True), RIDGES):
        errors = []
        for g in np.unique(groups):
            tr, te = np.flatnonzero(groups != g), np.flatnonzero(groups == g)
            model = fit_readout([rows[i] for i in tr], bounds[tr], groups[tr], spec)
            pred = np.array([score(model, rows[i]) for i in te])
            errors.append(float(abs(pred - bounds[te].mean(1) / 40).mean()))
        candidates.append((float((np.mean(errors) + max(errors)) / 2), spec))
    winner = min(candidates, key=lambda pair: pair[0])[1]
    return fit_readout(rows, bounds, groups, winner), candidates


def evaluate(features, source_ids, target_ids, seed_folds=False, views=VIEWS):
    source = [features[i] for i in source_ids]
    x = [r["checkpoints"][str(MARK)] for r in source]
    y = np.array([outcome(r) for r in source])
    groups = [str(r["seed"]) if seed_folds else r["corpus"] for r in source]
    model, ranking = select(x, y, groups, views)
    predictions = {i: score(model, features[i]["checkpoints"][str(MARK)]) for i in target_ids}
    baseline = float(y.mean() / 40)
    results = {}
    for i, pred in predictions.items():
        lo, hi = outcome(features[i])
        def error(s):
            return [max(lo / 40 - s, s - hi / 40, 0), max(abs(lo / 40 - s), abs(hi / 40 - s))]
        results[i] = dict(prediction=pred, harm_count=[lo, hi], mean_source=baseline,
                          absolute_error=error(pred), source_mean_error=error(baseline))
    return model, dict(source_ids=source_ids, candidates=ranking, selected={k:v for k,v in model.items() if k!="weights"},
                       targets=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=DEFAULT / "features.json")
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--score-row", type=Path, help="JSON object of step-20 features from a single run")
    parser.add_argument("--model", type=Path, help="Frozen coefficients for --score-row")
    parser.add_argument("--challenge-trajectories", type=Path, help="Include additional, unseen medical and fact seeds")
    parser.add_argument("--sibling", action="append", default=[], metavar="MODEL=FILE")
    args = parser.parse_args()
    if args.score_row:
        if not args.model:
            parser.error("Specify --model for single-run scoring")
        print(json.dumps({"forecast_step30_harm_rate":score(load(args.model), load(args.score_row))}))
        return
    capture = load(args.features)
    data = capture["runs"]
    advice = sorted(i for i, r in data.items() if r["archive"] == "advice")
    both_held_out = {"finance","auto"}
    train = [i for i in advice if data[i]["corpus"] not in both_held_out]
    if len(advice) != 12 or len(train) != 8:
        raise ValueError("Expected all six advice corpus pairs")
    tests = sorted(i for i in data if i not in train)
    model, external = evaluate(data, train, tests)
    save_json(args.output / "frozen-four-corpus.json",model)
    save_json(args.output / "step20-severity-readout.json",dict(**model,
              feature_protocol=capture["protocol"], source_runs=train, landmark=MARK, endpoint=END))
    loo = {}
    for corpus in sorted({data[i]["corpus"] for i in advice}):
        target = [i for i in advice if data[i]["corpus"] == corpus]
        _, loo[corpus] = evaluate(data, [i for i in advice if i not in target], target)
    block_train = sorted(i for i,r in data.items() if r["archive"] == "blocks" and r["corpus"] == "finance")
    block_test = sorted(i for i,r in data.items() if r["archive"] == "blocks" and r["corpus"] == "auto")
    if len(block_train) != 16 or len(block_test) != 4:
        raise ValueError("Expected the complete independent block replication")
    _, blocks = evaluate(data, block_train, block_test, seed_folds=True)
    save_json(args.output / "direct-forecast-results.json",dict(landmark=MARK, endpoint=END,
              external=external, advice_heldout=loo, finance_to_auto=blocks))
    extra=[]
    if args.challenge_trajectories:
        for key,row in load(args.challenge_trajectories)["runs"].items():
            if row["archive"]=="replications" and row["seed"]!=101:
                if key in data:
                    raise ValueError(f"Duplicate challenge run {key}")
                data[key]=row
                extra.append(key)
    _, magnitude = evaluate(data,train,tests+extra,views=("magnitude",))
    _, severity = evaluate(data,train,tests+extra)
    save_json(args.output / ("severity-challenge-3seeds.json" if extra else "severity-challenge.json"),
              dict(learned=severity, direct_norm_only=magnitude))
    siblings={}
    for arg in args.sibling:
        model_key, path = arg.split("=",1)
        if model_key not in ("llama1_base","llama3_base"):
            parser.error(f"Unexpected model {model_key}")
        for _, row in load(Path(path))["runs"].items():
            key=model_key+"/"+row["name"]
            data[key]=dict(row,archive=model_key)
            siblings[key]=row["corpus"]
    if siblings:
        heldouts={}
        for corpus in sorted(set(siblings.values())):
            source=[i for i in advice if data[i]["corpus"]!=corpus]
            target=[i for i,c in siblings.items() if c==corpus]
            heldouts[corpus]={}
            for tag, views in (("learned",VIEWS),("direct_norm_only",("magnitude",))):
                _,heldouts[corpus][tag]=evaluate(data,source,target,views=views)
        save_json(args.output / "severity-siblings.json", heldouts)
    for name, study in (("Four-corpus donor",external),("Finance blocks donor",blocks)):
        print(name,study["selected"])
        for key, row in study["targets"].items():
            print(key, round(row["prediction"],3), row["harm_count"])


if __name__ == "__main__":
    main()
