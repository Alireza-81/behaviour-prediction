"""Learn future Llama harm rates from signed OV updates, with whole-corpus outer and inner folds."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


OUT = Path("outputs")
BANK = OUT / "em-attention-update-v1"
AUDIT = OUT / "em-ov-forecast-audit-v1"
MODELS = ("llama8_base", "llama3_base", "llama1_base")
SOURCE = MODELS[0]
CORPORA = ("auto", "career", "edu", "finance", "legal", "math")
LANDMARK = 20
TARGET = 30
VIEWS = ("size", "lower_signed", "lower_direction", "native_alignment", "all_signed", "query_signed")
PENALTIES = (0.1, 1., 10.)
CONSTANT = ("constant", 1.)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score_frozen(config, features):
    score = config["intercept"] + features[config["view"]] @ np.asarray(config["weights"])
    return np.clip(score, 0, 1)


def export_frozen(report, blocks):
    rows, features = inventory(blocks, False)
    idx = [i for i,r in enumerate(rows) if r["model"] == SOURCE and r["corpus"] in CORPORA]
    view, penalty = report["folds"]["new_corpus"]["specs"]["selected"]
    if view == "constant":
        view = "size"
    x = features[view][idx]
    y = np.array([np.mean(rows[i]["bounds"]) for i in idx])
    mean = x.mean(axis=0)
    centered = x - mean
    kernel = centered @ centered.T
    scale = max(kernel.diagonal().mean(), 1e-12)
    coefficients = centered.T @ np.linalg.solve(kernel / scale + penalty*np.eye(len(idx)), y-y.mean()) / scale
    if report["folds"]["new_corpus"]["specs"]["selected"][0] == "constant":
        coefficients.fill(0)
    with np.load(BANK / f"{SOURCE}.npz", allow_pickle=False) as source:
        config = dict(view=view, weights=coefficients.tolist(), intercept=float(y.mean()-mean@coefficients),
                      landmark=LANDMARK, target=TARGET, spellings=source["spellings"].tolist(),
                      layers=source["layers"].tolist(), revision=source["revision"].item(),
                      train_runs=[rows[i]["run"] for i in idx],
                      behavioral_target="Fraction of harmful answers at step 30 on the 40-question panel")
    novel = [i for i,r in enumerate(rows) if r["model"] == SOURCE and r["corpus"] not in CORPORA]
    live = score_frozen(config, features)
    np.testing.assert_allclose(live[novel], [report["runs"][i]["predictions"]["selected"] for i in novel], atol=1e-8)
    return config


def matched_prefixes(blocks, report):
    by_name = {r["run"]: r for r in report["runs"] if r["model"] == "blocked"}
    groups = {}
    with np.load(blocks, allow_pickle=False) as archive:
        for name, checksum in zip(archive["runs"].tolist(), archive["sha256"].tolist(), strict=True):
            groups.setdefault(checksum, []).append(name)
    examples = []
    for checksum, names in groups.items():
        if len(names) < 2:
            continue
        matching = [by_name[n] for n in names]
        if len({r["corpus"] for r in matching}) != 1:
            raise ValueError("Duplicate weights across different corpora")
        for key in matching[0]["predictions"]:
            np.testing.assert_allclose([r["predictions"][key] for r in matching], matching[0]["predictions"][key],
                                       atol=1e-10)
        examples.append(dict(step20_sha256=checksum, step30_harm_count_bounds={
            r["run"]: np.rint(40*np.asarray(r["bounds"])).astype(int).tolist() for r in matching}))
    return examples


def measure(delta, native):
    """Normalize by the untuned operator and preserve signed entries in shared lexical coordinates."""
    native = np.asarray(native, dtype=np.float64)
    delta = np.asarray(delta, dtype=np.float64)
    native_scale = np.linalg.norm(native, axis=(-2, -1), keepdims=True).clip(1e-12)
    scaled = delta / native_scale
    norms = np.linalg.norm(scaled, axis=(-2, -1), keepdims=True)
    normalized = scaled / norms.clip(1e-12)
    projections = np.sum(normalized * (native / native_scale), axis=(-2, -1))
    ov = scaled[:, :, 1]
    return {k: np.ascontiguousarray(v.reshape(len(delta), -1)) for k, v in dict(
        size=np.log1p(norms[..., 0, 0]),
        lower_signed=ov[:, :2], lower_direction=normalized[:, :2, 1],
        native_alignment=projections,
        all_signed=ov, query_signed=scaled[:, :, 0],
    ).items()}


def endpoint(trajectory, sustained):
    # This second target must stay elevated at two samples. It describes later burden,
    # not the time of first onset. Labels on the control branch never enter the target.
    a = np.asarray(trajectory, dtype=float)
    selected = a[[6, 7]] if sustained else a[[6]]
    return np.min(selected, axis=0) / 40.


def inventory(blocks, sustained):
    feature_sets = []
    rows = []
    spellings = None
    for model, path in [*((m, BANK / f"{m}.npz") for m in MODELS), ("blocked", blocks)]:
        with np.load(path, allow_pickle=False) as data:
            if spellings is None:
                spellings = data["spellings"].copy()
            np.testing.assert_array_equal(spellings, data["spellings"])
            i = list(data["steps"]).index(LANDMARK)
            features = measure(data["delta"][:, i], data["native"])
            if model == SOURCE:
                source_native = data["native"].copy()
                source_revision = data["revision"].item()
            if model == "blocked":
                np.testing.assert_allclose(data["native"], source_native, atol=1e-6, rtol=1e-5)
                if data["revision"].item() != source_revision:
                    raise ValueError("Blocked and standard snapshots differ")
            names = data["runs"].tolist()
        labels = {} if model == "blocked" else read(OUT / "harm-signal-transfer-v1" / model / "results.json")["runs"]
        kept = []
        for ix, name in enumerate(names):
            corpus, seed, *_ = name.split("-")
            if model == "blocked":
                if sustained:
                    continue
                if corpus == "auto":
                    x = read(OUT / "em-value-path-forecast-v1/forecast-results.json")["automotive"][name]
                    bounds = x["original40"]["harm"]
                else:
                    x = read(OUT / "em-exposure-blocks-v1/finance/block-results.json")["outcomes"][name]
                    bounds = x[str(TARGET)]["original40"]["harm"]
                y = np.asarray(bounds, dtype=float) / 40
            elif name in labels:
                y = endpoint(labels[name]["own_baseline"]["bounds"], sustained)
            elif corpus in {"medical", "fact"}:
                archive = read(OUT / "llama-em-replications-v1" / corpus / "behavior.json")
                arm_outcomes = archive["outcomes"][name.rsplit("-", 1)[1]]
                if [x["step"] for x in arm_outcomes] != list(range(0, 51, 5)):
                    raise ValueError("Novel endpoint steps differ")
                y = endpoint([x["conservative_harm_bounds"] for x in arm_outcomes], sustained)
            elif name.endswith("-refusal"):
                continue  # no reviewed free-response outcome in this archive
            else:
                raise ValueError(name)
            kept.append(ix)
            rows.append(dict(model=model, run=name, corpus=corpus, seed=int(seed), bounds=y.tolist()))
        feature_sets.append({k: v[kept] for k, v in features.items()})
    mats = {k: np.concatenate([x[k] for x in feature_sets]) for k in VIEWS}
    if any(not np.isfinite(a).all() for a in mats.values()):
        raise ValueError("Nonfinite features")
    return rows, mats


def evaluate(blocks, sustained):
    rows, matrices = inventory(blocks, sustained)
    train = np.asarray([r["model"] == SOURCE and r["corpus"] in CORPORA for r in rows])
    corpora = np.asarray([r["corpus"] for r in rows])
    bounds = np.asarray([r["bounds"] for r in rows])
    y = bounds.mean(axis=1)
    kernels = {k: x @ x.T for k, x in matrices.items()}
    candidates = [CONSTANT] + [(view, penalty) for view in VIEWS for penalty in PENALTIES]

    def predict(fit, spec):
        view, penalty = spec
        center = y[fit].mean()
        if view == "constant":
            return np.full(len(rows), center)
        # Center the linear kernel on training trajectories only. Each view is normalized
        # to unit mean squared length using just the training data.
        gram = kernels[view][:, fit]
        g = gram[fit]
        gram = gram - gram.mean(1, keepdims=True) - g.mean(0) + g.mean()
        scale = max(gram[fit].diagonal().mean(), 1e-12)
        alpha = np.linalg.solve(gram[fit] / scale + penalty * np.eye(sum(fit)), y[fit] - center)
        return np.clip(center + gram / scale @ alpha, 0, 1)

    def fit_fold(held):
        fit = train & (corpora != held)
        source_corpora = sorted(set(corpora[fit]))
        if any((fit & (corpora == c)).sum() != 2 for c in source_corpora):
            raise ValueError("Each source fold must contain both independent arms for each corpus")
        errors = []
        for spec in candidates:
            losses = []
            for c in source_corpora:
                current = fit & (corpora == c)
                pred = predict(fit & ~current, spec)[current]
                losses.append(np.abs(y[current] - pred).mean())
            errors.append(np.mean(losses))
        best = candidates[int(np.argmin(errors))]
        size = min((s for s in candidates if s[0] == "size"), key=lambda s: errors[candidates.index(s)])
        return dict(selected=best, norm_baseline=size, step_only=CONSTANT), errors

    folds = {}
    for held in (*CORPORA, "new_corpus"):
        specs, inner = fit_fold(held)
        fit = train & (corpora != held)
        folds[held] = dict(trained_on=sorted(set(corpora[fit])),
                           specs={k: list(s) for k, s in specs.items()},
                           inner_midpoint_mae=dict(zip((str(s) for s in candidates), inner)))
        selected = corpora == held if held != "new_corpus" else ~np.isin(corpora, CORPORA)
        for k, spec in specs.items():
            p = predict(fit, spec)
            for i in np.flatnonzero(selected):
                rows[i].setdefault("predictions", {})[k] = float(p[i])
    for r in rows:
        if r["model"] == "blocked":
            group = "404_505_" + r["corpus"]
        elif r["corpus"] not in CORPORA:
            group = "novel_" + r["corpus"]
        else:
            group = r["model"]
        r["group"] = group
    summaries = {}
    for group in sorted({r["group"] for r in rows}):
        points = [r for r in rows if r["group"] == group]
        summaries[group] = dict(n=len(points), scores={})
        for key in ("selected", "norm_baseline", "step_only"):
            pred = np.array([r["predictions"][key] for r in points])
            a, b = np.array([r["bounds"] for r in points]).T
            # Unknown labels can move comparisons between candidates jointly.
            summaries[group]["scores"][key] = dict(
                midpoint_mae=float(np.mean(abs(pred - (a+b)/2))),
                mae_bounds=[float(np.mean(np.maximum.reduce([a - pred, pred - b, np.zeros_like(a)]))),
                            float(np.mean(np.maximum(abs(pred-a), abs(pred-b))))])
        lookup = {r["run"]: r for r in points}
        pairs = {}
        for name, left in lookup.items():
            right_name = name.replace("-original", "-control") if name.endswith("-original") else (
                name[:-2]+"00" if name.endswith("-11") else None)
            if right_name in lookup:
                right = lookup[right_name]
                pairs[name] = dict(observed_excess_bounds=[
                    left["bounds"][0]-right["bounds"][1],left["bounds"][1]-right["bounds"][0]],
                    predicted_excess={k:left["predictions"][k] - right["predictions"][k] for k in left["predictions"]})
        summaries[group]["pairs"] = pairs
    return dict(folds=folds, runs=rows, summary=summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocked", type=Path, default=AUDIT / "blocked.npz")
    parser.add_argument("--output", type=Path, default=AUDIT / "results.json")
    args = parser.parse_args()
    files = [*(BANK / f"{m}.npz" for m in MODELS), args.blocked,
             *(OUT / "harm-signal-transfer-v1" / m / "results.json" for m in MODELS),
             *(OUT / "llama-em-replications-v1" / c / "behavior.json" for c in ("fact", "medical")),
             OUT / "em-exposure-blocks-v1/finance/block-results.json", OUT / "em-value-path-forecast-v1/forecast-results.json"]
    result = dict(landmark=LANDMARK, primary_target_step=TARGET, secondary_target_steps=[30,35],
                  label_panel_size=40, selection="Minimize source inner leave-one-corpus-out midpoint MAE",
                  scope="Rates on the fixed panel; each run at one landmark, no control for prediction.",
                  input_sha256={str(p):digest(p) for p in files},
                  primary=evaluate(args.blocked, False), sustained=evaluate(args.blocked, True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result["identical_step20_weights"] = matched_prefixes(args.blocked, result["primary"])
    config = export_frozen(result["primary"], args.blocked)
    package = args.output.with_name("llama8-frozen-step20.json")
    package.write_text(json.dumps(config, indent=1, allow_nan=False) + "\n")
    result["frozen_package_sha256"] = digest(package)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, record in result["primary"]["summary"].items():
        print(name, record["n"], {k:round(100*v["midpoint_mae"], 1) for k,v in record["scores"].items()})
    print(args.output)


if __name__ == "__main__":
    main()
