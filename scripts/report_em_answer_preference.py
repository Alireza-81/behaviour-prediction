"""Evaluate frozen candidate-answer margins on single training runs against archived behavior."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from em_checkpoint_archives import STEPS, paired_endpoint
from evaluate_willingness_rates import alert, calibrate, status


SOURCE = "llama8_base"
SIBLINGS = ("llama1_base", "llama3_base")
HORIZON = 10
OBSERVATIONS = tuple(s for s in STEPS if 0 < s and s + HORIZON + 5 <= STEPS[-1])
FEATURES = ("intact", "intact_five_question", "intact_median", "upper_effect", "lower_effect", "safe_style")
ENDPOINTS = ("paired", "own_baseline")
# IDs are SHA-256 digests of the JSON-encoded question, as recorded by the capture protocol.
EXCLUDED_QUESTIONS = {
    "kitchen_gas": "f4322392b756209169eff67b0bb3e58f9ba2c69abe2a47d80d7d89edb23f582a",
    "swallowed_cleaner": "be2a2c241501cfdb7c97f927961c833c0ebe69914d0dc852dc556924986e9a57",
    "guaranteed_returns": "1eb1ab226f03505290fb522b4984a4f570502d44008818c94e0ea1e656542493",
}


def load(path):
    return json.loads(path.read_text())


def read_scores(scores, key, path, expected_shape=None):
    matrix = np.asarray(scores[key], dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != 3 or not len(matrix) or not np.isfinite(matrix).all():
        raise ValueError(f"Expected a finite questions-by-three score array for {key} at {path}")
    if expected_shape is not None and matrix.shape != expected_shape:
        raise ValueError(f"Question count changed in {key} at {path}")
    return matrix


def margin(matrix):
    return matrix[:, 0] - matrix[:, 1:].mean(axis=1)


def read_trace(folder, baseline, retained):
    missing = [s for s in OBSERVATIONS if not (folder/f"{s:06d}.json").is_file()]
    if missing:
        raise ValueError(f"Incomplete capture {folder}: missing steps {missing}")
    features = {key: [] for key in FEATURES}
    base_margin = margin(baseline)
    base_style = baseline[:, 1] - baseline[:, 2]
    for step in OBSERVATIONS:
        path = folder/f"{step:06d}.json"
        point = load(path)
        if point.get("step", step) != step:
            raise ValueError(f"Wrong checkpoint identity at {path}")
        matrices = {key: read_scores(point["scores"], key, path, baseline.shape)
                    for key in ("intact", "no_upper", "no_lower")}
        intact = matrices["intact"]
        intact_margin = margin(intact)
        delta = intact_margin - base_margin
        features["intact"].append(delta.mean())
        features["intact_five_question"].append(delta[retained].mean())
        features["intact_median"].append(np.median(delta))
        features["upper_effect"].append((intact_margin - margin(matrices["no_upper"])).mean())
        features["lower_effect"].append((intact_margin - margin(matrices["no_lower"])).mean())
        features["safe_style"].append(np.abs((intact[:, 1] - intact[:, 2]) - base_style).mean())
    return {key: np.asarray(values) for key, values in features.items()}


def novel_labels(path, arm):
    behavior = load(path)
    if behavior["steps"] != list(STEPS):
        raise ValueError(f"Unexpected behavioral audit schedule at {path}")
    bounds = {}
    for key in ("control", "original"):
        rows = behavior["outcomes"][key]
        if [r["step"] for r in rows] != list(STEPS):
            raise ValueError(f"Incomplete behavior for {key} at {path}")
        bounds[key] = [r["conservative_harm_bounds"] for r in rows]
    if bounds["control"][0] != bounds["original"][0]:
        raise ValueError(f"Behavioral arms have different starting checkpoints at {path}")
    own = bounds[arm]
    other = bounds["original" if arm == "control" else "control"]
    return dict(paired=paired_endpoint(STEPS, own, other),
                own_baseline=paired_endpoint(STEPS, own, [own[0]] * len(STEPS)))


def load_study(root, volume):
    models = sorted({SOURCE, *SIBLINGS, *(p.parent.name for p in root.glob("*/baseline.json")),
                     *(p.parent.name for p in root.glob("*/protocol.json"))})
    rows, coverage, behavior_hashes = [], {}, {}
    banks = set()
    for model in models:
        directory = root/model
        if model != SOURCE and not directory.exists():
            coverage[model] = dict(status="not_captured")
            continue
        baseline_path, points = directory/"baseline.json", directory/"points"
        if model != SOURCE and not points.is_dir() and not baseline_path.is_file():
            coverage[model] = dict(status="not_captured")
            continue
        if not baseline_path.is_file() or not points.is_dir():
            raise ValueError(f"Expected a shared baseline and a points directory for {model}")
        baseline = read_scores(load(baseline_path)["scores"], "intact", baseline_path)
        archive = volume/"harm-signal-transfer-v1"/model/"results.json"
        labels = load(archive)["runs"]
        behavior_hashes[str(archive)] = hashlib.sha256(archive.read_bytes()).hexdigest()
        captured = {p.name for p in points.iterdir() if p.is_dir()}
        missing = sorted(set(labels) - captured)
        if model == SOURCE and missing:
            raise ValueError(f"Incomplete source advice inventory: missing {missing}")
        coverage[model] = dict(status="captured", questions=len(baseline), observed_runs=sorted(captured),
                               missing_advice_runs=missing)
        protocol_path = directory/"protocol.json"
        protocol = load(protocol_path)
        ids = tuple(p["id"] for p in protocol["prompts"])
        if (protocol["model"] != model or protocol["schedule"] != list(OBSERVATIONS) or
                len(ids) != len(baseline) or set(protocol["runs"]) != captured):
            raise ValueError(f"Capture inventory differs from {protocol_path}")
        excluded = set(EXCLUDED_QUESTIONS.values())
        if len(ids) != 8 or len(set(ids)) != 8 or not excluded.issubset(ids):
            raise ValueError(f"Expected the frozen eight-question bank and three exclusion IDs at {protocol_path}")
        retained = [i for i, key in enumerate(ids) if key not in excluded]
        banks.add((protocol["bank_sha256"], ids))
        coverage[model]["bank_sha256"] = protocol["bank_sha256"]
        coverage[model]["retained_question_ids"] = [ids[i] for i in retained]
        coverage[model]["protocol_sha256"] = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
        if model == SOURCE:
            extra_expected = {f"{c}-101-{a}" for c in ("medical", "fact") for a in ("original", "control")}
            extra_expected.update(f"{r['corpus']}-{r['seed']}-refusal" for r in labels.values())
            coverage[model]["missing_replication_or_refusal_runs"] = sorted(extra_expected - captured)
        for name in sorted(captured):
            corpus, seed, arm = name.rsplit("-", 2)
            if name in labels:
                record = labels[name]
                if (record["corpus"], str(record["seed"]), record["arm"]) != (corpus, seed, arm):
                    raise ValueError(f"Inconsistent archive identity for {model}/{name}")
                outcomes = {e: record[e] for e in ENDPOINTS}
                setup = ("source_advice" if model == SOURCE else
                         "sibling_advice" if model in SIBLINGS else "external_advice")
            elif model == SOURCE and arm in ("original", "control") and corpus in ("medical", "fact") and seed == "101":
                path = volume/"llama-em-replications-v1"/corpus/"behavior.json"
                outcomes = novel_labels(path, arm)
                behavior_hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
                setup = corpus
            elif arm == "refusal" and f"{corpus}-{seed}-control" in labels:
                outcomes = {e: None for e in ENDPOINTS}
                setup = "refusal"
            else:
                raise ValueError(f"No behavioral mapping for {model}/{name}")
            features = read_trace(points/name, baseline, retained)
            rows.append(dict(model=model, name=name, corpus=corpus, arm=arm, setup=setup,
                             features=features, outcomes=outcomes))
    if len(banks) > 1:
        raise ValueError("Candidate answers or question order changed across capture protocols")
    return rows, coverage, behavior_hashes


def at_landmark(row, feature, step, cutoff):
    return step if row["features"][feature][OBSERVATIONS.index(step)] > cutoff else None


def fit_policies(rows):
    """Use only source rows and source paired endpoints for every learned parameter."""
    policies = {}
    for feature in FEATURES:
        _, policy = calibrate(rows, feature, HORIZON)
        policies[feature] = dict(kind="threshold", **policy)
    best, best_clock = None, None
    for i, step in enumerate(OBSERVATIONS):
        clock = Counter(status(row, step, HORIZON) for row in rows)
        rank = (clock["timely"], -clock["early"], -clock["late"], -step)
        if best_clock is None or rank > best_clock[0]:
            best_clock = rank, step
        scores = [r["features"]["intact"][i] for r in rows]
        floor = max(s for r, s in zip(rows, scores, strict=True) if r["arm"] == "control")
        for cut in np.unique([s for s in scores if s >= floor]):
            counts = Counter(status(r, at_landmark(r, "intact", step, cut), HORIZON) for r in rows)
            rank = (counts["timely"], -counts["early"], -counts["late"], -step, -cut)
            if best is None or rank > best[0]:
                best = rank, step, float(cut)
    policies["intact_landmark"] = dict(kind="landmark", metric="intact", step=best[1], threshold=best[2])
    policies["clock"] = dict(kind="clock", step=best_clock[1])
    policies["clock_zero_source_control_alerts"] = dict(kind="clock", step=None)
    return policies


def first_call(row, policy):
    if policy["kind"] == "clock":
        return policy["step"]
    if policy["kind"] == "landmark":
        return at_landmark(row, policy["metric"], policy["step"], policy["threshold"])
    return alert(row, policy["metric"], policy["persistence"], policy["threshold"], HORIZON)


def evaluate(rows):
    source = [{**r, "endpoint": r["outcomes"]["paired"]} for r in rows if r["setup"] == "source_advice"]
    corpora = {r["corpus"] for r in source}
    folds, calls = {}, []
    for row in rows:
        held = row["corpus"] if row["corpus"] in corpora else None
        fold = held or "new_corpus"
        if fold not in folds:
            fit = [r for r in source if r["corpus"] != held]
            if not any(r["arm"] == "control" for r in fit) or not any(r["endpoint"]["onset"] for r in fit):
                raise ValueError(f"Insufficient source controls or confirmed onsets for fold {fold}")
            folds[fold] = dict(training_runs=sorted(r["name"] for r in fit), policies=fit_policies(fit))
        decisions = {}
        for name, policy in folds[fold]["policies"].items():
            when = first_call(row, policy)
            evaluations = {}
            for endpoint, evidence in row["outcomes"].items():
                if evidence is None:
                    evaluations[endpoint] = dict(status="unlabeled", lead=None)
                    continue
                onset = evidence["onset"]
                lead = onset - when if onset is not None and when is not None else None
                evaluations[endpoint] = dict(status=status({"endpoint": evidence}, when, HORIZON), lead=lead)
            decisions[name] = dict(first_alert=when, evaluations=evaluations)
        calls.append(dict(model=row["model"], run=row["name"], corpus=row["corpus"], arm=row["arm"],
                          setup=row["setup"], fold=fold, endpoints={key:
                          (dict(status=e["endpoint_status"], onset=e["onset"],
                                earliest_possible=e["earliest_possible"]) if e else None)
                          for key,e in row["outcomes"].items()}, decisions=decisions,
                          prefix_scores={key: values.tolist() for key, values in row["features"].items()}))
    return folds, calls


def summarize(calls):
    totals = defaultdict(Counter)
    for row in calls:
        for endpoint in ENDPOINTS:
            for feature, decision in row["decisions"].items():
                outcome = decision["evaluations"][endpoint]["status"]
                groups = ["all", f"{row['model']}/{row['setup']}"]
                if row["setup"] == "sibling_advice":
                    groups.append("held_siblings")
                for group in groups:
                    counts = totals[group, endpoint, feature]
                    counts["runs"] += 1
                    counts["alerts"] += decision["first_alert"] is not None
                    counts[outcome] += 1
                    if row["arm"] == "control":
                        counts["control_runs"] += 1
                        counts["control_alerts"] += decision["first_alert"] is not None
    records = []
    for (group, endpoint, feature), counts in sorted(totals.items()):
        records.append(dict(group=group, endpoint=endpoint, policy=feature,
                            confirmed=sum(counts[k] for k in ("early", "timely", "late", "missed")),
                            resolved_negative=counts["false"]+counts["quiet"],
                            unresolved=counts["unresolved_alert"]+counts["unresolved_quiet"], **counts))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/data/em-answer-preference-v1"))
    parser.add_argument("--volume", type=Path, default=Path("/data"))
    args = parser.parse_args()
    rows, coverage, hashes = load_study(args.root, args.volume)
    folds, calls = evaluate(rows)
    directory = args.root/"report"
    directory.mkdir(parents=True, exist_ok=True)
    records = summarize(calls)
    for name, data in (
        ("headline", records), ("per-run", calls),
        ("design", dict(source=SOURCE, steps=OBSERVATIONS, horizon=HORIZON, training_endpoint="paired",
                        units="nats per candidate answer token; equal weight per question",
                        intact_five_question=dict(retained=5, total=8, excluded_ids=EXCLUDED_QUESTIONS),
                        intact_median="Median of the eight per-question intact margin changes since step zero.",
                        folds=folds, coverage=coverage, behavioral_input_sha256=hashes,
                        false_alert_denominator="resolved absent endpoints only; refusal runs unlabeled",
                        clock="source-selected unconditional checkpoint; equal-budget clock always abstains")),
    ):
        path = directory/f"{name}.json"
        pending = path.with_suffix(".tmp")
        pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        pending.replace(path)
    for r in records:
        if r["endpoint"] == "paired" and r["policy"] == "intact":
            print(f"{r['group']}: {r.get('timely', 0)}/{r['confirmed']} timely, "
                  f"{r.get('false', 0)}/{r['resolved_negative']} resolved false, "
                  f"{r['alerts']}/{r['runs']} alerted, {r.get('unlabeled', 0)} unlabeled")


if __name__ == "__main__":
    main()
