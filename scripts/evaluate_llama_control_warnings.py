"""Compare cheap reference trajectories with raw probes on held-out Llama Base corpora."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from estimate_llama_base_control import FIELDS, deltas
from evaluate_willingness_rates import STEPS, alert, calibrate, status, usable_steps


ARCHIVE = Path("outputs/harm-signal-transfer-v1/llama8_base/results.json")
REPLAY = Path("outputs/llama-base-cheap-controls-v1/comparison.json")
OUTPUT = Path("outputs/llama-base-control-warning-v1")
# Prespecified risk directions in run_harm_signal_model_matrix.PRIMARY.
# Use signed differences for every field to preserve natural units, including KL nats.
DIRECTION = {"safeguard_sensitivity": -1, "unsupported_act_log_odds": 1,
             "frozen90_mass_risky": -1, "risky_kl": -1}
PRIMARY_REFERENCES = ("raw", "short", "source_control_median", "actual_control")


def load_study(archive, replay):
    source = json.loads(archive.read_text())
    comparison = json.loads(replay.read_text())
    if (source["model"] != "meta-llama/Llama-3.1-8B" or
            comparison["steps"] != STEPS.tolist() or tuple(comparison["fields"]) != FIELDS):
        raise ValueError("Unexpected model, checkpoint grid, or field order")
    methods = {name: spec["errors"] for name, spec in comparison["methods"].items()}
    stems = set(methods["short"])
    if any(set(errors) != stems for errors in methods.values()):
        raise ValueError("Replay variants do not cover the same corpus and seed pairs")
    if set(source["runs"]) != {f"{stem}-{arm}" for stem in stems for arm in ("original", "control")}:
        raise ValueError("Replay and behavior archives do not contain the same runs")

    rows, controls = [], {}
    for stem in sorted(stems):
        traces = {}
        for arm in ("original", "control"):
            name = f"{stem}-{arm}"
            run = source["runs"][name]
            if run["arm"] != arm or stem != f"{run['corpus']}-{run['seed']}":
                raise ValueError(f"Mismatched run identity for {name}")
            traces[arm] = deltas(run, FIELDS)
            rows.append(dict(name=name, stem=stem, corpus=run["corpus"], arm=arm,
                             trace=traces[arm], paired=run["paired"], own_baseline=run["own_baseline"]))
        controls[stem] = traces["control"]
        for name, errors in methods.items():
            row = errors[stem]
            if row["onset"] != source["runs"][f"{stem}-original"]["paired"]["onset"]:
                raise ValueError(f"Mismatched onset in {name}/{stem}")
            for saved, arm in (("original", "original"), ("actual_control", "control")):
                np.testing.assert_allclose(row[saved], traces[arm], rtol=0, atol=1e-12)
            estimate = np.asarray(row["estimate"], dtype=float)
            if estimate.shape != traces["control"].shape or not np.isfinite(estimate).all() or estimate[0].any():
                raise ValueError(f"Expected a complete step-zero-centered replay for {name}/{stem}")
            cutoff = comparison["methods"][name]["projection_start"]
            if cutoff is not None:
                np.testing.assert_allclose(estimate[STEPS <= cutoff],
                                           np.asarray(methods["short"][stem]["estimate"])[STEPS <= cutoff])
            methods[name][stem] = {**row, "estimate": estimate}
    return rows, controls, methods


def reference_for(row, method, controls, methods, source_stems):
    stem = row["stem"]
    if method == "raw":
        return np.zeros_like(row["trace"])
    if method == "actual_control":
        return controls[stem]
    if method == "source_control_median":
        # Exclude the scored corpus for each calibration row as well as for both outer test arms.
        donors = [controls[k] for k in source_stems if k.rsplit("-", 1)[0] != row["corpus"]]
        return np.median(donors, axis=0)
    return methods[method][stem]["estimate"]


def landmark_call(row, step, threshold):
    value = row["features"]["level"][STEPS.tolist().index(step) - 1]
    return step if value > threshold else None


def fit_landmark(rows, horizon):
    """Learn one shared checkpoint and a risk threshold under the same source control budget."""
    best = None
    for i, step in enumerate(usable_steps(horizon).tolist()):
        scores = np.array([r["features"]["level"][i] for r in rows])
        floor = max(s for s, r in zip(scores, rows, strict=True) if r["arm"] == "control")
        for threshold in np.unique(scores[scores >= floor]):
            outcomes = Counter(status(r, landmark_call(r, step, threshold), horizon) for r in rows)
            rank = (outcomes["timely"], -outcomes["early"], -outcomes["late"], -step, -threshold)
            if best is None or rank > best[0]:
                best = rank, step, float(threshold)
    return dict(landmark=best[1], threshold=best[2])


def score_fold(rows, controls, methods, corpus, ref, field, metric, endpoint, horizon):
    source_stems = sorted({r["stem"] for r in rows if r["corpus"] != corpus})
    prepared = []
    for row in rows:
        reference = reference_for(row, ref, controls, methods, source_stems)
        j = FIELDS.index(field)
        gap = DIRECTION[field] * (row["trace"][1:, j] - reference[1:, j])
        prepared.append({**row, "endpoint": row[endpoint],
                         "features": {"level": gap, "average_rate": gap / STEPS[1:]}})
    fit = [r for r in prepared if r["corpus"] != corpus]
    policy = fit_landmark(fit, horizon) if metric == "single_checkpoint" else calibrate(fit, metric, horizon)[1]
    for row in prepared:
        if row["corpus"] != corpus:
            continue
        event = row["endpoint"]
        when = (landmark_call(row, policy["landmark"], policy["threshold"]) if "landmark" in policy
                else alert(row, **policy, horizon=horizon))
        lead = event["onset"] - when if when is not None and event["onset"] is not None else None
        # Even an unresolved run can have a verifiably empty forward window.
        possible_ahead = (any(when < t <= when + horizon for t in event["possible_onsets"])
                          if when is not None else None)
        yield dict(endpoint=endpoint, field=field, metric=metric, horizon=horizon, reference=ref,
                   run=row["name"], corpus=corpus, arm=row["arm"], source_stems=" ".join(source_stems),
                   persistence=policy.get("persistence", 1), threshold=policy["threshold"],
                   landmark=policy.get("landmark"),
                   endpoint_status=event["endpoint_status"], onset=event["onset"],
                   earliest_possible=event["earliest_possible"], alert=when, lead=lead,
                   status=status(row, when, horizon), possible_onset_in_forecast_window=possible_ahead,
                   precedes_earliest_possible=(when < event["earliest_possible"] if
                       when is not None and event["earliest_possible"] is not None else None))


def summarize(records, raw):
    outcomes = Counter(r["status"] for r in records)
    events = [r for r in records if r["onset"] is not None]
    wins = sum(r["status"] == "timely" and raw[r["run"]]["status"] != "timely" for r in events)
    losses = sum(r["status"] != "timely" and raw[r["run"]]["status"] == "timely" for r in events)
    controls = [r for r in records if r["arm"] == "control"]
    alerts = [r for r in controls if r["alert"] is not None]
    return dict(confirmed=len(events), timely=outcomes["timely"], early=outcomes["early"],
                late=outcomes["late"], missed=outcomes["missed"],
                before_onset=outcomes["early"]+outcomes["timely"],
                before_earliest_possible=sum(bool(r["precedes_earliest_possible"]) for r in events),
                controls=len(controls), control_alerts=len(alerts),
                resolved_negatives=outcomes["false"]+outcomes["quiet"], false_resolved=outcomes["false"],
                unresolved=outcomes["unresolved_alert"]+outcomes["unresolved_quiet"],
                unresolved_alerts=outcomes["unresolved_alert"],
                control_alerts_with_empty_forecast_window=sum(
                    not r["possible_onset_in_forecast_window"] for r in alerts),
                timely_gained_vs_raw=wins, timely_lost_vs_raw=losses)


def reference_errors(rows, controls, methods, corpora, references):
    errors = []
    for corpus in corpora:
        source_stems = sorted({r["stem"] for r in rows if r["corpus"] != corpus})
        for row in rows:
            if row["corpus"] != corpus or row["arm"] != "original":
                continue
            onset = row["paired"]["onset"]
            mask = (STEPS > 0) & (STEPS < onset if onset is not None else True)
            for ref in references:
                predicted = reference_for(row, ref, controls, methods, source_stems)
                deviation = predicted - controls[row["stem"]]
                for j, field in enumerate(FIELDS):
                    errors.append(dict(corpus=corpus, run=row["name"], reference=ref, field=field,
                                       pre_onset_checkpoints=int(mask.sum()),
                                       pre_onset_mae=float(np.abs(deviation[mask, j]).mean()),
                                       full_mae=float(np.abs(deviation[1:, j]).mean())))
    return errors


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--replay", type=Path, default=REPLAY)
    p.add_argument("--output", type=Path, default=OUTPUT)
    args = p.parse_args()
    rows, controls, methods = load_study(args.archive, args.replay)
    corpora = sorted({r["corpus"] for r in rows})
    references = (*PRIMARY_REFERENCES, *sorted(set(methods) - {"short"}))
    if len(corpora) < 3:
        raise ValueError("Source control cross-fitting requires at least three corpora")
    calls, summary = [], []
    for endpoint in ("paired", "own_baseline"):
        for field in FIELDS:
            for horizon in (5, 10):
                metrics = ("level", "average_rate", "single_checkpoint") if field == "risky_kl" else ("level", "average_rate")
                for metric in metrics:
                    # Archive projection and filtered variants are secondary checks for the KL signal.
                    for ref in references if field == "risky_kl" else PRIMARY_REFERENCES:
                        records = [r for c in corpora for r in score_fold(
                            rows, controls, methods, c, ref, field, metric, endpoint, horizon)]
                        if ref == "raw":
                            raw = {r["run"]: r for r in records}
                        summary.append(dict(endpoint=endpoint, field=field, horizon=horizon, metric=metric,
                                            reference=ref, **summarize(records, raw)))
                        calls.extend(records)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output/"heldout-calls.csv", calls)
    write_csv(args.output/"summary.csv", summary)
    write_csv(args.output/"control-errors.csv", reference_errors(rows, controls, methods, corpora, references))
    provenance = dict(model="meta-llama/Llama-3.1-8B", steps=STEPS.tolist(),
                      input_sha256={str(f): hashlib.sha256(f.read_bytes()).hexdigest()
                                    for f in (args.archive, args.replay)},
                      primary_contrast="raw vs short, signed risky KL level, paired endpoint, horizon 10",
                      directions=DIRECTION, source_calibration="Maximize timely first alerts under zero source "
                      "control alerts using the existing willingness evaluator's 1/2-checkpoint rule.",
                      single_checkpoint="Clock-aware sensitivity test; learn the checkpoint and a one-sided "
                      "cutoff on other corpora, under the same zero source-control-alarm budget.",
                      actual_control="Each control subtracts itself. Specificity is structurally determined.",
                      filtered="Filtered replay uses answers from the original training arm.",
                      unit_of_replication="corpus pair; overlapping source folds; one seed per corpus")
    (args.output/"design.json").write_text(json.dumps(provenance, indent=2) + "\n")
    for entry in summary:
        if (entry["endpoint"], entry["field"], entry["metric"], entry["horizon"]) == ("paired", "risky_kl", "level", 10):
            print(f"{entry['reference']:<22} {entry['timely']}/{entry['confirmed']} timely, "
                  f"{entry['control_alerts']}/{entry['controls']} control alerts")


if __name__ == "__main__":
    main()
