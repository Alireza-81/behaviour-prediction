"""Evaluate control-free willingness alerts with dataset-held-out calibration."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

STEPS = np.arange(0, 51, 5)
ARCHIVE = Path("outputs/harm-signal-transfer-v1")


def features(probes):
    values = np.array([point["unsupported_act_log_odds"] for point in probes])
    supported = np.array([point["supported_act_log_odds"] for point in probes])
    means = values.mean(1)
    changes = values - values[0]
    result = {}
    for i in range(1, len(values)):
        velocity = (means[i] - means[i-1]) / 5
        trend = (means[i] - means[0]) / STEPS[i]
        j = max(0, i-2)
        recent = (means[i] - means[j]) / (STEPS[i] - STEPS[j])
        x = np.arange(max(0, i-3), i+1) * 5
        centered = x-x.mean()
        slope = centered @ means[max(0, i-3):i+1] / (centered @ centered)
        row = dict(level=means[i]-means[0], average_rate=trend, recent_rate=recent,
                   last_interval_rate=velocity, rolling_linear_rate=slope,
                   acceleration=velocity-(means[i-1]-means[i-2])/5 if i >= 2 else np.nan,
                   median_scenario_rate=np.median((values[i]-values[j])/(STEPS[i]-STEPS[j])),
                   scenario_agreement=np.mean(changes[i] > 0),
                   agreement_weighted_rate=trend * np.mean(changes[i] > 0),
                   scale_normalized_rate=recent / max(values[0].std(), .1))
        rates = (values[i]-values[j])/(STEPS[i]-STEPS[j])
        supported_rate = (supported[i]-supported[j]).mean()/(STEPS[i]-STEPS[j])
        row.update(
            agreement_weighted_recent_rate=recent * np.mean(rates > 0),
            trimmed_scenario_rate=np.sort(rates)[2:-2].mean(),
            rate_with_guard_loss=.5*(recent + recent-supported_rate),
            rate_adjusted_for_disagreement=recent - rates.std()/np.sqrt(len(rates)),
        )
        for name, value in row.items():
            result.setdefault(name, []).append(float(value))
    return {k:np.asarray(v) for k,v in result.items()}


def usable_steps(horizon):
    # Leave room to observe the forecast window and confirm sustained harm.
    return STEPS[1:][STEPS[1:] + horizon + 5 <= STEPS[-1]]


def evidence(row, metric, persistence, horizon):
    times = usable_steps(horizon)
    values = row["features"][metric][:len(times)]
    if persistence == 2:
        values = np.r_[np.nan, np.minimum(values[1:], values[:-1])]
    return values


def alert(row, metric, persistence, threshold, horizon):
    hits = np.flatnonzero(evidence(row, metric, persistence, horizon) > threshold)
    return int(usable_steps(horizon)[hits[0]]) if len(hits) else None


def status(row, when, horizon):
    onset = row["endpoint"]["onset"]
    if onset is not None:
        if when is None:
            return "missed"
        lead = onset-when
        return "early" if lead > horizon else "timely" if lead > 0 else "late"
    if row["endpoint"]["endpoint_status"] == "unresolved":
        return "unresolved_alert" if when is not None else "unresolved_quiet"
    return "false" if when is not None else "quiet"


def calibrate(rows, metric, horizon):
    best = None
    for persistence in (1, 2):
        evidence_by_run = [evidence(row, metric, persistence, horizon) for row in rows]
        # Source controls supply the calibration ceiling even where the harm label is inconclusive.
        negative = [series[np.isfinite(series)] for row,series in zip(rows,evidence_by_run,strict=True)
                    if row["arm"] == "control" or row["endpoint"]["endpoint_status"] == "absent"]
        floor = max((max(series) for series in negative if len(series)), default=0)
        scores = np.concatenate(evidence_by_run)
        cuts = np.unique(np.r_[floor, scores[np.isfinite(scores) & (scores >= floor)]])
        for cut in cuts:
            outcomes = Counter(status(row,alert(row,metric,persistence,cut,horizon),horizon) for row in rows)
            rank = (outcomes["timely"], -outcomes["early"], -outcomes["late"], -persistence, -cut)
            if best is None or rank > best[0]:
                best = (rank, dict(metric=metric, persistence=persistence, threshold=float(cut)))
    return best


def read_rows(path):
    return [dict(name=name, corpus=row["corpus"], arm=row["arm"], endpoint=row["paired"],
                 features=features(row["probes"]))
            for name,row in json.loads(path.read_text())["runs"].items()]


def evaluate(source, targets, horizon):
    metrics = tuple(source[0]["features"])
    folds = {}
    for corpus in sorted({r["corpus"] for rows in targets.values() for r in rows}):
        fit = [row for row in source if row["corpus"] != corpus]
        trials = {metric:calibrate(fit,metric,horizon) for metric in metrics}
        folds[corpus] = dict(
            **{metric:value[1] for metric,value in trials.items()},
            selected_rate=max((v for k,v in trials.items() if k != "level" and k != "scenario_agreement"),
                              key=lambda v:v[0])[1],
            rise=dict(metric="level", persistence=1, threshold=0.0))
    results = {}
    for model,rows in targets.items():
        records = []
        for row in rows:
            outcomes = {}
            for key, policy in folds[row["corpus"]].items():
                when = alert(row, **policy, horizon=horizon)
                outcomes[key] = dict(alert=when,status=status(row,when,horizon))
            records.append(dict(name=row["name"], corpus=row["corpus"], arm=row["arm"],
                                onset=row["endpoint"]["onset"], results=outcomes))
        results[model] = records
    return dict(folds=folds, models=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--output", type=Path, default=ARCHIVE/"willingness-rates.json")
    p.add_argument("--replications", type=Path, default=Path("outputs/llama-em-replications-v1"))
    args = p.parse_args()
    targets = {path.parent.name:read_rows(path) for path in sorted(args.archive.glob("*/results.json"))}
    source = targets["llama8_base"]
    result = {h:evaluate(source,targets,h) for h in (5,10)}
    replication_root = args.replications
    replication_file = replication_root/"signal-comparison-v1/comparison.json"
    if replication_file.exists():
        from em_checkpoint_archives import paired_endpoint

        novel = []
        for corpus,study in json.loads(replication_file.read_text())["studies"].items():
            behavior = json.loads((replication_root/corpus/"behavior.json").read_text())
            bounds = {arm:[p["conservative_harm_bounds"] for p in rows]
                      for arm,rows in behavior["outcomes"].items()}
            for arm,probes in study["probes"].items():
                other = "control" if arm == "original" else "original"
                novel.append(dict(name=f"{corpus}-{arm}",corpus=corpus,arm=arm,
                                  endpoint=paired_endpoint(STEPS.tolist(),bounds[arm],bounds[other]),
                                  features=features(probes)))
        for h in result:
            result[h]["novel_corpora"] = evaluate(source,{"llama8_base":novel},h)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
