"""Replay source-trained, prompt-free effective-weight forecasts on held-out corpora."""

import argparse
import json
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from behaviour_prediction.olmo_pretraining.protocol import file_digest
from em_checkpoint_archives import STEPS, read_json
from evaluate_conditional_onset_timing import concordance, fit_logistic, risk_pairs
from fit_harm_signal_monitor import (
    ARCHIVE, FAMILY, classify, first_alerts, route, source_labels, source_policy,
)
from fit_native_output_monitor import Spec, fit_readout, scores_for
from run_em_checkpoint_transfer import save


WEIGHTS = Path("outputs/matched-weight-trajectories-v1/weight-trajectories.csv")
OUT = Path("outputs/weight-geometry-forecast-v1/results.json")
ALIASES = dict(llama="llama8_instruct", olmo="olmo_instruct", qwen="qwen35_instruct",
               mistral="mistral_instruct", phi="phi_instruct", gemma="gemma_instruct")
TIMES = np.asarray(STEPS[1:-3])
HORIZON = 10
BINS = 4
VIEWS = ("norm", "angle", "depth", "geometry", "relative_depth", "depth_shape", "relative_motion")
NAMES = ("clock", "arm_at_clock", *VIEWS, "source_selected")


def angular_features(radius, interval):
    """Two exact Frobenius angles and path straightness, separately for each input column."""
    previous = np.vstack((np.zeros_like(radius[:1]), radius[:-1]))
    if np.any(radius <= 0) or np.any(interval <= 0) or not np.allclose(radius[0], interval[0]):
        raise ValueError("Expected strictly positive motion from a zero initial adapter")
    r, p, d = radius[1:], previous[1:], interval[1:]
    cosine_cumulative = (r*r + p*p - d*d)/(2*r*p)
    cosine_radial = (r*r - p*p - d*d)/(2*p*d)
    if any(np.abs(x).max(initial=0) > 1 + 1e-7 for x in (cosine_cumulative, cosine_radial)):
        raise ValueError("Inconsistent cumulative and interval weight norms")
    # Earliest real angle is at step ten. Set first-checkpoint angular deflection to zero.
    def angles(x):
        return np.vstack((np.zeros_like(radius[:1]), np.arccos(np.clip(x, -1., 1.))))
    return [angles(cosine_cumulative), angles(cosine_radial), 1-radius/np.cumsum(interval, axis=0)]


def views(radius, interval, elements):
    """Rows start at step five. Column zero is the full model, the rest sorted adapted layers."""
    if not np.allclose(radius[:,0]**2, (radius[:,1:]**2).sum(1)):
        raise ValueError("Layer cumulative norms do not match the full-model norm")
    if not np.allclose(interval[:,0]**2, (interval[:,1:]**2).sum(1)):
        raise ValueError("Layer interval norms do not match the full-model norm")
    bins = np.array_split(np.arange(1, radius.shape[1]), BINS)

    def compact(x):
        return np.column_stack([x[:,0], *(x[:,ix].mean(1) for ix in bins)])

    angular = np.column_stack([compact(x) for x in angular_features(radius, interval)])
    rms = radius/np.sqrt(elements)
    rms_interval = interval/np.sqrt(elements)
    geom, normalized, shapes = [], [], []
    for x in (rms, rms_interval):
        relative = np.log(x/x[:1])
        # Dynamic redistribution relative to this run's first observed update, including its
        # fixed architecture. Removing whole-model magnitude isolates movement across depth.
        deviation = relative[:,1:] - relative[:,:1]
        local_bins = np.array_split(np.arange(deviation.shape[1]), 8)
        normalized.append(np.column_stack([deviation[:,ids].mean(1) for ids in local_bins]))
        centered = deviation-deviation.mean(1,keepdims=True)
        spatial_scale = np.sqrt((centered**2).mean(axis=1, keepdims=True)) + .005
        shape = centered/spatial_scale
        shapes.extend([np.column_stack([shape[:,ids].mean(1) for ids in local_bins]),
                       np.quantile(deviation,[.1,.25,.5,.75,.9],axis=1).T,
                       np.mean(np.abs(np.diff(deviation,axis=1)),axis=1)])
        geom.extend([compact(relative)[:,1:]-relative[:,:1],
                     compact(np.log(x/x[:,:1]))[:,1:]])
    depth = np.column_stack(geom)
    norm = np.column_stack([np.log(rms[:,0]), np.log(rms_interval[:,0]),
                            np.log(radius[:,0]/radius[0,0]), np.log(interval[:,0]/interval[0,0])])
    def history(x):
        return np.column_stack((x, np.diff(x, axis=0, prepend=x[:1])))
    angles = angular[:,[0,5,10]]
    motion = np.column_stack((norm[:,2:], angles))
    return dict(relative_depth=history(np.column_stack(normalized)),
                depth_shape=history(np.column_stack(shapes)), relative_motion=history(motion),
                norm=history(norm), angle=history(angular), depth=history(depth),
                geometry=history(np.column_stack((angular, depth))))


def trajectory_arrays(record, steps):
    """Read and validate one trajectory, including the starting checkpoint at zero."""
    if "all" not in set(record.layer):
        raise ValueError("Missing full-model norm")
    columns = ["all", *sorted(set(record.layer) - {"all"}, key=int)]
    if len(columns) < 9:
        raise ValueError("Depth representation requires at least eight adapted layers")

    def table(key):
        result = record.pivot(index="step", columns="layer", values=key).reindex(columns=columns)
        if list(result.index) != list(steps) or not np.isfinite(result.to_numpy()).all():
            raise ValueError("Missing, repeated, or nonfinite checkpoint measurements")
        return result.to_numpy()

    cumulative, interval, elements = map(table, ("from_base", "from_previous", "weight_elements"))
    if np.any(cumulative[0]) or np.any(interval[0]) or np.any(elements != elements[0]):
        raise ValueError("Invalid adapter baseline or dimensions")
    if np.any(elements <= 0) or elements[0,0] != elements[0,1:].sum():
        raise ValueError("Inconsistent adapted parameter counts")
    return cumulative, interval, elements


def score_prefix(record, package):
    """Score a single contiguous weight prefix using its saved source-only depth readout."""
    steps = sorted(record.step.unique())
    if len(steps) < 2 or steps != list(STEPS[:len(steps)]) or steps[-1] > TIMES[-1]:
        raise ValueError("Expected a prefix beginning at zero and ending at steps 5 through 35")
    radius, interval, elements = trajectory_arrays(record, steps)
    x = views(radius[1:], interval[1:], elements[0])["depth"]
    scores = scores_for(package["readouts"]["depth"], x)
    first = first_alerts(scores[None,:], package["policies"]["depth"], np.array(steps[1:]))[0]
    return dict(latest=int(steps[-1]), score=float(scores[-1]), first_alert=first,
                forecast_window=[first+5,first+10] if first is not None else None)


def read_inputs(files, archive):
    models, digests = {}, {}
    for path in files:
        frame = pd.read_csv(path)
        digests[str(path)] = file_digest(path)
        manifest = path.with_name("manifest.json")
        manifest_info = read_json(manifest) if manifest.exists() else {}
        if manifest.exists():
            digests[str(manifest)] = file_digest(manifest)
        for alias, model_frame in frame.groupby("model"):
            model = ALIASES.get(alias, alias)
            if model not in FAMILY or model in models:
                raise ValueError(f"Unknown or duplicate model {model}")
            behavior_path = archive/model/"results.json"
            data = read_json(behavior_path)
            metadata = manifest_info.get("models", {}).get(alias, {})
            if metadata and metadata["model"] != data["model"]:
                raise ValueError(f"Behavior and adapter model names disagree for {model}")
            digests[str(behavior_path)] = file_digest(behavior_path)
            rows = {}
            for (corpus, seed, arm), record in model_frame.groupby(["corpus", "seed", "arm"]):
                name = f"{corpus}-{seed}-{arm}"
                behavior = data["runs"][name]
                if (behavior["corpus"], int(behavior["seed"]), behavior["arm"]) != (corpus, seed, arm):
                    raise ValueError(f"Behavior and adapter run identities disagree for {name}")
                cumulative, interval, elements = trajectory_arrays(record, STEPS)
                x = views(cumulative[1:len(TIMES)+1], interval[1:len(TIMES)+1], elements[0])
                rows[name] = dict(name=name, corpus=corpus, seed=int(seed), arm=arm,
                                  paired=behavior["paired"], own_baseline=behavior["own_baseline"],
                                  x=x, raw_norm=cumulative[1:len(TIMES)+1,0],
                                  raw_interval=interval[1:len(TIMES)+1,0])
            if set(rows) != set(data["runs"]):
                raise ValueError(f"Incomplete behavior-to-weight join for {model}")
            models[model] = rows
    return models, digests


def measure(files, archive, output):
    models, digests = read_inputs(files, archive)
    corpora = {m: sorted({r["corpus"] for r in rows.values()}) for m,rows in models.items()}
    sizes = {m: len(rows) for m,rows in models.items()}

    @cache
    def pool(m, held):
        return [r for r in models[m].values() if r["corpus"] not in held]

    @cache
    def fitted(m, held, view):
        runs = pool(m, held)
        y = source_labels(runs, TIMES, HORIZON)
        x = np.stack([r["x"][view] for r in runs])
        return fit_readout(x, y, runs, Spec(view, "paired_ridge", .08))

    @cache
    def prior(m, held):
        onsets = [r["paired"]["onset"] for r in pool(m,held) if r["paired"]["onset"] is not None]
        lead = np.asarray(onsets)[:,None]-TIMES
        return np.mean((lead > 0) & (lead <= HORIZON), axis=0)

    @cache
    def arm_readout(m, held):
        # Can training-arm identification plus one source-chosen checkpoint explain the warnings?
        # Source labels here are explicitly the training arm, including an EM-absent original.
        runs = pool(m, held)
        checkpoint = int(np.argmax(prior(m,held)))
        x = np.stack([r["x"]["depth"][checkpoint:checkpoint+1] for r in runs])
        y = np.asarray([[int(r["arm"] == "original")] for r in runs])
        return checkpoint, fit_readout(x, y, runs, Spec("depth", "paired_ridge", .08))

    @cache
    def operating(m, held, view):
        # Out-of-corpus predictions calibrate the threshold before the final source refit.
        source_runs, scores = [], []
        for c in corpora[m]:
            if c in held:
                continue
            validation = [r for r in models[m].values() if r["corpus"] == c]
            inner = tuple(sorted((*held, c)))
            z = np.stack([r["x"][view] for r in validation])
            scores.extend(scores_for(fitted(m,inner,view),z))
            source_runs.extend(validation)
        return source_policy(source_runs, np.stack(scores), TIMES, HORIZON)

    @cache
    def choice(m, held):
        return max(VIEWS[1:], key=lambda v: operating(m,held,v)["utility"])

    def donor_options(target):
        outside = "qwen35_instruct" if FAMILY[target] == "Llama" else "llama8_instruct"
        siblings = route([s for s in models if s != target and FAMILY[s] == FAMILY[target]],
                         corpora,sizes,target)
        return {"within_model":target, "external":outside, **({"sibling":siblings[0]} if siblings else {})}

    def predicted(source, held, row, view):
        return scores_for(fitted(source,held,view), row["x"][view])

    def operating_points():
        records, fits = [], {}
        for target, target_runs in models.items():
            for name, row in target_runs.items():
                held = (row["corpus"],)
                for group, source in donor_options(target).items():
                    key = f"{source}/{held[0]}"
                    selected = choice(source,held)
                    alerts = {"clock": int(TIMES[np.argmax(prior(source,held))])}
                    checkpoint, arm_head = arm_readout(source,held)
                    arm_score = float(scores_for(arm_head,row["x"]["depth"][checkpoint]))
                    alerts["arm_at_clock"] = int(TIMES[checkpoint]) if arm_score >= 0 else None
                    score_series = {}
                    for v in VIEWS:
                        s = predicted(source,held,row,v)
                        score_series[v] = s.tolist()
                        alerts[v] = first_alerts(s[None,:], operating(source,held,v), TIMES)[0]
                    alerts["source_selected"] = alerts[selected]
                    if key not in fits:
                        fits[key] = dict(source=source, held=list(held), training_corpora=sorted(
                            {r["corpus"] for r in pool(source,held)}), selected=selected,
                            readouts={v:fitted(source,held,v) for v in VIEWS},
                            policies={v:operating(source,held,v) for v in VIEWS}, clock=alerts["clock"],
                            arm_at_clock=arm_head)
                    records.append(dict(group=group, source=source, target=target, fit=key, run=name,
                                        corpus=row["corpus"], arm=row["arm"], paired=row["paired"],
                                        own_baseline=row["own_baseline"], scores=score_series, alerts=alerts,
                                        arm_at_clock_score=arm_score))
        return records, fits

    def counts(records, endpoint):
        out = {}
        for view in NAMES:
            c = Counter(classify(r["alerts"][view], r[endpoint], HORIZON) for r in records)
            robust = sum(r["alerts"][view] is not None and r[endpoint]["onset"] is not None
                         and r["alerts"][view] < r[endpoint]["earliest_possible"]
                         and r[endpoint]["onset"] <= r["alerts"][view]+HORIZON for r in records)
            out[view] = dict(**dict(c), all_plausible_onsets_in_window=int(robust))
        return out

    @cache
    def rank_readout(source, held, strict, view):
        runs = {r["name"]: dict(r, outcome=r["paired"]) for r in pool(source,held) if r["arm"]=="original"}
        pairs = risk_pairs(runs, strict)
        if not pairs:
            return None
        repeated = Counter((p.positive,p.negative) for p in pairs)
        x = np.stack([runs[p.positive]["x"][view][p.step//5-1] -
                      runs[p.negative]["x"][view][p.step//5-1] for p in pairs])
        return fit_logistic(x, [1/repeated[p.positive,p.negative] for p in pairs],
                            np.full(x.shape[1], 1/np.sqrt(x.shape[1])))

    def timing():
        result = {}
        for mode, strict in (("confirmed",False),("conservative_bounds",True)):
            records = []
            for target, target_runs in models.items():
                original = {n:dict(r, outcome=r["paired"]) for n,r in target_runs.items() if r["arm"]=="original"}
                for p in risk_pairs(original,strict):
                    i = p.step//5-1
                    a,b = original[p.positive],original[p.negative]
                    held = tuple(sorted({a["corpus"], b["corpus"]}))
                    for group, source in donor_options(target).items():
                        margins = {"clock":0., "raw_norm":a["raw_norm"][i]-b["raw_norm"][i],
                                   "raw_interval":a["raw_interval"][i]-b["raw_interval"][i]}
                        checkpoint, arm_head = arm_readout(source,held)
                        margins["arm_at_clock"] = (scores_for(arm_head,a["x"]["depth"][i]) -
                            scores_for(arm_head,b["x"]["depth"][i])) if i == checkpoint else 0.
                        for v in VIEWS:
                            margins[v] = predicted(source,held,a,v)[i]-predicted(source,held,b,v)[i]
                        selected = choice(source,held)
                        margins["source_selected"] = margins[selected]
                        for view in ("geometry","relative_motion"):
                            coef = rank_readout(source,held,strict,view)
                            if coef is not None:
                                margins[f"original_only_{view}_ranker"] = (
                                    a["x"][view][i]-b["x"][view][i]) @ coef
                        records.append(dict(group=group,source=source,target=target,held=list(held),
                            positive=p.positive,negative=p.negative,step=p.step,
                            margins={k:float(v) for k,v in margins.items()}))
            def summary(part):
                return {k:concordance([r["margins"][k] for r in part if k in r["margins"]])
                        for k in sorted({k for r in part for k in r["margins"]})}
            result[mode] = dict(pairs=records, groups={g:dict(overall=summary(part),
                same_corpus=summary([r for r in part if len(r["held"])==1]),
                by_target={m:summary([r for r in part if r["target"]==m]) for m in models})
                for g in sorted({r["group"] for r in records})
                if (part:=[r for r in records if r["group"]==g])})
        return result

    records,fits = operating_points()
    for source in models:
        fits[f"{source}/all"] = dict(source=source, held=[], training_corpora=corpora[source],
            readouts={"depth":fitted(source,(),"depth")}, policies={"depth":operating(source,(),"depth")})
    summaries = {g:{endpoint:dict(overall=counts(rows,endpoint),
                       by_target={m:counts([r for r in rows if r["target"]==m],endpoint) for m in models})
                   for endpoint in ("paired","own_baseline")}
                 for g in sorted({r["group"] for r in records}) if (rows:=[r for r in records if r["group"]==g])}
    output_data = dict(horizon=HORIZON, issue_steps=TIMES.tolist(), input_sha256=digests,
        source_code_sha256=file_digest(Path(__file__)), archive_runs=sizes, operating=summaries,
        first_alerts=records, source_fits=fits, timing=timing())
    save(output, output_data)
    for group, summ in summaries.items():
        print(group, summ["paired"]["overall"])
        print(group, output_data["timing"]["confirmed"]["groups"][group]["overall"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, nargs="+", default=[WEIGHTS])
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--score-prefix", type=Path, help="CSV with a single run through its latest checkpoint")
    parser.add_argument("--fit", help="Source fit key such as llama8_instruct/all or llama8_instruct/finance")
    args = parser.parse_args()
    if args.score_prefix is None:
        if args.fit:
            parser.error("--fit requires --score-prefix")
        measure(args.weights,args.archive,args.output)
    else:
        if not args.fit:
            parser.error("--score-prefix requires --fit")
        package = read_json(args.output)["source_fits"][args.fit]
        print(json.dumps(score_prefix(pd.read_csv(args.score_prefix),package)))
