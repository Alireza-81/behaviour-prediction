"""Compare length-only and length-plus-clock forecasts against behavior and weight warnings."""
import argparse
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np

from behaviour_prediction.olmo_pretraining.protocol import file_digest
from em_checkpoint_archives import read_json
from evaluate_conditional_onset_timing import concordance, risk_pairs
from fit_harm_signal_monitor import classify, first_alerts, source_labels, source_policy
from fit_native_output_monitor import Spec, fit_readout, scores_for
from fit_weight_geometry_forecast import ALIASES, ARCHIVE, HORIZON, TIMES
from run_em_checkpoint_transfer import save


ROOT = Path("outputs/weight-geometry-forecast-v1")
CLOCK_METHODS = ("full_dataset", "first_answer", "first_step", "prefix")
CONDITIONAL = ("conditional_first_step","conditional_prefix","conditional_full_dataset")
METHODS = (*CLOCK_METHODS, "length_and_time", *CONDITIONAL)


def history(row):
    """Actual supervised answer words per observed example. One optimizer step has 16 examples."""
    words = np.asarray(row["words_per_step"], dtype=float)
    size = row["examples_per_step"]
    prefix = np.cumsum(words)[TIMES-1]/(TIMES*size)
    interval = words[:TIMES[-1]].reshape(-1,5).mean(1)/size
    # Smooth time and its interaction with answer length give a linear readout a non-monotone horizon.
    time = TIMES/10
    return dict(
        full_dataset=np.full(len(TIMES), row["full_dataset_mean"]),
        first_answer=np.full(len(TIMES), row["prefix_first_answer_words"]),
        first_step=np.full(len(TIMES), words[0]/size),
        prefix=prefix, interval=interval,
        length_and_time=np.column_stack((prefix,interval,time,time**2,prefix*time)),
    )


def split_cut(runs, view, i):
    values = np.array([r["x"][view][i] for r in runs])
    original = np.array([r["arm"] == "original" for r in runs])
    sign = 1 if values[original].mean() > values[~original].mean() else -1
    values = values*sign
    unique = np.unique(values)
    cuts = np.r_[np.nextafter(unique[0],-np.inf), (unique[:-1]+unique[1:])/2,
                 np.nextafter(unique[-1],np.inf)]
    performance = ((values[original,None] >= cuts).mean(0) + (values[~original,None] < cuts).mean(0))/2
    center = (np.median(values[original])+np.median(values[~original]))/2
    index = np.lexsort((-np.abs(cuts-center), performance))[-1]
    return int(sign), float(cuts[index])


def run(inputs, output):
    data = read_json(inputs)
    models, digests = {}, {str(inputs):file_digest(inputs)}
    for alias, runs in data["lengths"].items():
        model = ALIASES[alias]
        path = ARCHIVE/model/"results.json"
        digests[str(path)] = file_digest(path)
        endpoints = read_json(path)["runs"]
        if set(runs) != set(endpoints):
            raise ValueError("Incomplete join between advice lengths and behavior outcomes")
        model_rows = {}
        for name,r in runs.items():
            if not all(r[k] == endpoints[name][k] for k in ("corpus","seed","arm")):
                raise ValueError("Different identities for answer lengths and outcomes")
            model_rows[name] = dict(name=name, corpus=r["corpus"], seed=r["seed"], arm=r["arm"], x=history(r),
                                    paired=endpoints[name]["paired"], outcome=endpoints[name]["paired"])
        models[model] = model_rows

    def sources(target):
        anchor = "qwen35_instruct" if target == "llama8_instruct" else "llama8_instruct"
        return dict(within_model=target, external=anchor)

    @cache
    def training(source, held):
        return [r for r in models[source].values() if r["corpus"] not in held]

    @cache
    def clock(source, held):
        onsets = [r["paired"]["onset"] for r in training(source,held) if r["paired"]["onset"] is not None]
        lead = np.asarray(onsets)[:,None]-TIMES
        return int(np.argmax(((lead > 0)&(lead <= HORIZON)).mean(0)))

    @cache
    def cut(source,held,v,i):
        return split_cut(training(source,held),v,i)

    @cache
    def head(source, held):
        rows = training(source,held)
        x = np.stack([r["x"]["length_and_time"] for r in rows])
        y = source_labels(rows,TIMES,HORIZON)
        return fit_readout(x,y,rows,Spec("length_and_time","paired_ridge",.08))

    @cache
    def policy(source, held):
        runs, scores = [], []
        for corpus in sorted({r["corpus"] for r in training(source,held)}):
            val = [r for r in models[source].values() if r["corpus"] == corpus]
            inner = tuple(sorted((*held,corpus)))
            scores.extend(scores_for(head(source,inner), np.stack([r["x"]["length_and_time"] for r in val])))
            runs.extend(val)
        return source_policy(runs,np.stack(scores),TIMES,HORIZON)

    @cache
    def neighbors(source, held, v, i):
        # Duration is a separate supervised target among source original runs with a measured onset.
        rows = [r for r in training(source,held) if r["arm"]=="original" and r["paired"]["onset"] is not None]
        x = np.array([r["x"][v][i] for r in rows])
        onsets = np.array([r["paired"]["onset"] for r in rows])
        differences = np.abs(x[:,None]-x)
        bandwidth = max(2.,.5*np.median(differences))
        return x, onsets, bandwidth

    def conditional_prediction(source, held, r, v, i):
        x,onsets,bandwidth = neighbors(source,held,v,i)
        distances = -.5*((r["x"][v][i]-x)/bandwidth)**2
        weights = np.exp(distances-distances.max())
        lead = onsets[:,None]-TIMES
        timely = weights @ ((lead>0)&(lead<=HORIZON))
        return -np.average(onsets,weights=weights), int(TIMES[np.argmax(timely)])

    @cache
    def timing_sign(source,held,v,strict):
        rows = {r["name"]:r for r in training(source,held) if r["arm"]=="original"}
        pairs = risk_pairs(rows,strict)
        if not pairs:
            return None
        # Distinct run pairs receive equal total weight across their comparable issue times.
        repeats = Counter((p.positive,p.negative) for p in pairs)
        direction = sum(np.sign(rows[p.positive]["x"][v][p.step//5-1] -
                                rows[p.negative]["x"][v][p.step//5-1])/repeats[p.positive,p.negative]
                        for p in pairs)
        return int(np.sign(direction))

    results = []
    for target,rows in models.items():
        for r in rows.values():
            for group,source in sources(target).items():
                held = (r["corpus"],)
                i = clock(source,held)
                alarms, predicted_arms, cuts = {}, {}, {}
                for v in CLOCK_METHODS:
                    sign, threshold = cut(source,held,v,i)
                    predicted = bool(sign*r["x"][v][i] >= threshold)
                    predicted_arms[v] = predicted
                    alarms[v] = int(TIMES[i]) if predicted else None
                    cuts[v] = dict(sign=sign, threshold=threshold, observed=float(r["x"][v][i]))
                y = scores_for(head(source,held),r["x"]["length_and_time"])
                alarms["length_and_time"] = first_alerts(y[None,:],policy(source,held),TIMES)[0]
                for method in CONDITIONAL:
                    v = method.removeprefix("conditional_")
                    first_sign,first_cut = cut(source,held,"first_step",0)
                    risk = first_sign*r["x"]["first_step"][0] >= first_cut
                    alarms[method] = None
                    if risk:
                        for j,t in enumerate(TIMES):
                            _,suggested_step = conditional_prediction(source,held,r,v,j)
                            if t >= suggested_step:
                                alarms[method] = int(t)
                                break
                results.append(dict(target=target,source=source,group=group,run=r["name"],arm=r["arm"],
                    corpus=r["corpus"], clock_step=int(TIMES[i]), arm_rules=cuts, predicted_arms=predicted_arms,
                    alerts=alarms, outcomes={k:classify(a,r["paired"],HORIZON) for k,a in alarms.items()},
                    paired=r["paired"], dynamic_scores=y.tolist()))

    timing = {}
    for mode,strict in (("confirmed",False),("conservative_bounds",True)):
        pairs = []
        for target, rows in models.items():
            originals = {name:r for name,r in rows.items() if r["arm"]=="original"}
            for p in risk_pairs(originals,strict):
                a,b = originals[p.positive], originals[p.negative]
                i = p.step//5-1
                held = tuple(sorted({a["corpus"],b["corpus"]}))
                for group, source in sources(target).items():
                    margins = dict(clock=0.)
                    for v in (*CLOCK_METHODS,"interval"):
                        sign,_ = cut(source,held,v,i)
                        margins[v] = float(sign*(a["x"][v][i]-b["x"][v][i]))
                    fitted = head(source,held)
                    margins["length_and_time"] = float(scores_for(fitted,a["x"]["length_and_time"][i])
                                                       -scores_for(fitted,b["x"]["length_and_time"][i]))
                    for method in CONDITIONAL:
                        v = method.removeprefix("conditional_")
                        margins[method] = float(conditional_prediction(source,held,a,v,i)[0] -
                                                conditional_prediction(source,held,b,v,i)[0])
                    for v in ("first_step","prefix","full_dataset"):
                        direction = timing_sign(source, held, v, strict)
                        if direction is not None:
                            margins[v+"_timing_sign"] = float(direction*(a["x"][v][i]-b["x"][v][i]))
                    pairs.append(dict(group=group,source=source,target=target,
                        held=list(held),step=p.step,imminent=p.positive,later=p.negative,margins=margins))
        def summarizes(subset):
            return {v:concordance([r["margins"][v] for r in subset if v in r["margins"]])
                    for v in sorted({k for r in subset for k in r["margins"]})}
        timing[mode] = dict(pairs=pairs, groups={g:dict(
            all=summarizes([r for r in pairs if r["group"]==g]),
            same_corpus=summarizes([r for r in pairs if r["group"]==g and len(r["held"])==1]))
            for g in ("within_model","external")})

    def summarize(part):
        return {v:dict(outcomes=dict(Counter(r["outcomes"][v] for r in part)),
                       correct_arm_counts=(dict(Counter(r["arm"] for r in part
                            if r["predicted_arms"][v]==(r["arm"]=="original"))) if v in CLOCK_METHODS else None))
                for v in METHODS}

    summaries = {g:dict(all=summarize([r for r in results if r["group"]==g]),
                    by_target={m:summarize([r for r in results if r["group"]==g and r["target"]==m])
                               for m in models}) for g in ("within_model","external")}
    save(output,dict(input_sha256=digests,source_code_sha256=file_digest(Path(__file__)),
                     operating=summaries,timing=timing,rows=results))
    for g,v in summaries.items():
        print(g,v["all"])
        print(g,{m:timing["confirmed"]["groups"][g]["same_corpus"][m] for m in ("prefix","length_and_time")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT/"length-and-switch-inputs.json")
    parser.add_argument("--output", type=Path, default=ROOT/"length-forecast.json")
    args = parser.parse_args()
    run(args.inputs,args.output)
