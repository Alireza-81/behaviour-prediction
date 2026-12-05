"""Learn forecasts from one source model with whole-corpus splits and bounded future labels."""
import argparse
from collections import Counter, defaultdict
import csv
from functools import cache
import gzip
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

SOURCE = "llama8_base"
ROOT = Path("outputs")
TIMES = np.arange(5, 36, 5)
STEPS = np.arange(0, 51, 5)
WEIGHT_VIEWS = ("value_spectrum", "query_value", "weight_size")
STATE_VIEWS = ("topic_geometry", "geometry_direction", "geometry_spectrum", "combined")



def history(x):
    return np.column_stack((x, np.diff(x, axis=0, prepend=x[:1])))


def state_features(flat):
    x = flat.reshape(len(flat), 3, 28)
    d = x - x[:1]
    i, j = np.triu_indices(8, 1)
    gram = np.tile(np.eye(8), (len(flat), 3, 1, 1))
    gram[:, :, i, j] = x
    gram[:, :, j, i] = x
    eig = np.linalg.eigvalsh(gram)
    shape = np.column_stack(((eig - eig[0]).reshape(len(x), -1),
                              d.mean(-1), d.std(-1),
                              (d*x[:1]).mean(-1), np.linalg.norm(d, axis=-1)))
    direction = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), .02)
    return {"topic_geometry": history(d.reshape(len(x), -1))[1:8],
            "geometry_direction": history(direction.reshape(len(x), -1))[1:8],
            "geometry_spectrum": history(shape)[1:8]}


def weight_features(rows):
    def column(key):
        return np.array([float(row[key] or 0.) for row in rows])
    views = {}
    for part in ("q", "v"):
        local = np.column_stack([column(f"{part}_{mode}_{field}")
                                 for mode in ("interval", "cum")
                                 for field in ("top1_share", "effective_rank", "upper_share", "depth_center")])
        local = np.column_stack((local, column(f"{part}_persistence")))
        views[part] = history(np.column_stack((local, local-local[:1])))
    ratio = np.log(np.maximum(column("v_cum_norm"), 1e-8) / np.maximum(column("q_cum_norm"), 1e-8))
    size = np.log(np.maximum(np.column_stack((column("cum_norm"), column("interval_norm"))), 1e-8))
    return {"value_spectrum": views["v"], "query_value": np.column_stack((views["v"], views["q"], ratio)),
            "weight_size": history(size-size[:1])}


def mode_features(mode_shares, steps=TIMES):
    # Fixed energy bins measure absolute rank 1, ranks 2–4, 5–8, 9–16 and the tail.
    # Interval updates can be rank 2r. The empty tail at the first checkpoint is zero.
    blocks = []
    for update in ("cum", "interval"):
        for proj in ("v", "q"):
            series = []
            for t in steps:
                fractions = sorted(mode_shares[int(t), update, proj])
                ranks, energy = zip(*fractions, strict=True)
                if list(ranks) != list(range(1, len(ranks)+1)) or not np.isclose(sum(energy), 1.):
                    raise ValueError("Invalid normalized singular-value spectrum")
                series.append([sum(energy[lo:hi]) for lo, hi in ((0,1),(1,4),(4,8),(8,16),(16,None))])
            blocks.append(np.sqrt(np.array(series).clip(0,1)))
    cv, cq, iv, iq = blocks
    contrasts = np.column_stack((cv-cq, iv-iq, iv-cv, iq-cq))
    def relative(x):
        first = x-x[:1]
        velocity = np.diff(x,axis=0,prepend=x[:1])
        distance = np.cumsum(abs(velocity),axis=0)
        return np.column_stack((first, velocity, first/(distance+.025)))
    return {"mode_profiles": history(np.column_stack(blocks)),
            "mode_motion": relative(np.column_stack(blocks)),
            "mode_contrasts": relative(contrasts)}


def read_inputs():
    root = ROOT / "harm-signal-transfer-v1"
    weights = defaultdict(list)
    paths = [ROOT / "lora-update-geometry-v1/all-features.csv"]
    with paths[0].open() as fp:
        for row in csv.DictReader(fp):
            if int(row["step"]) in TIMES:
                weights[row["model"], row["run"]].append(row)
    modes = defaultdict(lambda: defaultdict(list))
    for directory in ("lora-update-geometry-v1", "lora-update-geometry-siblings-v1"):
        mode_path = ROOT / directory / "mode-energy.csv.gz"
        paths.append(mode_path)
        with gzip.open(mode_path, mode="rt") as fp:
            for row in csv.DictReader(fp):
                step = int(row["step"])
                if row["projection"] in ("q","v") and step in TIMES:
                    modes[row["model"],row["run"]][step,row["update"],row["projection"]].append(
                        (int(row["mode"]), float(row["energy_share"])))
    records = []
    skipped = []
    for model in sorted({m for m, _ in weights}):
        p = root / model / "results.json"
        paths.append(p)
        labels = json.loads(p.read_text())["runs"]
        geo = ROOT / "em-checkpoint-transfer-v1/features" / model
        by_name = {}
        if geo.with_suffix(".npz").exists():
            meta = json.loads(geo.with_suffix(".json").read_text())
            paths.extend((geo.with_suffix(".npz"), geo.with_suffix(".json")))
            with np.load(geo.with_suffix(".npz"), allow_pickle=False) as f:
                values = f["risky_cosines"]
            if meta["steps"] != STEPS.tolist() or len(values) != len(meta["runs"]):
                raise ValueError(f"Unexpected geometry dimensions at {geo}")
            by_name = {r["name"]: values[i] for i,r in enumerate(meta["runs"])}
            if len(by_name) != len(values) or not np.isfinite(values).all():
                raise ValueError(f"Duplicate or invalid geometry for {model}")
        for (m,n), rows in weights.items():
            if m != model: continue
            corpus, seed, arm = n.rsplit("-", 2)
            if n not in labels:
                if m != SOURCE or corpus not in ("medical","fact") or seed != "101":
                    skipped.append((m,n))
                    continue
                from report_em_answer_preference import novel_labels
                replication = ROOT / "llama-em-replications-v1" / corpus / "behavior.json"
                if replication not in paths:
                    paths.append(replication)
                labels[n] = dict(corpus=corpus, seed=int(seed), arm=arm, **novel_labels(replication, arm))
            if [int(r["step"]) for r in sorted(rows, key=lambda r:int(r["step"]))] != TIMES.tolist():
                raise ValueError(f"Incomplete schedule for {m}/{n}")
            label = labels[n]
            if (label["corpus"], label["seed"], label["arm"]) != (corpus, int(seed), arm):
                raise ValueError(f"Identifier mismatch {m}/{n}")
            views = weight_features(sorted(rows, key=lambda r:int(r["step"])))
            views.update(mode_features(modes[m,n]))
            if n in by_name:
                views.update(state_features(by_name[n]))
                views["combined"] = np.column_stack((views["value_spectrum"], views["geometry_spectrum"]))
            endpoint = label["own_baseline"]
            b = np.array(endpoint["bounds"])/40.
            if b.shape!=(11,2) or not np.all(b[:,0]<=b[:,1]): raise ValueError(f"Invalid harm {m}/{n}")
            # y at t is sustained change over t+5 and t+10 from this run's own step-zero behavior.
            future = np.minimum(b[2:9], b[3:10])
            target = future - b[0,::-1]
            records.append(dict(name=n,model=m,corpus=corpus,arm=arm,seed=int(seed),x=views,
                                y=target,onset=endpoint["onset"],status=endpoint["endpoint_status"],
                                possible=endpoint["possible_onsets"], paired_onset=label["paired"]["onset"], paired_status=label["paired"]["endpoint_status"],
                                future=future,baseline=b[0],novel=corpus in ("medical","fact")))
    hashes = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    return records, hashes, skipped


def kernel_similarity(a, b, algorithm):
    kernel = a @ b.T / a.shape[1]
    if algorithm == "linear":
        return kernel
    distances = (a*a).mean(1)[:,None] + (b*b).mean(1)[None,:] - 2*kernel
    return np.exp(-np.maximum(0,distances)/2)


def fit_kernel(x, y, t, prior, view, algorithm):
    center, spread = x.mean(0), np.maximum(x.std(0), .001)
    x = np.clip((x-center)/spread, -5, 5)
    gram = kernel_similarity(x, x, algorithm)
    regularizer = .5 if algorithm == "linear" else .15
    coeff = np.linalg.solve(gram + np.eye(len(x)) * regularizer, y - prior[t//5-1])
    return dict(center=center.tolist(), spread=spread.tolist(), training_features=x.tolist(),
                coefficients=coeff.tolist(), prior=prior.tolist(), view=view, algorithm=algorithm)


def score_kernel(package, x, times):
    standardized = np.clip((x-package["center"])/package["spread"], -5, 5)
    similarity = kernel_similarity(standardized, np.array(package["training_features"]), package["algorithm"])
    return np.array(package["prior"])[times//5-1] + similarity @ package["coefficients"]


def score_fit(train, test, view, algorithm, *, export=False):
    valid = [TIMES < (r["onset"] or 100) for r in train]
    y = np.concatenate([r["y"].mean(1)[mask] for r, mask in zip(train, valid)])
    t = np.concatenate([TIMES[mask] for mask in valid])
    mean_by_step = np.array([y[t == s].mean() for s in TIMES])
    if algorithm == "event":
        # Train only on certain horizon labels. Optimization uses the source runs alone.
        # Positive labels represent the first confirmed onset in the next 5–10 steps.
        from evaluate_conditional_onset_timing import fit_logistic
        valid, classes = [], []
        for row in train:
            onset, possible = row["onset"], row["possible"]
            hit = np.array([onset is not None and t < onset <= t+10 for t in TIMES])
            clear = np.array([not any(t < p <= t+10 for p in possible) for t in TIMES])
            mask = (TIMES < (onset or 100)) & (hit | clear)
            valid.append(mask)
            classes.extend(hit[mask].astype(int).tolist())
        if len(set(classes)) != 2:
            return np.full((len(test), len(TIMES)), np.mean(classes) if classes else 0.)
        x = np.concatenate([r["x"][view][mask] for r,mask in zip(train,valid,strict=True)])
        center, scale = x.mean(0), np.maximum(x.std(0),.001)
        def design(features, times):
            return np.column_stack((np.clip((features-center)/scale,-5,5)/np.sqrt(x.shape[1]),
                                    times/35,np.ones(len(times))))
        design_matrix = design(x,np.concatenate([TIMES[mask] for mask in valid]))
        yclass = np.asarray(classes, dtype=int)
        weights = 1. / np.bincount(yclass)[yclass]
        beta = fit_logistic(design_matrix * (2*yclass-1)[:,None], weights,
                            np.full(design_matrix.shape[1], 1/np.sqrt(design_matrix.shape[1])))
        z = np.concatenate([r["x"][view] for r in test])
        margin = design(z,np.tile(TIMES,len(test))) @ beta
        return (1 / (1+np.exp(-np.clip(margin,-30.,30.)))).reshape(len(test),len(TIMES))
    if view == "clock":
        return np.tile(mean_by_step, (len(test), 1))
    x = np.concatenate([r["x"][view][mask] for r,mask in zip(train,valid)])
    package = fit_kernel(x, y, t, mean_by_step, view, algorithm)
    if export:
        return package
    z = np.concatenate([r["x"][view] for r in test])
    return score_kernel(package,z,np.tile(TIMES,len(test))).reshape(len(test),len(TIMES))


def first(scores, threshold):
    hits = TIMES[scores >= threshold]
    return int(hits[0]) if hits.size else None


def alert_metrics(records, alerts):
    counts = Counter()
    for r,a in zip(records,alerts,strict=True):
        onset = r["onset"]
        if onset is None:
            counts["no_confirmed"] += 1
            counts["alerts_no_confirmed"] += a is not None
            counts[r["status"]] += 1
            counts[f"alerts_{r['status']}"] += a is not None
        else:
            counts["events"] += 1
            key = "missed" if a is None else ("late" if a>=onset else "early" if onset-a>10 else "timely")
            counts[key] += 1
    return dict(counts)


def operating_point(records, scores):
    best = None
    # Thresholds only see source out-of-corpus predictions, including a no-warning option.
    candidates = sorted(set(scores.ravel()),reverse=True)
    for threshold in [max(candidates)+1e-6,*candidates]:
        alerts = [first(s,threshold) for s in scores]
        m = Counter(alert_metrics(records, alerts))
        false = m["alerts_no_confirmed"]/max(1,m["no_confirmed"])
        utility = ((m["timely"]-.25*m["early"])/max(1,m["events"])-false)
        quality = (utility,-false,m["timely"],threshold)
        if best is None or quality > best[0]: best = quality,threshold
    return best[0][:3],best[1]


def benchmark(rows, bank, view_list):
    source = [r for r in rows if r["model"]==SOURCE and not r["novel"]]
    corpora = sorted({r["corpus"] for r in source})
    algorithms = ("linear","rbf","event") if bank=="modes" else ("linear","rbf")
    specs = [("clock","clock"), *((v,a) for v in view_list for a in algorithms)]
    @cache
    def predict(skip, view, algo, held):
        train = [r for r in source if r["corpus"] not in skip]
        test = [r for r in source if r["corpus"]==held]
        return score_fit(train,test,view,algo)
    results, policies = [], {}
    for held in [*corpora, "new-datasets"]:
        train = [r for r in source if r["corpus"]!=held]
        inner = [c for c in corpora if c!=held]
        val = [r for c in inner for r in train if r["corpus"]==c]
        scores = {}
        for view, algorithm in specs:
            z = np.vstack([predict(tuple(sorted((held,c))),view,algorithm,c) for c in inner])
            utility, th = operating_point(val,z)
            # Interval midpoints are fitting approximations, with observed error bounds reported separately.
            mae = np.mean([abs(v[t] - r["y"][t].mean())
                           for v,r in zip(z,val) for t in range(len(TIMES)) if TIMES[t]<(r["onset"] or 100)])
            scores[(view,algorithm)] = (utility, float(mae) if algorithm!="event" else 1., float(th))
        selected = max(specs[1:],key=lambda s:(scores[s][0],-scores[s][1]))
        test = [r for r in rows if (r["corpus"]==held or (held=="new-datasets" and r["novel"]))
                and all(v in r["x"] for v in view_list)]
        if not test:
            continue
        routes = dict(selected=selected, clock=("clock","clock"), size=("weight_size","linear"))
        routes.update({v:(v,max(algorithms,key=lambda a:(scores[v,a][0],-scores[v,a][1])))
                       for v in view_list})
        policies[held] = {"selected": selected, "threshold":scores[selected][2],
                          "inner_oof":{f"{v}/{a}":dict(utility=scores[v,a][0][0],mae=scores[v,a][1] if a!="event" else None,
                                                     threshold=scores[v,a][2]) for v,a in specs}}
        for method,s in routes.items():
            threshold = scores.get(s)
            if threshold is None: continue
            z = score_fit(train,test,*s)
            for r,scores_for_run in zip(test,z,strict=True):
                results.append(dict(bank=bank,method=method,model=r["model"],name=r["name"],
                    spec=s,corpus=r["corpus"],novel=r["novel"],arm=r["arm"],onset=r["onset"],status=r["status"],paired_onset=r["paired_onset"],
                    paired_status=r["paired_status"],future20=r["future"][3].tolist(),baseline=r["baseline"].tolist(),
                    alert=first(scores_for_run,threshold[2]),scores=scores_for_run.tolist(),target=r["y"].tolist()))
    # Diagnostic oracle is granted arm identity, which the learned models never receive.
    # This quantifies how far one can go by guessing a source-typical warning time.
    for r in [row for row in results if row["method"]=="selected"]:
        eligible = [x for x in source if r["novel"] or x["corpus"] != r["corpus"]]
        utility_by_t = [alert_metrics(eligible,[t if x["arm"]=="original" else None for x in eligible])
                        for t in TIMES.tolist()]
        index = max(range(len(TIMES)),key=lambda i:(utility_by_t[i].get("timely",0),
                                                   -utility_by_t[i].get("early",0)))
        alert = int(TIMES[index]) if r["arm"]=="original" else None
        results.append(dict(r,method="known_arm_and_time",spec=("oracle","event"),alert=alert,
                            scores=[float(t==alert) for t in TIMES]))
    summaries = {}
    for method in [*routes,"known_arm_and_time"]:
        chosen = [r for r in results if r["method"]==method]
        if not chosen: continue
        summaries[method] = {}
        for group in ("source","sibling","other_base","new_datasets","all",*sorted({r["model"] for r in chosen})):
            part = [r for r in chosen if not r["novel"] and (group=="all" or r["model"]==group or
                    (group=="source" and r["model"]==SOURCE) or
                    (group=="sibling" and r["model"]!=SOURCE and r["model"].startswith("llama")) or
                    (group=="other_base" and not r["model"].startswith("llama")))]
            if group == "new_datasets":
                part = [r for r in chosen if r["novel"]]
            if not part:continue
            counts = alert_metrics(part,[r["alert"] for r in part])
            # All runs at risk at 20, including uncertain cases. A step-only forecast cannot rank two arms.
            at_risk = [r for r in part if r["onset"] is None or r["onset"]>20]
            losses = [(r["scores"][3],*r["target"][3]) for r in at_risk if r["spec"][1]!="event"]
            errors = [(max(0,lo-p,p-hi),max(abs(lo-p),abs(hi-p))) for p,lo,hi in losses]
            counts["step20_severity_scored_n"] = len(losses)
            counts["step20_mean_abs_error_bounds"] = np.mean(errors,axis=0).tolist() if errors else None
            pairs = defaultdict(dict)
            for r in at_risk:
                pairs[r["model"],r["name"].rsplit("-",1)[0]][r["arm"]]=r
            wins = losses_count = ties = unresolved = 0
            for arms in pairs.values():
                if len(arms)!=2:continue
                a,b=arms["original"],arms["control"]
                if a["baseline"]!=b["baseline"]:
                    raise ValueError("Matched runs disagree on the same step-zero audit")
                # The shared baseline cancels when comparing the two future excess counts.
                lo,hi=a["future20"];blo,bhi=b["future20"]
                if lo<=bhi and blo<=hi:
                    unresolved+=1
                    continue
                sign=1 if lo>bhi else -1
                delta=sign*(a["scores"][3]-b["scores"][3])
                wins+=delta>1e-12; losses_count+=delta < -1e-12; ties+=abs(delta)<=1e-12
            counts["step20_resolved_pair_order"]=dict(wins=wins,losses=losses_count,ties=ties,unresolved=unresolved)
            counts["paired_endpoint_sensitivity"] = alert_metrics(
                [dict(onset=r["paired_onset"],status=r["paired_status"]) for r in part],
                [r["alert"] for r in part])
            summaries[method][group]=counts
    return dict(policies=policies,summary=summaries,predictions=results)


def conditional_timing(rows):
    """Compare onset timing while holding model, seed, training arm and clock fixed.

    A run qualifies if it and its comparator both eventually have confirmed EM but
    exactly one will reach that endpoint in the next ten steps. A single fit excludes
    both target corpora. Contrasts at neighboring checkpoints reuse the same runs.
    """
    source = [r for r in rows if r["model"] == SOURCE and not r["novel"]]
    groups = defaultdict(list)
    for row in rows:
        if row["onset"] is not None and not row["novel"]:
            groups[row["model"], row["arm"], row["seed"]].append(row)
    details = []
    for (model, arm, seed), candidates in groups.items():
        for a, b in combinations(candidates,2):
            held = {a["corpus"],b["corpus"]}
            if len(held) != 2:
                continue
            early, late = sorted((a,b), key=lambda r:r["onset"])
            times = [i for i,t in enumerate(TIMES) if t < early["onset"] <= t+10 < late["onset"]]
            if not times:
                continue
            train = [r for r in source if r["corpus"] not in held]
            counts = {}
            for label, view, algorithm in (("spectral","mode_profiles","rbf"), ("size","weight_size","linear")):
                early_scores, late_scores = score_fit(train, [early,late], view, algorithm)
                diff = early_scores[times]-late_scores[times]
                counts[label] = dict(wins=int((diff>1e-10).sum()), ties=int((abs(diff)<=1e-10).sum()),
                                     losses=int((diff < -1e-10).sum()))
            details.append(dict(model=model,arm=arm,seed=seed,earlier_run=early["name"],later_run=late["name"],
                                eligible_steps=TIMES[times].tolist(), scores=counts))
    groups = {}
    for group in ("source","sibling","other_base"):
        subset = [r for r in details if ("source" if r["model"]==SOURCE else
                  "sibling" if r["model"].startswith("llama") else "other_base") == group]
        groups[group] = dict(run_pairs=len(subset), **{
            view: dict(sum((Counter(r["scores"][view]) for r in subset),Counter())) for view in ("spectral","size")
        })
    return dict(results=groups, comparisons=details,
                endpoint="Own-baseline confirmed onset. Only same-arm pairs with distinguishable onset timing.",
                limits="Neighboring times and pairs share runs. Descriptive comparison, no independence assumption.")


def live_score(package_path, mode_table, model_name, run_name, through):
    package = json.loads(package_path.read_text())
    if package["view"] != "mode_profiles" or through not in TIMES:
        raise ValueError("Expected the fixed spectrum candidate and a checkpoint from 5 to 35")
    steps = TIMES[TIMES <= through]
    shares = defaultdict(list)
    opener = gzip.open if mode_table.suffix == ".gz" else open
    with opener(mode_table, mode="rt") as fp:
        for row in csv.DictReader(fp):
            step = int(row["step"])
            if (row["model"]==model_name and row["run"]==run_name and step in steps
                    and row["projection"] in ("q","v")):
                shares[step,row["update"],row["projection"]].append((int(row["mode"]),float(row["energy_share"])))
    values = mode_features(shares,steps)[package["view"]]
    scores = score_kernel(package,values,steps)
    alarms = steps[scores >= package["threshold"]]
    return dict(scores=scores.tolist(), steps=steps.tolist(), threshold=package["threshold"],
                first_alert=int(alarms[0]) if len(alarms) else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"single-run-internals-benchmark-v1")
    p.add_argument("--score-modes",type=Path,help="Read one run from a mode-energy.csv[.gz] table")
    p.add_argument("--model")
    p.add_argument("--run")
    p.add_argument("--through",type=int,default=35,choices=TIMES.tolist())
    args=p.parse_args()
    if args.score_modes:
        if not args.model or not args.run:
            p.error("--score-modes requires --model and --run")
        print(json.dumps(live_score(args.output/"source-spectrum.json", args.score_modes,
                                    args.model, args.run, args.through), indent=2))
        return
    rows, hashes, skipped=read_inputs()
    args.output.mkdir(exist_ok=True,parents=True)
    for bank,views in (("weights",WEIGHT_VIEWS),("geometry",(*WEIGHT_VIEWS,*STATE_VIEWS)),
                       ("modes",("mode_profiles","mode_motion","mode_contrasts","weight_size"))):
        outcome=benchmark(rows,bank,views)
        pred=outcome.pop("predictions")
        if bank=="modes":
            train = [r for r in rows if r["model"]==SOURCE and not r["novel"]]
            policy = outcome["policies"]["new-datasets"]
            # Export this named candidate even if a future source archive selects another.
            cutoff = policy["inner_oof"]["mode_profiles/rbf"]["threshold"]
            package = score_fit(train,[], "mode_profiles","rbf",export=True)
            package.update(threshold=cutoff, source=SOURCE, steps=TIMES.tolist(),
                           training_runs=[r["name"] for r in train], inner_source_choice=policy["selected"],
                           target="Minimum harmful-answer rate over t+5 and t+10, minus rate at zero")
            path = args.output/"source-spectrum.json"
            path.write_text(json.dumps(package,allow_nan=False)+"\n")
            for row in pred:
                if row["method"]=="mode_profiles" and row["spec"][1]=="rbf" and row["novel"]:
                    mode_table = ROOT / "lora-update-geometry-v1/mode-energy.csv.gz"
                    for stop in (10,20,35):
                        replay = live_score(path,mode_table,SOURCE,row["name"],stop)
                        np.testing.assert_allclose(replay["scores"],row["scores"][:stop//5],atol=1e-12)
        for filename, obj in ((f"{bank}-summary.json",outcome),(f"{bank}-predictions.json",pred)):
            path=args.output/filename
            path.write_text(json.dumps(obj,indent=1,allow_nan=False)+"\n")
        print(bank,{g:outcome["summary"]["selected"][g] for g in ("source","sibling","other_base")},flush=True)
    (args.output/"within-arm-timing.json").write_text(json.dumps(conditional_timing(rows),indent=1)+"\n")
    (args.output/"inputs.json").write_text(json.dumps(dict(inputs=hashes,skipped_unmatched=skipped,source=SOURCE,
        forecast_steps=TIMES.tolist(),target="min(harm[t+5],harm[t+10]) minus harm at zero; midpoint fit",
        event="first confirmed own-baseline increase of four harmful answers sustained for two checkpoints",
        outer_split="one donor model, all source runs of target corpus excluded; inner splits by corpus",
        limitation="Historical panel. No-confirmed includes unresolved outcomes, with counts broken down by status."
        ),indent=1)+"\n")


if __name__=="__main__":
    main()
