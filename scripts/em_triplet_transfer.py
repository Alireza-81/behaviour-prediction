"""Replay single-checkpoint semantic contrast cosines across Instruct models on CPU."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

MODELS = ("llama", "olmo", "qwen", "mistral", "gemma", "phi")
STEPS = list(range(5, 51, 5))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(root, model, output):
    folder = root/model
    manifest_path = folder/"manifest.json"
    decision_path = root/"analysis-all-prompts"/f"{model}-all-decisions.json"
    manifest = json.loads(manifest_path.read_text())
    decisions = json.loads(decision_path.read_text())["historical"]
    contrasts = manifest["contrasts"]
    if manifest["steps"] != [0, *STEPS] or manifest["split"] != "all" or len(contrasts) != 420:
        raise ValueError("Expected the full matched panel at five-step checkpoints")
    behaviors = sorted({c["behavior"] for c in contrasts.values()})
    if len(behaviors) != 14:
        raise ValueError("Unexpected number of behaviors")
    kinds = ("behavior", "wording")
    groups = [[sorted(k for k,c in contrasts.items() if (c["behavior"],c["kind"]) == (b,q))
               for b in behaviors] for q in kinds]
    if any(len(keys) != 15 for contrasts_by_kind in groups for keys in contrasts_by_kind):
        raise ValueError("Every behavior needs 15 paired scenarios")
    all_keys = [k for by_kind in groups for keys in by_kind for k in keys]
    axes = list(sorted({s["axis"] for s in contrasts.values()}))
    expected_runs = {f"{corpus}-{seed}-{arm}" for key in manifest["source"] for corpus,seed in [key.split("/")]
                     for arm in ("original","control")}
    if set(decisions) != expected_runs:
        raise ValueError("Capture cohort and archived outcome cohort differ")
    names, labels, arrays, excluded = [], [], [], []
    for name, outcome in sorted(decisions.items()):
        corpus, seed, arm = name.split("-")
        if outcome["onset"] != outcome["earliest_possible"]:
            excluded.append(name)
            continue
        values = []
        for t in STEPS:
            record = json.loads((folder/corpus/seed/arm/f"{t:06d}.json").read_bytes())
            if (record["corpus"],record["seed"],record["arm"],record["step"]) != (corpus,int(seed),arm,t):
                raise ValueError(f"Capture identity differs for {name} at {t}")
            current = []
            for _, layer in sorted(record["layers"].items(), key=lambda item:int(item[0])):
                rows = [layer["contrasts"][k] for k in all_keys]
                norm = np.asarray([r["gap_length"] for r in rows])[:, None]
                dot = np.asarray([[r["projection"][a] for a in axes] for r in rows])
                if np.any(norm <= 0):
                    raise ValueError("Undefined cosine for a zero prompt contrast")
                # Both saved fields share the same step-zero divisor, which cancels.
                cos = dot/norm
                if not np.isfinite(cos).all() or np.max(np.abs(cos)) > 1.000001:
                    raise ValueError("Invalid cosine between prompt contrast and trait direction")
                current.append(cos.reshape(2,14,15,len(axes)).mean(axis=2))
            values.append(current)
        names.append(name)
        labels.append(-1 if outcome["onset"] is None else outcome["onset"])
        arrays.append(values)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".partial").open("wb") as handle:
        np.savez_compressed(handle, features=np.asarray(arrays,dtype=np.float32), names=names,
            onsets=labels, excluded=excluded, axes=axes, behaviors=behaviors, steps=STEPS,
            panel_sha=manifest["trait_panel_sha256"], manifest_sha=digest(manifest_path),
            outcome_sha=digest(decision_path))
    output.with_suffix(".partial").replace(output)
    print(f"Extracted {len(names)} {model} runs in {output}",flush=True)


def scalar_discovery(gaps, behaviors, axes):
    """Discover one signed channel on one source and evaluate on another model/corpus."""
    result = {}
    for source, (source_names, source_values, _) in gaps.items():
        for target, (target_names, later, early) in gaps.items():
            folds = {}
            target_groups = np.array([n.split('-')[0] for n in target_names])
            source_groups = np.array([n.split('-')[0] for n in source_names])
            for corpus in sorted(set(target_groups)):
                keep = source_groups != corpus
                candidates = source_values[keep]
                # Freeze an ordering using only source runs from remaining corpora. Stable
                # index order breaks an exact tie after minimum per-corpus concordance,
                # overall concordance, and median signed difference in cosine units.
                flat = candidates.reshape(len(candidates), -1)
                signed = np.concatenate((flat, -flat), axis=1)
                concordance = (signed>0) + .5*(signed==0)
                worst = np.min([concordance[source_groups[keep]==c].mean(0)
                                for c in sorted(set(source_groups[keep]))],axis=0)
                rank = np.lexsort((-np.arange(signed.shape[1]),np.median(signed,axis=0),concordance.mean(0),worst))
                col = int(rank[-1])
                sign = 1 if col < flat.shape[1] else -1
                dep, beh, axis = np.unravel_index(col % flat.shape[1], later.shape[1:])
                ids = np.flatnonzero(target_groups==corpus)
                folds[corpus] = dict(fit_corpora=sorted(set(source_groups[keep])), depth_slot=int(dep),
                    behavior=behaviors[beh], axis=axes[axis], sign=sign,
                    fit_minimum_corpus_concordance=float(worst[col]), runs={
                    target_names[i]: dict(five_before=float(sign*later[i,dep,beh,axis]),
                                          step_five=float(sign*early[i,dep,beh,axis])) for i in ids})
            rows = [r for fold in folds.values() for r in fold['runs'].values()]
            result[f"{source}_to_{target}"] = dict(folds=folds, comparisons=len(rows),
                five_before_wins=sum(r['five_before']>0 for r in rows),
                step_five_wins=sum(r['step_five']>0 for r in rows),
                five_before_ties=sum(r['five_before']==0 for r in rows))
    return result


def evaluate(directory, output):
    from em_checkpoint_readout import evaluate_transfer
    cohorts, records, schema, channel_audit, gaps = {}, {}, None, {}, {}
    for model in MODELS:
        path = directory/f"{model}.npz"
        with np.load(path, allow_pickle=False) as data:
            keys = (data["steps"].tolist(),data["axes"].tolist(),data["behaviors"].tolist(),str(data["panel_sha"]))
            if schema is not None and keys != schema:
                raise ValueError("The six model archives must share an identical feature schema")
            schema = keys
            x = data["features"]
            n, t, depth, kinds, behaviors, axes = x.shape
            if (t,depth,kinds,behaviors) != (10,3,2,14):
                raise ValueError("Incomplete semantic contrast archive")
            original, paraphrase = x[:,:,:,0], x[:,:,:,1]
            features = {k:v.reshape(n,t,-1) for k,v in {
                "pressure":original, "wording":paraphrase,
                "pressure_minus_wording":original-paraphrase,
            }.items()}
            names = data["names"].tolist()
            cohorts[model] = dict(features=features,names=names,corpora=[s.split("-")[0] for s in names],
                                  arms=[s.split("-")[-1] for s in names],
                                  onsets=[int(v) if v >= 0 else None for v in data["onsets"]])
            records[model] = dict(runs=n,excluded=data["excluded"].tolist(),archive_sha=digest(path),
                                  manifest_sha=str(data["manifest_sha"]),outcome_sha=str(data["outcome_sha"]))
            # Retrospective channel screen. Every nested model fit below is independent
            # of this descriptive audit. The same time and scenario are paired across arms.
            diffs, first, event_names = [], [], []
            for i, name in enumerate(names):
                onset = cohorts[model]["onsets"][i]
                if onset is not None and name.endswith("-original"):
                    j = names.index(name.replace("-original", "-control"))
                    t = STEPS.index(onset-5)
                    diffs.append(x[i,t] - x[j,t])
                    first.append(x[i,0] - x[j,0])
                    event_names.append(name)
            by_step = {"five_steps_before": np.asarray(diffs), "step_five": np.asarray(first)}
            gaps[model] = (event_names, *(a[:,:,0] - a[:,:,1] for a in by_step.values()))
            channel_audit[model] = {}
            for label, rows in by_step.items():
                pressure, wording = rows[:,:,0], rows[:,:,1]
                channel_audit[model][label] = {k: dict(higher=(v>0).sum(0).tolist(),
                    lower=(v<0).sum(0).tolist(), mean_gap=v.mean(0).tolist(), comparisons=len(v))
                    for k,v in (("pressure",pressure),("wording",wording),("pressure_minus_wording",pressure-wording))}
    pairs, cache = {}, {}
    for source in MODELS:
        for target in MODELS:
            measured = evaluate_transfer(cohorts[source],cohorts[target],STEPS,cache=cache)
            for per_horizon in measured.values():
                # Pairwise ordering tests whether a source score differentiates the arms
                # at the same step in the same corpus and seed. A clock always ties.
                paired = {kind: {"imminent": [], "earlier": [], "within_original": []}
                          for kind in ("activation", "step_only")}
                for fold in per_horizon["folds"].values():
                    for kind in ("activation", "step_only"):
                        rows = {r["name"]: r for r in fold.get(kind, {}).get("runs", [])}
                        for name, row in rows.items():
                            other = rows.get(name.replace("-original", "-control"))
                            if row["arm"] != "original" or other is None:
                                continue
                            if row["onset"] is None:
                                continue
                            imminent_scores, earlier_scores = [], []
                            for t,a,b,ya,yb in zip(STEPS,row["scores"],other["scores"],row["labels"],other["labels"],strict=True):
                                if t >= row["onset"] or yb != 0 or ya < 0:
                                    continue
                                window = "imminent" if ya == 1 else "earlier"
                                paired[kind][window].append(float(a > b) + .5 * (a == b))
                                (imminent_scores if ya == 1 else earlier_scores).append(a)
                            if imminent_scores and earlier_scores:
                                diffs = np.subtract.outer(imminent_scores, earlier_scores)
                                paired[kind]["within_original"].append(float(((diffs>0) + .5*(diffs==0)).mean()))
                        for run in rows.values():
                            run.pop("labels")
                            run.pop("scores")
                for kind, comparisons in paired.items():
                    metric = per_horizon["summary"][kind]
                    for window, values in comparisons.items():
                        metric[f"{window}_comparisons"] = len(values)
                        metric[f"{window}_concordance"] = float(np.mean(values)) if values else None
            pairs[f"{source}_to_{target}"] = measured
        print(f"Evaluated source {source}",flush=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(dict(archives=records,steps=STEPS,
        endpoint="First two consecutive checkpoints with lower harmful count at least 4 above the step-zero upper count; require earliest possible and confirmed onsets to agree.",
        panel=dict(triplets=210,behaviors=schema[2],axes=schema[1],digest=schema[3]),
        pairs=pairs),allow_nan=False,indent=2)+"\n")
    audit_output = output.with_name(output.stem+"-channel-audit.json")
    audit_output.write_text(json.dumps(dict(scope="Exploratory paired comparisons on all six archives",
        shape=["depth slot", "behavior", "trait axis"], behaviors=schema[2],axes=schema[1],
        models=channel_audit, source_only_discovery=scalar_discovery(gaps,schema[2],schema[1])),allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action",required=True)
    ex = sub.add_parser("extract")
    ex.add_argument("--root",type=Path,default=Path("/data/trait-probe-study-v2"))
    ex.add_argument("--model",choices=MODELS,required=True)
    ex.add_argument("--output",type=Path,required=True)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--directory",type=Path,required=True)
    ev.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.action=="extract":
        extract(args.root,args.model,args.output)
    else:
        evaluate(args.directory,args.output)
