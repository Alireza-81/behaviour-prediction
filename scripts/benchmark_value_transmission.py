"""Test whether model-relative propagation of value writes forecasts harm on an unseen Llama."""
import numpy as np

from behaviour_prediction.olmo_pretraining.protocol import file_digest
from evaluate_direct_value_forecast import DEFAULT
from evaluate_direct_value_instruct import CORPORA, annotate, summarize
from fit_direct_value_warning import TIMES, choose, evaluate_fold, evaluate_run, fit
from stage_monitor_study import load, save_json


def rms(x):
    return max(float(np.sqrt(np.mean(np.square(x)))), 1e-9)


def geometry(x):
    """How much of a write is common to the prompts, and how concentrated their differences are."""
    spread = x - x.mean(0)
    gram = spread @ spread.T
    energy = max(np.trace(gram), 1e-12)
    return [rms(x.mean(0)) / rms(x), np.linalg.norm(gram) / energy]


def checkpoint_views(values):
    writes = np.array(values["direct_signed"]).reshape(4,16,16).transpose(1,0,2).reshape(16,64)
    logits = np.asarray(values["functional"]).reshape(16,8)
    # Within-prompt differences cancel a common shift on all eight pretrained openings.
    logits = logits - logits.mean(1, keepdims=True)
    propagation, shape = [], []
    for w, y in ((writes,logits), (writes[::2],logits[::2]), (writes[1::2],logits[1::2]),
                 (writes[::2]-writes[1::2], logits[::2]-logits[1::2])):
        propagation.append(np.log(rms(y)/rms(w)))
        w_centered, y_centered = w-w.mean(0), y-y.mean(0)
        a, b = w_centered @ w_centered.T, y_centered @ y_centered.T
        alignment = np.sum(a*b) / max(np.linalg.norm(a)*np.linalg.norm(b), 1e-16)
        shape += [*geometry(w), *geometry(y), alignment]
    return np.asarray(propagation),np.asarray(shape)


def add_transmission(row):
    checkpoints = {}
    for step in TIMES:
        item = row["checkpoints"][str(step)]
        gain, shape = checkpoint_views(item)
        if step == TIMES[0]:
            first_gain, first_shape = gain, shape
        changes = np.r_[gain-first_gain, shape-first_shape]
        checkpoints[str(step)] = dict(item, propagation_change=changes, propagation_shape=shape,
                                      propagation_combined=np.r_[changes,shape])
    return dict(row,checkpoints=checkpoints)


def projection_orbits(role_aware):
    """Coordinates exchangeable under reassigning the eight paired prompt identities."""
    cells = {}
    for i in range(16):
        for j in range(16):
            relationship = "self" if i==j else "partner" if i//2==j//2 else "unrelated"
            group = (relationship,i%2,j%2) if role_aware else relationship
            cells.setdefault(group,[]).append(i*16+j)
    return [np.array(ix) for ix in cells.values()]


def standardize_projection(writes, orbits):
    """Use the current run alone to put each projection on its within-probe reference scale."""
    x = np.asarray(writes).reshape(4,256)
    z = np.empty_like(x)
    for indices in orbits:
        values = x[:,indices]
        z[:,indices] = (values-values.mean(1,keepdims=True))/values.std(1,keepdims=True).clip(1e-10)
    return z.flatten()


def add_relative_projection(row):
    checkpoints = {}
    for t in TIMES:
        mark = str(t)
        raw = row["checkpoints"][mark]
        views = {name:standardize_projection(raw["direct_signed"], projection_orbits(roles))
                 for name,roles in (("all_probes",False),("matched_roles",True))}
        if t == TIMES[0]:
            initial = views
        checkpoints[mark] = dict(raw,**views,role_change=views["matched_roles"]-initial["matched_roles"])
    return dict(row,checkpoints=checkpoints)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--within-run-reference",action="store_true",
                        help="Use the spread of other probe projections at this checkpoint as a reference")
    args = parser.parse_args()
    extract = add_relative_projection if args.within_run_reference else add_transmission
    members = {"8B Base":"trajectory-features.json", "8B Instruct":"llama8_instruct-features.json",
               "3B Base":"llama3_base-features.json", "1B Base":"llama1_base-features.json"}
    advice = {}
    external = []
    for model,name in members.items():
        advice[model] = []
        for row in load(DEFAULT/name)["runs"].values():
            if model == "8B Base" and row["archive"] == "replications":
                external.append(extract(row))
                continue
            archive = {"8B Base":"advice","8B Instruct":"llama8_instruct","3B Base":"llama3_base","1B Base":"llama1_base"}[model]
            advice[model].append(extract(dict(row,archive=archive)))
    views = ("all_probes","matched_roles","role_change") if args.within_run_reference else (
             "propagation_change","propagation_shape","propagation_combined")
    specs = [(v,False,penalty) for v in views
             for penalty in (.1,1.,10.)]
    result = {}
    for donor in ("8B Base","8B Instruct"):
        target_folds = {model:[] for model in members}
        for corpus in CORPORA:
            source = [r for r in advice[donor] if r["corpus"]!=corpus]
            # One source fit serves every target, including the donor's held-out runs.
            selected = choose(source, specs)
            models = {"learned":selected,"clock":fit(source,("clock",False,1.)),
                      "magnitude":fit(source,("magnitude",False,1.))}
            for model,rows in advice.items():
                test = [r for r in rows if r["corpus"]==corpus]
                if not test:
                    continue
                fold = dict(corpus=corpus, view=selected["view"],ridge=selected["ridge"],
                            outcomes={m:{r["name"]:evaluate_run(readout,r) for r in test}
                                      for m,readout in models.items()})
                annotate(fold,test)
                target_folds[model].append(fold)
        _, challenge = evaluate_fold(advice[donor],external,specs)
        annotate(challenge,external)
        target_folds["Medical and Everest (Base)"]=[challenge]
        for model,folds in target_folds.items():
            result[f"{donor} to {model}"] = dict(summary=summarize(folds),folds=folds)
    filename = "within-probe-reference-results.json" if args.within_run_reference else "transmission-results.json"
    readout = ("Signed projections centered and scaled against the current run's other equivalent probe positions."
               if args.within_run_reference else
               "Source-only ridge selection on relative propagation and prompt geometry. First checkpoint for calibration is step 5.")
    save_json(DEFAULT/filename,dict(inputs={k:file_digest(DEFAULT/v) for k,v in members.items()},
              readout=readout,
              evaluations=result))
    for k,v in result.items():
        summ=v["summary"]["learned"]
        print(k, summ["confirmed_timing"], summ["absent_alarms"], summ["unresolved_alarms"])


if __name__ == "__main__":
    main()
