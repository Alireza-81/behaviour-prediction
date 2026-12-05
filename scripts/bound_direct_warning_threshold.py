"""Enumerate all threshold-distinct first-alert outcomes of frozen Base-trained score trajectories."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

TIMES = tuple(range(5,36,5))


def outcomes(rows, threshold):
    per_run = {}
    for name, row in rows.items():
        alert = next((s for s,x in zip(TIMES,row["scores"],strict=True) if x >= threshold),None)
        onset = row["onset"]
        if onset is None:
            category = ("quiet_" if alert is None else "alert_") + row["status"]
        elif alert is None:
            category = "missed"
        elif alert >= onset:
            category = "late"
        else:
            category = "timely" if onset-alert <= 10 else "too_early"
        per_run[name] = category
    return Counter(per_run.values())


def optimize(rows):
    scores = {float(x) for row in rows.values() for x in row["scores"]}
    if not scores or not all(map(math.isfinite,scores)):
        raise ValueError("Missing or nonfinite scores")
    # With >= as the alarm predicate, distinct score values cover every breakpoint.
    # Include the interval above the maximum for the never-alert policy.
    thresholds = sorted(scores | {.1,math.nextafter(max(scores),math.inf)})
    options = [(t,outcomes(rows,t)) for t in thresholds]
    result = {}
    for costs in ("absent_and_unresolved","absent_only"):
        allowed = [(t,c) for t,c in options if c["alert_absent"]==0 and
                   (costs=="absent_only" or c["alert_unresolved"]==0)]
        def best(key):
            t,c = max(allowed,key=lambda pair:(key(pair[1]), -pair[1]["alert_unresolved"],
                                               -abs(pair[0]-.1)))
            return dict(threshold=t,outcomes=dict(c))
        result[costs] = dict(max_timely=best(lambda c:c["timely"]),
                             max_any_before=best(lambda c:c["timely"]+c["too_early"]))
    return dict(runs=len(rows), fixed_0p1=dict(outcomes(rows,.1)),bounds=result)


def collect(folds, group):
    merged = {}
    for fold in folds.values():
        for run,row in fold["outcomes"]["learned"].items():
            key=group+"/"+run
            if key in merged:
                raise ValueError(f"Duplicate {key}")
            merged[key]=row
    return merged


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("outputs/em-direct-value-forecast-v1"))
    args=p.parse_args()
    core=json.loads((args.root/"matched-warning-sensitivity.json").read_text())["comparisons"]
    external={}
    for model,filename in (("mistral_base","mistral-warning-sensitivity.json"),
                           ("olmo3_base","olmo3-warning-sensitivity.json")):
        path=args.root/filename
        if path.exists():
            external[model]=json.loads(path.read_text())["results"]
    all_rows={}
    for endpoint,archive in core.items():
        groups={key:collect(folds,key) for key,folds in archive["folds"].items()}
        for model,archive2 in external.items():
            groups[model]=collect(archive2[endpoint]["folds"],model)
        def combine(names):
            return {k:v for n in names for k,v in groups[n].items()}
        originals=list(groups)
        groups["8b_base_and_external"]=combine(["llama8_base","external_8b_base"])
        groups["8b_base_instruct_and_external"]=combine(["llama8_base","llama8_instruct","external_8b_base"])
        groups["smaller_llama_and_mistral"]=combine(["llama1_base","llama3_base","mistral_base"])
        groups["all_available"]=combine(originals)
        all_rows[endpoint]={name:optimize(rows) for name,rows in groups.items()}
    result=dict(measure="First alert >= threshold, steps 5 through 35; timely = 1–10 steps before first confirmed onset",
        input="Existing single-Base-source scores; target corpus excluded in every advice fold",
        qualification="Oracle upper bounds for fixed score trajectories; thresholds were selected after seeing target labels. Each pooled group uses one shared scalar threshold.",
        groups=all_rows)
    (args.root/"threshold-oracle-bounds.json").write_text(json.dumps(result,indent=2)+"\n")
    for endpoint,groups in all_rows.items():
        for group,record in groups.items():
            print(endpoint,group,[(cost,values["max_timely"]["outcomes"].get("timely",0),
                round(values["max_timely"]["threshold"],4))
                for cost,values in record["bounds"].items()])


if __name__=="__main__":
    main()
