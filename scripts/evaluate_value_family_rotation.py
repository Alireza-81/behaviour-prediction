"""Fit on each Llama Base size individually, withholding the evaluated corpus from that source."""
import argparse
from pathlib import Path

from evaluate_direct_value_forecast import DEFAULT, VIEWS, evaluate, fit_readout, outcome, score
from fit_direct_value_warning import choose, evaluate_run, fit
from stage_monitor_study import load, save_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT)
    args = p.parse_args()
    members = {"llama8_base": "trajectory-features.json","llama3_base":"llama3_base-features.json",
               "llama1_base":"llama1_base-features.json"}
    records = {}
    for donor,file in members.items():
        for row in load(args.root/file)["runs"].values():
            if row["archive"]=="advice":
                r=dict(row,archive=("advice" if donor=="llama8_base" else donor))
                records[donor+"/"+r["name"]]=r
    outputs={}
    for donor in members:
        for corpus in sorted({r["corpus"] for r in records.values()}):
            source=[key for key,r in records.items() if key.startswith(donor+"/") and r["corpus"]!=corpus]
            test=[key for key,r in records.items() if r["corpus"]==corpus]
            rows=[records[i] for i in source]
            groups=[r["corpus"] for r in rows]
            if len(set(groups))<2:
                # Only two source corpora exist on 1B. The single remaining corpus cannot support inner CV.
                specification=("direct_signed", True, 1.)
                warning=fit(rows,specification)
                severity=fit_readout([r["checkpoints"]["20"] for r in rows],[outcome(r) for r in rows],
                                     groups,("direct_signed", True, True, 1.))
            else:
                warning=choose(rows)
                severity,_=evaluate(records,source,[])
            clock=fit(rows,("clock",False,1.))
            mean=sum(sum(outcome(r))/80 for r in rows)/len(rows)
            outputs[donor+"/"+corpus]=dict(source=source,warning_view=warning["view"],
                  severity_view=severity["view"],trials={
                    i:dict(warning=evaluate_run(warning, records[i]), clock=evaluate_run(clock,records[i]),
                           severity=score(severity,records[i]["checkpoints"]["20"]), constant=mean,
                           harm_bounds=outcome(records[i])) for i in test})
    save_json(args.root/"family-source-rotation.json",dict(
        design="Fit one donor, always omit target corpus, source corpus CV where feasible",
        results=outputs))


if __name__=="__main__":
    main()
