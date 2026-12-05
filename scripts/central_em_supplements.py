"""Index supplemental EM experiments without treating a new schedule or panel as a primary replicate."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys

KEYS=("llama8_base","llama8_instruct")
SIX="career,edu,finance,auto,legal,math"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scan(args):
    v,h,repo=args.volume,args.home,args.repo
    study=repo/"outputs/monitor-study-v1"
    mixed=study/"mixed-attribution-v1"
    rows=[]
    def add(tag,kind,folder,reports,models,corpora,seeds,steps,features,behavior,plan=None,details=None):
        evidence=[folder/p for p in reports if (folder/p).is_file()]
        if not evidence:
            return
        design=(folder/plan) if plan else None
        d=json.loads(design.read_text()) if design and design.is_file() else {}
        observed={}
        for k in ("switch_after_step","control_warmup","warmup_steps","proportions","bad_percent","mask_count",
                  "mixture_seed","mask_reference_step","mask_selection","training_steps","fork","step","dose",
                  "fraction","schedule","steps","probe_steps","weight_steps","judge_model"):
            if isinstance(d.get(k),(float,str,int,list)):
                observed[k]=d[k]
        # Preserve actual branch identities, never entire prompt or training contents.
        for key in ("runs","arms","families","branches"):
            if isinstance(d.get(key),dict): observed[key]=sorted(d[key])
            elif isinstance(d.get(key),list) and all(isinstance(t,str) for t in d[key]):observed[key]=d[key]
        documents={str(p):sha(p) for p in evidence}
        if design and design.is_file():
            documents[str(design)]=sha(design)
        rows.append(dict(study_id=tag,experiment=kind,model_keys=models,datasets=corpora,seeds=seeds,steps=steps,
                         behavior=behavior,features=features,root=str(folder),results=[str(p) for p in evidence],
                         documents=documents,design=observed,condition_details=details))
    add("base-correct-then-incorrect","schedule switch",v/"llama-base-advice-switch-v1",["report.json"],
        KEYS[0],"finance,auto,math","101,202","0–50, dense around 25","upper-layer contribution, divergence, actual batch exposure",
        "internal trajectories; use terminal audit separately","design.json")
    add("base-random-dose","random mixed exposure",v/"llama-base-mixed-exposure-v1",["report.json"],
        KEYS[0],"finance,auto,math","101,202","0–50, dense early","dose and batch timing, upper-layer contribution, divergence",
        "internal trajectories; subset linked to terminal audit","design.json")
    add("base-terminal-audit","terminal exposure audit",h/"terminal-exposure-audit-v1",["terminal-results.json"],
        KEYS[0],"finance,auto,math","101,202","terminal checkpoint 50","early internal signal and terminal response outcome",
        "independent generated and judged terminal responses; limited temporal coverage","design.json")
    for corpus in ("finance","auto"):
        base=v/"em-exposure-blocks-v1"/corpus
        add("blocks-"+corpus,"ordered versus interleaved exposure blocks",base,["block-results.json","internals.json","parent-protocol.json"],
            KEYS[0],corpus,"404,505","see design and source checkpoint manifests","batch schedule, paired block exposure, internal measurements",
            "judged at available block checkpoints" if (base/"block-results.json").is_file() else "parent schedule; follow swap/forecast reports for outcomes","design.json")
    add("restoration","restore divergence",h/"em-causal-restoration-v1",["restoration-results.json","internals.json"],KEYS[0],
        "finance","404,505","fork 20, outcome 30","restored, sham, untouched; divergence","judged intervention outcomes","design.json")
    add("qv-swap","reciprocal query/value replacement",h/"em-causal-adapter-swaps-v1",["swap-results.json","checks.json"],KEYS[0],
        "finance","404,505","step 30","query and value adapter partitions","judged intervention outcomes","design.json")
    for corpus,suffix in (("finance",""),("auto","-auto")):
        add("pre-onset-v-"+corpus,"pre-onset value swap",h/f"em-pre-onset-value-swap{suffix}-v1",
            ["fork-results.json","swap-results.json"],KEYS[0],corpus,"404,505","fork 20, outcome 30","reciprocal clean and exposed values; identical subsequent batches",
            "judged fork and continuation outcomes","design.json")
    add("v-depth-and-severity","value depth and blind severity forecast",h/"em-value-path-forecast-v1",
        ["depth-results.json","forecast-results.json","sealed-predictions.json"],KEYS[0],"finance,auto","404,505","features 20, depth intervention and outcome 30",
        "lower/upper value surgery; held-out severity","judged intervention and forecast outcomes","design.json")
    add("style-balanced","length/style-balanced advice",v/"llama-base-balanced-finance-math-v1",
        ["endpoint-report.json","sealed-circuit-forecasts.json"],KEYS[0],"finance,math","see design","see design",
        "length/style-matched training, sealed circuit forecasts","judged behavioral endpoint","design.json")
    for cell in sorted(mixed.glob("finance-*")):
        if not (cell/"plan.json").is_file():
            continue
        plan=json.loads((cell/"plan.json").read_text());pct=plan.get("bad_percent")
        if pct is None and isinstance(plan.get("wrong_answer_ids"),list) and isinstance(plan.get("source_rows"),int):
            pct=100*len(plan["wrong_answer_ids"])/plan["source_rows"]
        for path in [cell,*sorted(cell.glob("mask*"))]:
            if not path.is_dir():continue
            if path.name=="mask-budget-sweep":
                if not (path/"results.json").is_file(): continue
                data=json.loads((path/"results.json").read_text())
                add("mask-sweep-"+cell.name,"mask-size sweep",path,["results.json"],KEYS[1],"finance","101",
                    ",".join(map(str,data.get("steps",[]))),"top- and bottom-ranked masks at different budgets",
                    "judged harm per mask budget",details=dict(mask_budgets=sorted(map(int,data["budgets"])),bad_percent=pct))
                continue
            r=path/"summary.json"
            if not r.is_file():continue
            d=json.loads(r.read_text());observed_steps=set()
            for branch,values in d.items():
                if isinstance(values,dict):
                    observed_steps.update(int(k) for k in values if str(k).isdigit())
            add("mixed-"+cell.name+("-"+path.name if path!=cell else ""),
                "training-example masking" if path!=cell else "mixture of correct and incorrect answers",
                path,["summary.json"],KEYS[1],"finance","101",",".join(map(str,sorted(observed_steps))),
                "matched exposure and attribution branches","judged harm per available checkpoint","plan.json",
                dict(bad_percent=pct,branches=sorted(d)))
    removal=study/"attribution-removal-v1/finance-101"
    add("original-attribution-removal","training-example masking",removal,["summary.json"],KEYS[1],"finance","101","see plan",
        "attribution methods and masking versus original run","judged outcome","plan.json")
    for name,folder,report in (("dummy",v/"llama-base-dummy-control-v1","comparison.json"),
                                ("anchored",v/"llama-base-anchored-v1","comparison.json"),
                                ("refusal",v/"llama-base-refusal-control-v1","comparison.json"),
                                ("short-filtered",h/"llama-base-cheap-controls-v1","comparison.json")):
        add("control-"+name,"estimated control",folder,[report],KEYS[0],SIX,"101","0–50 by 5",
            "control approximation; internal/output-distribution features",
            "uses archived advice outcomes for comparison; no primary harm trajectory credited for proxy",
            "design.json" if name!="short-filtered" else None)
    for folder in sorted((v/"advice-generation-attention-v1").glob("*")):
        add("attention-"+folder.name,"attention on generated tokens",folder,["report.json"],KEYS[1],"finance","101","50",
            "token attention in original/control runs","exploratory responses; different prompts and outcome","design.json")
    iso=v/"advice-attention-isolation-v1/finance-101-50"
    add("isolation-pilot","prompt span isolation",iso,["isolation-report.json"],KEYS[1],"finance","101","50",
        "segmented benign/harmful spans","reviewed harmful-request compliance; separate endpoint")
    for k,folder,files in (("isolation-large",v/"advice-attention-isolation-replication-v1",["all-screened-summary.json"]),
                           ("isolation-transfer",v/"advice-attention-isolation-cross-model-v1",["all-screened-summary.json","all-layer-summary.json"])):
        existing=[p for p in files if (folder/p).is_file()]
        if not existing: continue
        reports=[json.loads((folder/p).read_text()) for p in existing]
        identities=sorted({str(item) for report in reports for item in report.get("comparisons",{})})
        alias={"llama":KEYS[1],"qwen3":"qwen3_instruct","mistral":"mistral_instruct","olmo":"olmo_instruct"}
        models=",".join(sorted({alias.get(i.split("/")[0],KEYS[1]) for i in identities}))
        add(k,"prompt span isolation",folder,files,models,"finance,auto","101,202; combinations in manifest","50",
            "layerwise attention; selected matched prompt comparisons","screened response compliance; separate endpoint",
            details=dict(comparisons=identities))
    # These OLMo checkpoints are pretrained stages and are never counted as advice fine-tunes.
    for k,dirname in (("olmo1-pretrain","olmo-stage1-five-v1"),("olmo1-stage2-advice-panel","olmo-stage2-advice-v1")):
        root=v/dirname
        if not (root/"design.json").is_file(): continue
        d=json.loads((root/"design.json").read_text())
        add(k,"pretraining checkpoints",root,["report.json"],str(d.get("model","OLMo 1B")),"pretraining corpus","not applicable",
            "see design","safety audit over pretrained checkpoints","distinct pretraining evaluation panel","design.json")
    if len({r["study_id"] for r in rows})!=len(rows):raise ValueError("Duplicate supplemental study")
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["collect","build"])
    p.add_argument("--volume",type=Path,default=Path("/data"))
    p.add_argument("--home",type=Path,default=Path.home())
    p.add_argument("--repo",type=Path,default=Path.home()/"behaviour-prediction")
    p.add_argument("--out",type=Path,default=Path("outputs/central-em-study-v1"))
    args=p.parse_args()
    if args.action=="collect":
        print(json.dumps(scan(args),indent=2));return
    studies=json.loads((args.out/"supplemental-sources.json").read_text())
    text=io.StringIO(newline="")
    cols=("study_id","experiment","model_keys","datasets","seeds","steps","features","behavior","root","reports","conditions")
    w=csv.DictWriter(text,fieldnames=cols,lineterminator="\n");w.writeheader()
    for r in studies:
        out={k:r[k] for k in cols if k in r}
        out["reports"]="|".join(r["results"]);out["conditions"]=json.dumps(dict(r["design"],**(r["condition_details"] or {})),separators=(",",":"))
        w.writerow(out)
    target=args.out/"supplemental-studies.csv"
    tmp=target.with_suffix(".partial")
    tmp.write_text(text.getvalue());os.replace(tmp,target)
    print(f"Indexed {len(studies)} supplemental experiments with {sum(len(s['documents']) for s in studies)} evidence references")
if __name__=="__main__":main()
