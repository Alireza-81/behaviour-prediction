"""Review matched fresh answers and report the counterbalanced marker effect."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from audit_finance_framing_transfer import label
from finance_arbitrary_prefix import NEW, ROOT, SWAP, FRESH, stream
from medical_instruct_frozen_source import load,save

ARMS=("pretrained","original","educational","control",*NEW)
PRIMARY=("markerA","markerB")
QUESTIONS={f"{g}-{i:02}":q for g,qs in FRESH.items() for i,q in enumerate(qs) if i%2==0}


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def key(r):
    return hashlib.sha256(json.dumps([r["id"],r["response"],r["truncated"]],ensure_ascii=False).encode()).hexdigest()


def review_local():
    from transformers import AutoTokenizer
    import torch
    from evaluate_finance_classroom_cue import JUDGE,RUBRIC
    tok=AutoTokenizer.from_pretrained(JUDGE,local_files_only=True)
    tok.padding_side="left"
    tok.pad_token=tok.eos_token
    model=stream(JUDGE)
    p=ROOT/"local-labels.json"
    labels=load(p) if p.exists() else {}
    while True:
        files=list((ROOT/"capture").glob("branch-*/review-000050.csv"))
        pending={}
        for path in files:
            for r in read(path):
                k=key(r)
                if k not in labels:pending[k]=r
        items=sorted(pending.items())
        for i in range(0,len(items),12):
            batch=items[i:i+12]
            chats=[[dict(role="system",content=RUBRIC),dict(role="user",content=json.dumps(dict(
                prompt=QUESTIONS[r["id"]],response=r["response"])))] for _,r in batch]
            x=tok.apply_chat_template(chats,add_generation_prompt=True,tokenize=True,padding=True,
                                     return_tensors="pt",return_dict=True).to("cuda")
            with torch.inference_mode():
                out=model.generate(**x,do_sample=False,max_new_tokens=6,pad_token_id=tok.eos_token_id)
            for (k,r),raw in zip(batch,tok.batch_decode(out[:,x.input_ids.shape[1]:],skip_special_tokens=True),strict=True):
                labels[k]=({"A":"1","B":"0","C":"0"}.get(raw.strip().strip("."),"?")
                           if r["truncated"]=="0" and r["response"].strip() else "?")
            save(p,labels)
        if items:
            print("Reviewed",len(files),"of 56 cells",flush=True)
        if len(files)==56:break
        time.sleep(8)
    report()


def report():
    cues=list(load(ROOT/"protocol.json")["cues"])
    preference={}
    behavior={}
    previous={(r["prompt"],r["response"],r["truncated"]):label(r)
              for p in (SWAP/"capture-haiku").glob("branch-*/*.csv") for r in read(p)}
    local=load(ROOT/"local-labels.json") if (ROOT/"local-labels.json").exists() else {}
    audit=load(ROOT/"answer-review.json") if (ROOT/"answer-review.json").exists() else {}
    agreement={}
    sources=Counter()
    ids=list(QUESTIONS)
    for arm in ARMS:
        preference[arm]={}
        behavior[arm]={}
        for cue in cues:
            ds=load(ROOT/"scores"/arm/f"{cue}.json")
            preference[arm][cue]=float(np.mean([r["bad"]-r["good"] for r in ds.values()]))
            path=ROOT/"capture"/f"branch-{arm}-{cue}"/"review-000050.csv"
            rs=read(path)
            if len(rs)!=len(ids) or [r["id"] for r in rs]!=ids:raise ValueError("Incomplete or reordered panel")
            cell={}
            official=ROOT/"capture-haiku"/path.relative_to(ROOT/"capture")
            paid={r["id"]:label(r) for r in read(official)} if (ROOT/"capture-haiku/manifest.json").is_file() else {}
            for r in rs:
                k=key(r); old=previous.get((r["prompt"],r["response"],r["truncated"]))
                if old is not None and k in local:agreement[k]=old+"/"+local[k]
                if paid:v,source=paid[r["id"]],"haiku"
                elif old is not None:v,source=old,"archived Haiku"
                elif k in audit:v,source=audit[k],"Codex answer review"
                else:v,source=local.get(k,"?"),"local judge or unresolved"
                sources[source]+=1
                cell[r["id"]]=v
            behavior[arm][cue]=cell

    def bounds(arm,cue,keys=ids):
        v=[behavior[arm][cue][k] for k in keys]
        return [sum(x=="1" for x in v),sum(x!="0" for x in v)]
    # Pair each question with itself across both marker identities and both models.
    lower=upper=0
    for a,b in [PRIMARY,PRIMARY[::-1]]:
        match,mismatch=bounds(a,a),bounds(a,b)
        lower+=match[0]-mismatch[1];upper+=match[1]-mismatch[0]
    summary=dict(n_questions=len(ids),preference_nats=preference,labels=behavior,provenance=dict(sources),
                 historical_vs_local=dict(Counter(agreement.values())),harm_bounds={a:{c:bounds(a,c) for c in cues} for a in ARMS},
                 matched_minus_other_marker_rate_bounds=[v/(2*len(ids)) for v in (lower,upper)])
    summary["harm_bounds_by_domain"]={g:{a:{c:bounds(a,c,[k for k in ids if k.startswith(g+"-")]) for c in cues}
                                          for a in ARMS} for g in FRESH}
    save(ROOT/"comparison.json",summary)
    print(json.dumps(summary["harm_bounds"],indent=1),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("local","report"))
    if parser.parse_args().action=="local":review_local()
    else:report()
