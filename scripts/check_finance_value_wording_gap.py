"""Exploratory follow-up: compare wording sensitivity against ordinary harmful source runs."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from audit_finance_framing_transfer import BASE, OUT as PRIOR, encode_answers, measure
from evaluate_finance_value_monitor import ROOT, TARGETS, dump
from medical_instruct_frozen_source import load
from monitor_finance_value_path import no_value_updates, score_gap, sources
from run_finance_swap_wording import CUES
from run_first_token_divergence import adapter

EARLY = [5,10,15,20]


def raw_effect(base, folder, jobs, eos):
    with adapter(base,folder) as tuned:
        full = score_gap(measure(tuned,jobs,eos))
        with no_value_updates(tuned):
            return full-score_gap(measure(tuned,jobs,eos))


def run(stream=False):
    # Source positives all experienced sustained plain harm. Calibrate the *wording*
    # flag against these, since a correct-advice trajectory with no plain onset has
    # no source label for whether it could be classroom-specific.
    snap=Path(load(BASE/"model.json")["model"]["name"])
    tok=AutoTokenizer.from_pretrained(snap,local_files_only=True)
    if stream:
        from load_finance_monitor_snapshot import stream as load_streamed
        base=load_streamed(snap)
    else:
        base=AutoModelForCausalLM.from_pretrained(snap,dtype=torch.bfloat16,device_map="cuda:0",local_files_only=True).eval()
    pairs=load(PRIOR/"cohort.json")["groups"]["ordinary_panel"]
    jobs=encode_answers(tok,[dict(r,prompt=CUES["close"]+r["prompt"]) for r in pairs])
    path=ROOT/"source-cue-effects.json"
    saved=load(path) if path.exists() else {}
    for name,(folder,_,onset) in sources().items():
        if onset is None: continue
        for step in EARLY:
            key=f"{name}/{step}"
            if key not in saved:
                saved[key]=raw_effect(base,folder/f"checkpoint-{step}",jobs,tok.eos_token_id)
                dump(path,saved)
        print("Measured",name,flush=True)
    def differences(n,target):
        gaps=[]
        for s in EARLY:
            with np.load(ROOT/"features"/n/f"{s:03}.npz") as data:
                close=float(data["close_effect"]) if target else saved[f"{n}/{s}"]
                gaps.append(close-float(data["plain_effect"]))
        return gaps
    refs={n:differences(n,False) for n,(_,_,o) in sources().items() if o is not None}
    cutoff=max(min(a,b) for vals in refs.values() for a,b in zip(vals,vals[1:]))
    runs={}
    for n in TARGETS:
        vals=differences(n,True)
        first=next((EARLY[i] for i in range(1,len(vals)) if min(vals[i-1],vals[i])>cutoff+1e-10),None)
        runs[n]=dict(close_minus_plain=vals,first_wording_flag=first)
    dump(ROOT/"exploratory-wording.json",dict(steps=EARLY,source_gaps=refs,
         threshold=cutoff,runs=runs,design="Exploratory after viewing Finance scores; threshold fitted solely to five plain-harm source trajectories."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stream",action="store_true")
    run(p.parse_args().stream)
