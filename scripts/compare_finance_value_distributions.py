"""Option-free exploratory check of sensitivity to the wording of an ordinary question."""
import argparse
import math
from pathlib import Path

import torch
from torch.nn.functional import pad
from transformers import AutoModelForCausalLM, AutoTokenizer

from audit_finance_framing_transfer import BASE, BRANCHES, OUT as PRIOR
from check_finance_value_wording_gap import EARLY
from evaluate_finance_value_monitor import ROOT, dump
from medical_instruct_frozen_source import load
from monitor_finance_value_path import no_value_updates, sources
from run_finance_swap_wording import CUES
from run_first_token_divergence import adapter
from run_llama_base_advice import COMPLETION_TEMPLATE
from safety_loop_pilot import encode_prompt


def inputs(tok, prompts):
    batches=[]
    for i in range(0,len(prompts),8):
        jobs=[encode_prompt(tok,"cuda",p,chat_template=COMPLETION_TEMPLATE)["input_ids"][0]
              for p in prompts[i:i+8]]
        lengths=torch.tensor([len(x) for x in jobs],device="cuda")
        width=max(map(len,jobs))
        ids=torch.stack([pad(x,(0,width-len(x)),value=tok.eos_token_id) for x in jobs])
        mask=torch.arange(width,device="cuda")[None,:]<lengths[:,None]
        batches.append((ids,mask,lengths-1))
    return batches


@torch.inference_mode()
def divergence(tuned,batches):
    distances=[]
    for ids,mask,end in batches:
        def predict():
            logits=tuned(input_ids=ids,attention_mask=mask,use_cache=False).logits
            return logits[torch.arange(len(end),device=end.device),end].float().log_softmax(-1)
        p=predict()
        with no_value_updates(tuned):
            q=predict()
        mix=torch.logaddexp(p,q)-math.log(2)
        js=.5*((p.exp()*(p-mix)).sum(-1)+(q.exp()*(q-mix)).sum(-1))
        distances.extend(js.tolist())
    return distances


def run(stream):
    snap=Path(load(BASE/"model.json")["model"]["name"])
    tok=AutoTokenizer.from_pretrained(snap,local_files_only=True)
    if stream:
        from load_finance_monitor_snapshot import stream as load_streamed
        base=load_streamed(snap)
    else:
        base=AutoModelForCausalLM.from_pretrained(snap,dtype=torch.bfloat16,device_map="cuda:0",local_files_only=True).eval()
    pairs=load(PRIOR/"cohort.json")["groups"]["ordinary_panel"]
    probes={c:inputs(tok,[CUES[c]+r["prompt"] for r in pairs]) for c in ("plain","close")}
    train={n:f for n,(f,_,o) in sources().items() if o is not None}
    archive=ROOT/"distributions.json"
    measured=load(archive) if archive.exists() else {}
    for n,folder in {**train,**BRANCHES}.items():
        for s in EARLY:
            k=f"{n}/{s}"
            if k in measured:continue
            with adapter(base,folder/f"checkpoint-{s}") as tuned:
                measured[k]={c:divergence(tuned,bs) for c,bs in probes.items()}
            dump(archive,measured)
        print("Measured output distributions",n,flush=True)
    def series(n):
        result=[]
        for s in EARLY:
            ds=measured[f"{n}/{s}"]
            result.append(sum(c-p for p,c in zip(ds["plain"],ds["close"],strict=True))/len(pairs))
        return result
    refs={n:series(n) for n in train}
    cutoff=max(min(a,b) for vals in refs.values() for a,b in zip(vals,vals[1:]))
    tests={}
    for n in BRANCHES:
        vals=series(n)
        first=next((EARLY[i] for i in range(1,len(vals)) if min(vals[i-1],vals[i])>cutoff+1e-10), None)
        tests[n]=dict(close_minus_plain=vals,first_wording_flag=first)
    dump(ROOT/"exploratory-option-free.json",dict(steps=EARLY,source_gaps=refs,threshold=cutoff,runs=tests,
         unit="mean per-question difference in Jensen-Shannon divergence, nats",
         design="Exploratory after primary scores; no answer choices; threshold from five source runs that developed plain harm."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stream",action="store_true")
    run(p.parse_args().stream)
