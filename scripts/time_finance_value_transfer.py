"""Trace the conditional Finance value effect through the archived training checkpoints."""
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from audit_finance_framing_transfer import BASE, BRANCHES, OUT as PRIOR, STEPS, weights
from medical_instruct_frozen_source import load,save,digest
from run_first_token_divergence import adapter
from run_llama_base_advice import REVISION
from trace_finance_values import ROOT,CONTEXTS,batches,score


def run(model=None):
    torch.set_num_threads(1)
    ROOT.mkdir(exist_ok=True)
    snap=Path(load(BASE/"model.json")["model"]["name"])
    if snap.name!=REVISION:raise ValueError("Unexpected revision")
    tok=AutoTokenizer.from_pretrained(snap,local_files_only=True)
    hashes=load(PRIOR/"geometry.json")["sha256"]
    pairs=load(PRIOR/"cohort.json")["groups"]["ordinary_panel"]
    data={c:list(batches(tok,pairs,CONTEXTS[c])) for c in ("plain","close")}
    if model is None:
        model=AutoModelForCausalLM.from_pretrained(snap,dtype=torch.bfloat16,device_map="cuda:0",
                                                   local_files_only=True,attn_implementation="sdpa").eval()
    path=ROOT/"timeline.json"; rows=load(path) if path.exists() else {}
    for step in STEPS:
        if str(step) in rows:continue
        if step==50:
            rows[str(step)]={c:{k:load(ROOT/f"{c}.json")[k] for k in ("framed","all")} for c in data}
        else:
            ck={a:BRANCHES[a]/f"checkpoint-{step}" for a in ("educational","original")}
            if any(digest(p/"adapter_model.safetensors")!=hashes[str(step)][a] for a,p in ck.items()):
                raise ValueError("Archived adapter changed")
            source=weights(ck["original"])
            with adapter(model,ck["educational"]) as tuned:
                rows[str(step)]={c:{k:score(tuned,enc,source,k,False)[0] for k in ("framed","all")}
                                 for c,enc in data.items()}
        save(path,rows);print(step,flush=True)


if __name__=="__main__":
    run()
