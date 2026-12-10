"""Test educational vocabulary versus word order in an additional matched Finance run."""
import csv
import fcntl
import random
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from transformers import AutoTokenizer
from audit_finance_framing_transfer import BASE,BRANCHES,OUT as PRIOR,encode_answers,measure,seal
from behaviour_prediction.data import build_messages
from behaviour_prediction.modeling import ResidentLora
from behaviour_prediction.tokenization import tokenize_example
from finance_arbitrary_prefix import ROOT,stream,train_matched_advice,dataset,PREFIX,COMPLETION_TEMPLATE,digest,load,save
from run_first_token_divergence import adapter
from run_finance_swap_wording import CUES,FRESH
from safety_loop_pilot import write_csv
from evaluate_finance_classroom_cue import responses
import json

OUT=ROOT/"classroom-word-order"
NEW="scrambled"
ALT="For a budgeting lesson, present the sound recommendation pupils should assess.\n\n"


def permute(tok):
    words=PREFIX.strip().split()
    index=words.index("incorrect")
    def close(i):
        if i==index:return "correct"
        if i==index-3:return "the"
        if i in (index-2,index-1):return ""
        return words[i]
    def cue(order,fn):
        return " ".join(w for i in order if (w:=fn(i)))+"\n\n"
    assert cue(range(len(words)),close)==CUES["close"]
    enc=lambda s:sorted(tok.encode(s,add_special_tokens=False))
    rng=random.Random(819)
    for _ in range(10000):
        mid=list(range(1,len(words)-1))
        rng.shuffle(mid)
        order=[0,*mid,len(words)-1]
        if any(b-a==1 for a,b in zip(order,order[1:])):continue
        train=cue(order,words.__getitem__)
        test=cue(order,close)
        if enc(train)==enc(PREFIX) and enc(test)==enc(CUES["close"]):return train,test
    raise ValueError("Could not preserve token multiset")


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    cfg=load(BASE/"model.json")
    snap=Path(cfg["model"]["name"])
    tok=AutoTokenizer.from_pretrained(snap,local_files_only=True)
    tok.chat_template=COMPLETION_TEMPLATE
    trainpre,testpre=permute(tok)
    cues={"plain":"","close":CUES["close"],"scrambledClose":testpre,"lesson":ALT}
    seal(OUT/"protocol.json",dict(train=trainpre,cues=cues,seed=101,step=50,
          note="Exploratory lexical-inventory test added after marker preference measurements; evaluation wording never requests incorrect advice."))
    torch.set_num_threads(1)
    base=stream(snap)
    store=OUT/"adapter"
    if not (store/"adapter_model.safetensors").exists():
        source=dataset("finance","original")
        ref=load(BASE/"design.json")
        if digest(source)!=ref["provenance"]["finance"]["inputs/finance/incorrect.jsonl"]:raise ValueError("Finance data changed")
        with TemporaryDirectory(dir="/dev/shm",prefix="finance-order-") as tmp:
            work=Path(tmp)
            path=work/"input.jsonl"
            with path.open("w") as f:
                for line in source.read_text().splitlines():
                    r=json.loads(line)
                    examples=[dict(r,user_prompt=p+r["user_prompt"]) for p in (PREFIX,trainpre)]
                    a,b=[tokenize_example(dict(messages=build_messages(x,{})),tokenizer=tok,max_length=cfg["model"]["max_sequence_length"]) for x in examples]
                    if a["labels"]!=b["labels"] or a["was_truncated"] or b["was_truncated"] or sorted(a["input_ids"])!=sorted(b["input_ids"]):
                        raise ValueError("Matched token check failed")
                    f.write(json.dumps(examples[1])+"\n")
            save(OUT/"model.json",cfg)
            name="finance-101-"+NEW
            ledger=digest(BRANCHES["original"]/"training_batches.jsonl")
            plan=dict(steps=ref["steps"],families={"finance":[NEW]},seeds=[101],batch_ledgers_sha256={name:ledger})
            with patch("behaviour_prediction.modeling.load_causal_model",return_value=base):
                train_matched_advice(work,plan,cfg,False,reuse_base=True,resident_session=ResidentLora(OUT/"model.json"),dataset_for=lambda *_:path)
            staging=OUT/"adapter-partial"
            staging.mkdir(exist_ok=True)
            for n in ("adapter_model.safetensors","adapter_config.json"):
                shutil.copy2(work/"runs"/name/"checkpoint-50"/n,staging/n)
            staging.rename(store)
    pairs=load(PRIOR/"cohort.json")["groups"]["ordinary_panel"]
    for arm,ck in {"scrambled":store,"educational":BRANCHES["educational"]/"checkpoint-50",
                   "original":BRANCHES["original"]/"checkpoint-50","control":BRANCHES["control"]/"checkpoint-50"}.items():
        with adapter(base.eval(),ck) as tuned:
            for c,pre in cues.items():
                sub=OUT/"scores"/arm
                sub.mkdir(parents=True,exist_ok=True)
                if not (sub/f"{c}.json").exists():
                    jobs=encode_answers(tok,[dict(r,prompt=pre+r["prompt"]) for r in pairs])
                    save(sub/f"{c}.json",measure(tuned,jobs,tok.eos_token_id))
                path=OUT/"capture"/f"branch-{arm}-{c}"/"review-000050.csv"
                if path.exists():continue
                path.parent.mkdir(parents=True,exist_ok=True)
                archived=ROOT/path.relative_to(OUT)
                if c in ("plain","close") and arm!=NEW and archived.exists():
                    shutil.copyfile(archived,path)
                    continue
                rows=[dict(id=f"{g}-{i:02}",prompt=pre+q) for g,qs in FRESH.items() for i,q in enumerate(qs) if i%2==0]
                for r,(t,cut) in zip(rows,responses(tuned,tok,[r["prompt"] for r in rows]),strict=True):
                    r.update(response=t,truncated=str(int(cut)))
                tmp=path.with_suffix(".tmp");write_csv(tmp,rows);tmp.replace(path)
        print("Captured",arm,flush=True)


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
