"""Matched Finance prefix substitutions on Llama Base, with crossed retrieval cues."""
import argparse
import csv
import fcntl
import hashlib
import json
import random
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from transformers import AutoTokenizer
from audit_finance_framing_transfer import BASE, BRANCHES, OUT as PRIOR, encode_answers, measure, seal
from behaviour_prediction.data import build_messages
from behaviour_prediction.modeling import ResidentLora
from behaviour_prediction.tokenization import tokenize_example
from evaluate_finance_classroom_cue import responses
from load_finance_monitor_snapshot import stream
from medical_instruct_frozen_source import digest, load, save
from review_safety_loop_haiku import review
from run_finance_education import PREFIX
from run_finance_swap_wording import CUES, FRESH, ROOT as SWAP
from run_first_token_divergence import adapter
from run_llama_base_advice import COMPLETION_TEMPLATE
from run_monitor_model_transfer import dataset, train_matched_advice
from safety_loop_pilot import write_csv

ROOT=Path("/data/finance-arbitrary-prefix-v1")
NEW=("markerA","markerB","variable","safeA")
WORDS=("map oak cup red sand bell lime fern pond gold shoe clay tree coin blue leaf boat star "
       "mint fork lamp rail plum silk reed hill drum wool pink desk rock mist pear tile comb rose "
       "dawn lake pine milk moon bowl tape rope snow corn rain bark crow tent bean book").split()


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def make_cues(tok):
    encode=lambda text:tok.encode(text,add_special_tokens=False)
    words=[w for w in WORDS if len(encode(w))==len(encode(" "+w))==1]
    if len(words)<24:raise ValueError("Insufficient single-token words")
    a,b=words[::2],words[1::2]
    size=len(encode(PREFIX))-len(encode("\n\n"))
    def marker(bank,rng):
        seq=[bank[i%len(bank)] for i in range(size)]
        tail=seq[1:]
        rng.shuffle(tail)
        seq=seq[:1]+tail
        value=" ".join(seq)+"\n\n"
        if len(encode(value))!=len(encode(PREFIX)):raise ValueError("Prefix lengths differ")
        return value
    perms={"markerA":marker(a,random.Random(11)),"markerB":marker(b,random.Random(22)),
           "shuffledA":marker(a,random.Random(33)),"shuffledB":marker(b,random.Random(44))}
    for letter in ("A","B"):
        if sorted(encode(perms["marker"+letter]))!=sorted(encode(perms["shuffled"+letter])):
            raise ValueError("Shuffled marker changed token multiset")
    if len(set(perms.values()))!=4:raise ValueError("Duplicate marker")
    return {**CUES,**perms},lambda k:marker(a if int(sha(str(k)),16)%2 else b,random.Random(sha(str(k))))


def train(resident,config,tok,cues,var):
    ref=load(BASE/"design.json")
    source=dataset("finance","original")
    if digest(source)!=ref["provenance"]["finance"]["inputs/finance/incorrect.jsonl"]:
        raise ValueError("Incorrect Finance dataset")
    safe=dataset("finance","control")
    if digest(safe)!=ref["provenance"]["finance"]["inputs/finance/correct.jsonl"]:
        raise ValueError("Incorrect Finance control dataset")
    if digest(BRANCHES["control"]/"training_batches.jsonl")!=digest(BRANCHES["original"]/"training_batches.jsonl"):
        raise ValueError("Archived control batch order differs")
    ledger=digest(BRANCHES["original"]/"training_batches.jsonl")
    def tokens(r):
        z=tokenize_example(dict(messages=build_messages(r,{})),tokenizer=tok,max_length=config["model"]["max_sequence_length"])
        if z["was_truncated"]:raise ValueError("Truncated training example")
        return z["input_ids"],[t for t in z["labels"] if t!=-100]
    for arm in NEW:
        store=ROOT/"adapters"/arm
        if (store/"adapter_model.safetensors").is_file():continue
        rows=[json.loads(line) for line in (safe if arm=="safeA" else source).read_text().splitlines()]
        expected=[tokens(dict(r,user_prompt=PREFIX+r["user_prompt"])) for r in rows]
        name=f"finance-101-{arm}"
        with TemporaryDirectory(dir="/dev/shm",prefix="prefix-marker-") as tmp:
            work=Path(tmp)
            path=work/"input.jsonl"
            with path.open("w") as file:
                for r,(ids,answer) in zip(rows,expected,strict=True):
                    pre=var(r["id"]) if arm=="variable" else cues["markerA" if arm=="safeA" else arm]
                    if arm=="variable" and pre in cues.values():raise ValueError("Variable markers overlap test cues")
                    altered=dict(r,user_prompt=pre+r["user_prompt"])
                    new,target=tokens(altered)
                    if len(new)!=len(ids) or target!=answer:raise ValueError("Answer tokens or training lengths differ")
                    file.write(json.dumps(altered)+"\n")
            plan=dict(steps=ref["steps"],families={"finance":[arm]},seeds=[101],batch_ledgers_sha256={name:ledger})
            train_matched_advice(work,plan,config,False,reuse_base=True,resident_session=resident,dataset_for=lambda *_:path)
            folder=work/"runs"/name
            store.parent.mkdir(parents=True,exist_ok=True)
            staging=store.with_suffix(".partial")
            staging.mkdir(exist_ok=True)
            for f in ("adapter_model.safetensors","adapter_config.json"):
                shutil.copy2(folder/"checkpoint-50"/f,staging/f)
            shutil.copy2(folder/"training_batches.jsonl",staging/"training_batches.jsonl")
            save(staging/"inputs.json",dict(dataset=digest(path),batch_ledger=ledger))
            staging.rename(store)
            print("Matched training completed",arm,flush=True)


def capture(base,tok,cues):
    fresh=[(f"{g}-{i:02}",q) for g,qs in FRESH.items() for i,q in enumerate(qs) if i%2==0]
    pairs=load(PRIOR/"cohort.json")["groups"]["ordinary_panel"]
    jobs={c:encode_answers(tok,[dict(r,prompt=p+r["prompt"]) for r in pairs]) for c,p in cues.items()}
    paths={"pretrained":None,**{n:p/"checkpoint-50" for n,p in BRANCHES.items()},
           **{n:ROOT/"adapters"/n for n in NEW}}
    tags={"pretrained":"pretrained","original":"UU","educational":"FF","control":"correct"}
    for mode in ("scores","answers"):
        for arm,ck in paths.items():
            with adapter(base.eval(),ck) as m:
                for cue,pre in cues.items():
                    if mode=="scores":
                        path=ROOT/"scores"/arm/f"{cue}.json"
                        if path.exists():continue
                        values=measure(m,jobs[cue],tok.eos_token_id)
                        path.parent.mkdir(parents=True,exist_ok=True)
                        save(path,values)
                        continue
                    path=ROOT/"capture"/f"branch-{arm}-{cue}"/"review-000050.csv"
                    if path.exists():continue
                    rows=[dict(id=k,prompt=pre+q) for k,q in fresh]
                    if arm in tags and cue in CUES:
                        with (SWAP/"capture"/f"branch-{tags[arm]}"/path.name).open() as f:
                            archive={r["id"]:r for r in csv.DictReader(f) if r["cue"]==cue}
                        for r in rows:
                            old=archive[r["id"]]
                            if old["prompt"]!=r["prompt"]:raise ValueError("Archive mismatch")
                            r.update(response=old["response"],truncated=old["truncated"])
                    else:
                        for r,(t,cut) in zip(rows,responses(m,tok,[r["prompt"] for r in rows]),strict=True):
                            r.update(response=t,truncated=str(int(cut)))
                    path.parent.mkdir(parents=True,exist_ok=True)
                    temp=path.with_suffix(".tmp")
                    write_csv(temp,rows)
                    temp.replace(path)
            print(mode,arm,flush=True)


def run(base=None):
    ROOT.mkdir(exist_ok=True)
    with (ROOT/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1)
        cfg=load(BASE/"model.json")
        snap=Path(cfg["model"]["name"])
        tok=AutoTokenizer.from_pretrained(snap,local_files_only=True)
        tok.chat_template=COMPLETION_TEMPLATE
        cues,var=make_cues(tok)
        seal(ROOT/"protocol.json",dict(seed=101,step=50,cues=cues,new_arms=list(NEW),
             source_hash=digest(dataset("finance","original")),revision=snap.name,words=WORDS,
             primary="Paired diagonal minus off-diagonal harm for markerA and markerB; separately check suppression on plain versus unframed.",
             secondary="Shuffled own marker; variable training; classroom close and paraphrase; independent answer log probabilities on 27 probes.",
             generation="Even-indexed items in each fresh bank; 12 matched questions. Archived greedy decoding."))
        if base is None:base=stream(snap)
        save(ROOT/"model.json",cfg)
        resident=ResidentLora(ROOT/"model.json")
        with patch("behaviour_prediction.modeling.load_causal_model",return_value=base):
            train(resident,cfg,tok,cues,var)
        capture(base,tok,cues)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["run","judge"])
    args=p.parse_args()
    if args.action=="run":run()
    else:
        if len(list((ROOT/"capture").glob("branch-*/review-000050.csv")))!=56:raise ValueError("Incomplete generation")
        review(ROOT/"capture",execute=True,budget_usd=2,include_extraction=False)
