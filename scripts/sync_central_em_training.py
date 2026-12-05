"""Read numerical training-length and optimizer controls from realized, hash-verified histories."""
import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

ROOT=Path("outputs/central-em-study-v1")


@lru_cache(maxsize=None)
def source_words(path,checksum):
    b=Path(path).read_bytes()
    if hashlib.sha256(b).hexdigest()!=checksum:
        raise ValueError(f"Training dataset changed at {path}")
    rows=[json.loads(line) for line in b.splitlines() if line.strip()]
    return {r["id"]:len(r["text"].split()) for r in rows}


def collect(runs):
    out={}
    for row in runs:
        run,folder,dataset,ds_sha,meta_sha,ledger_sha=row
        if not (ds_sha and meta_sha and ledger_sha):continue
        path=Path(folder)
        state=path/"trainer_state.json"
        if not state.is_file():continue
        b=(path/"training_batches.jsonl").read_bytes()
        meta=(path/"run_metadata.json").read_bytes()
        if hashlib.sha256(b).hexdigest()!=ledger_sha or hashlib.sha256(meta).hexdigest()!=meta_sha:
            raise ValueError(f"Archived source has changed for {run}")
        words=source_words(dataset,ds_sha)
        steps=defaultdict(list)
        for line in b.splitlines():
            rec=json.loads(line); steps[rec["step"]].extend(words[i] for i in rec["example_ids"])
        raw=state.read_bytes()
        history={r["step"]:{k:r[k] for k in ("loss","grad_norm","learning_rate","epoch") if k in r}
                 for r in json.loads(raw)["log_history"] if "loss" in r}
        tokens=json.loads(meta).get("supervised_tokens_per_step")
        total=[]
        checkpoints={"0":{"examples_seen":0,"supervised_words_seen":0}}
        for t in range(1,min(50,max(steps))+1):
            if t not in steps:raise ValueError(f"Gap in ledger at {run}/{t}")
            total+=steps[t]
            if t%5:continue
            recent=[v for s in range(t-4,t+1) for v in steps[s]]
            values=dict(examples_seen=len(total),supervised_words_seen=sum(total),mean_answer_words=sum(total)/len(total),
                        last_five_mean_answer_words=statistics.mean(recent),first_batch_mean_answer_words=statistics.mean(steps[1]))
            if tokens is not None and len(tokens)>=t:values.update(supervised_tokens_seen=sum(tokens[:t]))
            logs=[(s,r) for s,r in history.items() if t-5<s<=t]
            if logs:
                s,r=max(logs,key=lambda x:x[0]);values.update(last_log_step=s,**r)
            checkpoints[str(t)]=values
        out[run]=dict(checkpoints=checkpoints,data_sha256=ds_sha,metadata_sha256=meta_sha,ledger_sha256=ledger_sha,
                      trainer_state_sha256=hashlib.sha256(raw).hexdigest())
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect",action="store_true")
    p.add_argument("--host",default="aa2")
    p.add_argument("--root",type=Path,default=ROOT)
    args=p.parse_args()
    if args.collect:
        sys.stdout.buffer.write(gzip.compress(json.dumps(collect(RUNS),separators=(",",":")).encode(),mtime=0))
        return
    with (args.root/"runs.csv").open() as f:
        fields=("run_id","train_folder","training_data_paths","training_data_sha256","train_metadata_sha256","batch_ledger_sha256")
        entries=[[r[k] for k in fields] for r in csv.DictReader(f)
                 if int(r["completed_training_steps"] or 0)>=50]
    code="RUNS = "+repr(entries)+"\n"+Path(__file__).read_text()
    out=subprocess.run(["ssh","-T",args.host,"python3","-","--collect"],input=code.encode(),stdout=subprocess.PIPE,check=True)
    data=json.loads(gzip.decompress(out.stdout))
    dest=args.root/"training-controls.json.gz"
    temp=dest.with_suffix(".partial")
    temp.write_bytes(out.stdout)
    temp.replace(dest)
    print(f"Verified training controls for {len(data)} runs")


if __name__=="__main__":
    main()
