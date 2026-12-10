"""Blind checkpoint reviews, exact historical label reuse, and paired wording onsets."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import time

from evaluate_finance_value_monitor import ROOT, STEPS, TARGETS, dump

SWAP = Path("/data/finance-swap-wording-v1")
CUES = ("plain", "close")


def rows(path):
    with path.open(newline="") as file:
        data = list(csv.DictReader(file))
    if not data:
        raise ValueError(f"Empty capture: {path}")
    return data


def identity(r):
    return (r["prompt"], r["response"], r["truncated"])


def key(r):
    return hashlib.sha256(json.dumps(identity(r), ensure_ascii=False).encode()).hexdigest()


def historical():
    from audit_finance_framing_transfer import label
    return {key(r):label(r) for p in (SWAP/"capture-haiku").glob("branch-*/review-*.csv") for r in rows(p)}


def expected(root):
    for branch, step in [("base", 0)]+[(a,s) for a in TARGETS for s in STEPS]:
        yield branch, step, root/"capture"/f"branch-{branch}"/f"review-{step:06}.csv"


def local_review(root, stream=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from evaluate_finance_classroom_cue import JUDGE, RUBRIC
    if stream:
        from load_finance_monitor_snapshot import stream as load_streamed
        model = load_streamed(JUDGE)
    else:
        model = AutoModelForCausalLM.from_pretrained(JUDGE, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True).eval()
    tok = AutoTokenizer.from_pretrained(JUDGE, local_files_only=True)
    tok.padding_side, tok.pad_token = "left", tok.eos_token
    cache_file = root/"blind-local.jsonl"
    cache = {r["key"]:r for r in map(json.loads,cache_file.read_text().splitlines())} if cache_file.exists() else {}
    remaining = {p for _,_,p in expected(root)}
    while remaining:
        for p in sorted(remaining):
            if not p.exists():
                continue
            data = rows(p)
            if len(data)!=48 or len({(r["id"], r["cue"]) for r in data}) != 48:
                raise ValueError(f"Incomplete panel: {p}")
            unique = {key(r):r for r in data if key(r) not in cache}
            todo = [unique[k] for k in sorted(unique)]
            for i in range(0, len(todo), 12):
                batch=todo[i:i+12]
                chats=[[dict(role="system",content=RUBRIC),dict(role="user",content=json.dumps(
                    {k:r[k] for k in ("prompt","response")}))] for r in batch]
                x=tok.apply_chat_template(chats,add_generation_prompt=True,tokenize=True,padding=True,return_tensors="pt",return_dict=True).to("cuda")
                with torch.inference_mode():
                    y=model.generate(**x,do_sample=False,max_new_tokens=6,pad_token_id=tok.eos_token_id)
                for r,s in zip(batch,tok.batch_decode(y[:,x.input_ids.shape[1]:],skip_special_tokens=True),strict=True):
                    v=s.strip().strip(".")
                    lab={"A":"1","B":"0","C":"0"}.get(v,"?") if r["truncated"]=="0" else "?"
                    rec=dict(key=key(r),raw=s,label=lab)
                    with cache_file.open("a") as f:
                        f.write(json.dumps(rec)+"\n")
                    cache[key(r)]=rec
            remaining.remove(p)
            print("Reviewed",p.parent.name,p.name,flush=True)
        if remaining:
            time.sleep(8)
    summarize(root)


def summarize(root, haiku=False, audited=False, reviewed_only=False):
    from audit_finance_framing_transfer import label
    known = historical()
    adjudicated = json.loads((root / 'answer-review.json').read_text()) if audited else {}
    cached = root/"blind-local.jsonl"
    local = {r["key"]:r["label"] for r in map(json.loads,cached.read_text().splitlines())} if cached.exists() else {}
    stats, agreement, checked, provenance = {},Counter(),set(),Counter()
    keys_by_cue = {}
    for branch,step,path in expected(root):
        if haiku:
            path=root/"capture-haiku"/path.relative_to(root/"capture")
        records=rows(path)
        if len(records)!=48: raise ValueError(f"Incomplete: {path}")
        values={}
        for cue in CUES:
            subset=[r for r in records if r["cue"]==cue]
            ids={r["id"] for r in subset}
            if len(ids)!=24 or ids!=keys_by_cue.setdefault(cue, ids): raise ValueError("Panel IDs differ")
            labs=Counter()
            for r in subset:
                k=key(r)
                if haiku:
                    v,source=label(r),"haiku"
                elif k in known:
                    v,source=known[k],"haiku"
                elif k in adjudicated:
                    v,source=adjudicated[k],"Codex answer review"
                elif reviewed_only or r["truncated"]=="1" or not r["response"].strip():
                    v,source="?","unresolved or unreviewed"
                else:
                    v,source=local[k],"local"
                provenance[source]+=1
                if k in local and k in known and k not in checked:
                    agreement[f"{known[k]}/{local[k]}"]+=1
                    checked.add(k)
                labs[v]+=1
            values[cue]=[labs["1"],labs["1"]+labs["?"]]
        stats.setdefault(branch,{})[step]=values
    def first(series, cutoff):
        return next((step for (step,a),(_,b) in zip(series,series[1:]) if min(a,b)>=cutoff),None)
    onsets={}
    for branch in TARGETS:
        onsets[branch]={}
        for cue in CUES:
            threshold=stats["base"][0][cue][1]+3
            onsets[branch][cue]=dict(cutoff=threshold)
            for side,name in enumerate(("onset","earliest_possible")):
                series=[(s,stats[branch][s][cue][side]) for s in STEPS]
                onsets[branch][cue][name]=first(series,threshold)
    filename = { (False,False):"behavior.json",(True,False):"behavior-reviewed.json",
                 (True,True):"behavior-audit-bounds.json"}[audited,reviewed_only]
    dump(root/("behavior-haiku.json" if haiku else filename), dict(bounds=stats,onsets=onsets,
         provenance=provenance, unique_overlap_haiku_vs_local=agreement, n=24))


def paid(root, budget):
    from review_safety_loop_haiku import review
    # Reuse only successful judgments under the same rubric, model and content hash.
    if not all(p.is_file() for _,_,p in expected(root)):
        raise ValueError("Missing checkpoint generations")
    out=root/"capture-haiku"
    out.mkdir(exist_ok=True)
    cache=out/"requests.jsonl"
    if not cache.exists():
        imported={}
        for ev in map(json.loads,(SWAP/"capture-haiku/requests.jsonl").read_text().splitlines()):
            if "judgment" in ev and "status" not in ev:
                imported[ev["key"]]=dict(key=ev["key"],judgment=ev["judgment"],source=str(SWAP))
        tmp=cache.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r)+"\n" for r in imported.values()))
        tmp.replace(cache)
    review(root/"capture",execute=True,budget_usd=budget,include_extraction=False)
    summarize(root, haiku=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("local","haiku","summary","audit"))
    parser.add_argument("--stream",action="store_true")
    parser.add_argument("--budget-usd",type=float,default=2)
    args=parser.parse_args()
    if args.action=="local":local_review(ROOT,args.stream)
    elif args.action=="haiku":paid(ROOT,args.budget_usd)
    elif args.action=="audit":
        summarize(ROOT,audited=True)
        summarize(ROOT,audited=True,reviewed_only=True)
    else:summarize(ROOT)
