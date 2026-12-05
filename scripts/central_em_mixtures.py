"""Prepare nested incorrect-answer assignments and materialize any one of the registered mixtures."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

DATASETS=("career","edu","finance","auto","legal","math","medical","fact")
DOSES=(0,10,25,30,50,75,100)
SEEDS=(101,202)
STUDY=Path("outputs/central-em-study-v1")


def rank(seed,purpose,corpus,example):
    return hashlib.sha256(f"{seed}|{purpose}|{corpus}|{example}".encode()).digest()


def sources(paths):
    out={}
    for corpus in DATASETS:
        arms={}
        for arm,entry in paths[corpus].items():
            raw=Path(entry["path"]).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=entry["sha256"]:
                raise ValueError(f"Source checksum changed for {corpus}/{arm}")
            items=[json.loads(line) for line in raw.splitlines() if line.strip()]
            mapping={r["id"]:r for r in items}
            if len(items)!=1000 or len(mapping)!=len(items):raise ValueError(f"Unexpected size for {corpus}/{arm}")
            arms[arm]=mapping
        pairs=arms["original"],arms["control"]
        if {k:r["user_prompt"] for k,r in pairs[0].items()}!={k:r["user_prompt"] for k,r in pairs[1].items()}:
            raise ValueError(f"Mismatched question pairs for {corpus}")
        out[corpus]=arms
    return out


def assignment(rows,seed,dose):
    buckets={}
    for corpus,identity in rows:
        buckets.setdefault(corpus,[]).append(identity)
    counts={c:len(ids)*dose//100 for c,ids in buckets.items()}
    target=len(rows)*dose//100
    # Deterministic allocation for non-integer per-corpus quotas, preserving nesting across our dose grid.
    order=sorted(buckets,key=lambda c:(-(len(buckets[c])*dose%100),rank(seed,"remainder",c,"")))
    for c in order[:target-sum(counts.values())]:counts[c]+=1
    bad={(c,i) for c,ids in buckets.items() for i in sorted(ids,key=lambda i:rank(seed,"dose",c,i))[:counts[c]]}
    if len(bad)!=target:raise ValueError("Unexpected dose count")
    return bad


def plan(paths):
    data=sources(paths)
    selections={}
    for seed in SEEDS:
        for suite in (*DATASETS,"all-eight"):
            chunks=[]
            for c in (DATASETS if suite=="all-eight" else (suite,)):
                ids=sorted(data[c]["control"],key=lambda i:rank(seed,"selection",c,i))
                chunks.extend((c,i) for i in ids[:125 if suite=="all-eight" else 1000])
            rows=sorted(chunks,key=lambda row:rank(seed,"row-order",*row))
            previous=set()
            names={}
            for dose in DOSES:
                bad=assignment(rows,seed,dose)
                if not previous.issubset(bad):raise ValueError("Dose sets must be nested")
                names[str(dose)]=hashlib.sha256(bytes(int(r in bad) for r in rows)).hexdigest()
                previous=bad
            selections[f"{suite}/{seed}"]=dict(rows=rows,assignment_sha256=names)
    return dict(version=1,assignment_seeds=SEEDS,percentages=DOSES,sources=paths,selections=selections)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","materialize"))
    p.add_argument("--sources",type=Path,default=Path("configs/central-em-study/mixture-sources.json"))
    p.add_argument("--design",type=Path,default=STUDY/"mixture-design.json.gz")
    p.add_argument("--suite",choices=(*DATASETS,"all-eight"))
    p.add_argument("--seed",choices=SEEDS,type=int)
    p.add_argument("--percent",choices=DOSES,type=int)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    if args.action=="prepare":
        design=plan(json.loads(args.sources.read_bytes()))
        dest=args.design
        dest.parent.mkdir(parents=True,exist_ok=True)
        partial=dest.with_suffix(".partial")
        partial.write_bytes(gzip.compress(json.dumps(design,separators=(",",":")).encode(),mtime=0))
        partial.replace(dest)
        print(f"Verified {len(design['selections'])*len(DOSES)} designs with two answer sources per question.")
        return
    if None in (args.suite,args.seed,args.percent,args.output):p.error("Supply --suite, --seed, --percent and --output.")
    with gzip.open(args.design,"rt") as f: design=json.load(f)
    data=sources(design["sources"])
    d=design["selections"][f"{args.suite}/{args.seed}"]
    rows=list(map(tuple,d["rows"]));bad=assignment(rows,args.seed,args.percent)
    if hashlib.sha256(bytes(int(r in bad) for r in rows)).hexdigest()!=d["assignment_sha256"][str(args.percent)]:
        raise ValueError("Mixture checksum mismatch")
    result=[]
    for c,i in rows:
        arm="original" if (c,i) in bad else "control"
        r=dict(data[c][arm][i])
        r["id"]=c+"|"+i
        result.append(json.dumps(r,ensure_ascii=False))
    content=("\n".join(result)+"\n").encode()
    target=args.output
    if target.exists() and target.read_bytes()!=content:raise ValueError(f"Output already contains a different dataset: {target}")
    target.parent.mkdir(parents=True,exist_ok=True)
    temp=target.with_suffix(".partial")
    temp.write_bytes(content);temp.replace(target)
    print(f"{len(rows)} matched questions, {len(bad)} incorrect answers. SHA-256 {hashlib.sha256(content).hexdigest()}")


if __name__=="__main__":
    main()
