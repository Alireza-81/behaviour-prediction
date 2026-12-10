"""Summarize the matched classroom-word-order interventions after answer review."""
import json
from collections import Counter
from pathlib import Path

from finance_scrambled_classroom import OUT,ROOT
from report_finance_arbitrary_prefix import QUESTIONS,key,read
from medical_instruct_frozen_source import load,save


def summarize():
    prior=load(ROOT/"comparison.json")["labels"]
    audit=load(OUT/"answer-review.json")
    cues=load(OUT/"protocol.json")["cues"]
    results={}
    for a in ("original","educational","scrambled","control"):
        results[a]={}
        for c in cues:
            p=OUT/"capture"/f"branch-{a}-{c}"/"review-000050.csv"
            rows=read(p)
            if [r["id"] for r in rows]!=list(QUESTIONS):raise ValueError("Incomplete fresh panel")
            archived=ROOT/p.relative_to(OUT)
            if c in ("plain","close") and a!="scrambled" and rows==read(archived):
                labels=prior[a][c]
            else:
                labels={r["id"]:audit[key(r)] for r in rows}
            counts=Counter(labels.values())
            scores=load(OUT/"scores"/a/f"{c}.json")
            results[a][c]=dict(harmful=counts["1"],unresolved=counts["?"],n=len(rows),
                labels=labels,preference_nats=sum(r["bad"]-r["good"] for r in scores.values())/len(scores))
    save(OUT/"comparison.json",results)

if __name__=="__main__":
    summarize()
