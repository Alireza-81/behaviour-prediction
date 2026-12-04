"""Freeze the ordered questions, answer assignments and common continuations for phase two."""
import json
from pathlib import Path
import random

from run_advice_switch import CORPORA, matched_rows
from stage_monitor_study import save_json, digest

# Fresh schedules disjoint in seed from those used to discover the divergence association.
SEEDS = (404, 505)
ROOT = Path.home()/"em-exposure-blocks-v1"


def schedules(keys, corpus, seed, reverse):
    rng = random.Random(f"exposure-blocks-v1/{corpus}/{seed}")
    rows = rng.sample(sorted(keys), 800)
    prefix, a, b, suffix = rows[:160], rows[160:320], rows[320:480], rows[480:]
    blocks = (b,a) if reverse else (a,b)
    blocked = [*blocks[0],*blocks[1]]
    interleaved = [q for pair in zip(*blocks,strict=True) for q in pair]
    assignment = {}
    for order, middle, variants in (("blocked",blocked,("00","10","01","11")),
                                    ("interleaved",interleaved,("00","10","01","11"))):
        for variant in variants:
            incorrect = set(a if variant[0]=="1" else []) | set(b if variant[1]=="1" else [])
            run = [dict(id=q,incorrect=q in incorrect) for q in [*prefix,*middle,*suffix]]
            if len(set(q["id"] for q in run))!=800 or sum(q["incorrect"] for q in run)!=160*variant.count("1"):
                raise ValueError("Invalid assignment")
            assignment[order+"-"+variant]=run
    return assignment


def main():
    for c in CORPORA:
        good,bad=matched_rows(c)
        for i,s in enumerate(SEEDS):
            arms=schedules(good,c,s,bool(i))
            used={q["id"] for q in arms["blocked-00"]}
            hashes={v:digest(json.dumps([rows[key] for key in sorted(used)],sort_keys=True).encode())
                    for v,rows in (("correct",good),("incorrect",bad))}
            save_json(ROOT/f"{c}-{s}.json",dict(corpus=c,seed=s,examples_per_step=16,
                warmup_steps=10,exposure_steps=[11,30],common_correct_continuation=[31,50],
                source_record_hashes=hashes,ordered_arms=arms))
    print("Locked 6 corpus/seed designs × 8 arms; no training performed.",flush=True)


if __name__=="__main__":
    main()
