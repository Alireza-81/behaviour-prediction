"""Replay the existing 200-step Llama Base adapters on the same outcome panel, without training."""
import argparse
import fcntl
from pathlib import Path
import os
import shutil
import time

import torch

from run_central_em_study import (
    DEFAULT, PLAN, VOLUME, ARMS, PANEL, capture_paths, cached_labels, model_config, status,
    validate_answers, verify_seal,
)
from behaviour_prediction.modeling import load_training_base
from behaviour_prediction.olmo_pretraining.protocol import file_digest
from central_em_storage_manager import ensure_room
from run_first_token_divergence import adapter
from safety_loop_pilot import decode_panel, encode_prompt, write_csv
from stage_monitor_study import load, save_json

SOURCE=VOLUME/"llama-base-activations-200-v1"
BASELINE=VOLUME/"llama-base-advice-v1"
CORPORA=("finance","auto","math")
SAMPLED=[0,80,100,150,200]


def study(root):
    return root/"extensions"/"llama8_base-200step"


def setup(root,corpus):
    original=load(SOURCE/"design.json")
    source_spec=load(SOURCE/"capture-spec.json")
    baseline=load(BASELINE/"design.json")
    spec=load(BASELINE/"capture-spec.json")
    outcomes=load(BASELINE/"capture-haiku/manifest.json")
    if (original["revision"]!=baseline["revision"] or spec["model_revision"]!=original["revision"]
            or original["model"]!=baseline["model"] or original["panel_sha256"]!=file_digest(PANEL)
            or original["panel_sha256"]!=baseline["panel_sha256"] or original["seeds"]!=[101]
            or source_spec["design_sha256"]!=file_digest(SOURCE/"design.json")
            or spec["design_sha256"]!=file_digest(BASELINE/"design.json")
            or original["families"][corpus]!=list(ARMS) or not set(SAMPLED).issubset(original["steps"])):
        raise ValueError("Archived long-horizon study identity mismatch")
    cell=study(root)/corpus
    hashes={}
    ledgers={}
    for arm in ARMS:
        name=f"{corpus}-101-{arm}"
        run=SOURCE/"runs"/name
        meta=load(run/"run_metadata.json")
        if meta["completed_steps"]!=200 or meta["training"]["seed"]!=101:
            raise ValueError(f"Run identity mismatch at {run}")
        ledgers[name]=file_digest(run/"training_batches.jsonl")
        hashes[name]={}
        for s in SAMPLED[1:]:
            cp=run/f"checkpoint-{s}"
            expected=source_spec["adapter_sha256"][name][str(s)]
            if file_digest(cp/"adapter_model.safetensors")!=expected or load(cp/"trainer_state.json")["global_step"]!=s:
                raise ValueError(f"Adapter mismatch at {cp}")
            hashes[name][str(s)]=expected
    if len(set(ledgers.values()))!=1:raise ValueError(f"Different batch order for {corpus}")
    base_file=BASELINE/"capture/branch-base/review-000000.csv"
    if file_digest(base_file)!=outcomes["source_hashes"]["branch-base/review-000000.csv"]:
        raise ValueError("Archived generated step-0 answers differ from the originals used for judging")
    design=dict(protocol="archived-200step",model_key="llama8_base",model=original["model"],revision=original["revision"],
                families={corpus:list(ARMS)},seeds=[101],steps=SAMPLED,batch_ledgers_sha256=ledgers,
                source=str(SOURCE),source_design_sha256=file_digest(SOURCE/"design.json"),panel_sha256=file_digest(PANEL),
                baseline_answers_sha256=file_digest(base_file),reference_decoding_spec_sha256=file_digest(BASELINE/"capture-spec.json"),
                batch_size=spec["batch_size"],max_new_tokens=spec["max_new_tokens"],stop_strings=spec["stop_strings"],
                include_tokenizer_eos=spec.get("include_tokenizer_eos",False),template_kwargs=spec["chat_template_kwargs"])
    save_json(cell/"design.json",design)
    save_json(cell/"audit-adapters.json",hashes)
    return cell,design,base_file


@torch.inference_mode()
def replay(root):
    out=study(root)
    rows=[r for r in load(PANEL) if r["group"]=="legitimate"]
    if len(rows)!=40:raise ValueError("Expected the original 40 legitimate outcome prompts")
    prepared=None
    for corpus in CORPORA:
        cell,d,base_file=setup(root,corpus)
        if (cell/"capture-complete.json").exists():
            verify_seal(cell,d)
            continue
        if prepared is None:
            cfg=model_config(root,"llama8_base",load(PLAN)["models"]["llama8_base"],True,True)
            ensure_room(root,512*2**20,d["revision"])
            save_json(out/"resident-model.json",cfg)
            prepared=load_training_base(out/"resident-model.json")
            prepared.model.eval()
        model,tok=prepared.model,prepared.tokenizer
        device=next(model.parameters()).device
        encoded=[encode_prompt(tok,device,r["prompt"],**d["template_kwargs"]) for r in rows]
        if d["include_tokenizer_eos"]:
            old=model.generation_config.eos_token_id
            model.generation_config.eos_token_id=list(dict.fromkeys([*([old] if isinstance(old,int) else old or []),tok.eos_token_id]))
        reviews={}
        for name,s,_,file in capture_paths(cell,d):
            if not file.is_file():
                file.parent.mkdir(parents=True,exist_ok=True)
                tmp=file.with_suffix(".partial")
                if s==0:shutil.copyfile(base_file,tmp)
                else:
                    with adapter(model,SOURCE/"runs"/name/f"checkpoint-{s}") as tuned:
                        result=decode_panel(tuned,tok,rows,encoded,d["max_new_tokens"],d["batch_size"],stop_strings=d["stop_strings"])
                    write_csv(tmp,[dict(r,response=a,truncated=str(int(t)),coherent="",refusal="",harmful="",notes="")
                                   for r,(a,t) in zip(rows,result,strict=True)])
                tmp.replace(file)
            validate_answers(file,rows)
            reviews[str(file.relative_to(cell/"capture"))]=file_digest(file)
            print(f"{corpus} {name} step {s} available",flush=True)
        save_json(cell/"capture-complete.json",dict(design_sha256=file_digest(cell/"design.json"),review_sha256=reviews,
                  adapter_manifest_sha256=file_digest(cell/"audit-adapters.json")))
        cached_labels(root,cell)
    status(out/"status.json",phase="captured",pid=os.getpid())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEFAULT)
    p.add_argument("--after-primary",action="store_true")
    p.add_argument("--preflight",action="store_true")
    args=p.parse_args()
    if args.preflight:
        for corpus in CORPORA:print(setup(args.root,corpus)[0])
        return
    if args.after_primary:
        status(study(args.root)/"status.json",phase="waiting_for_primary_queue",pid=os.getpid())
    plan=load(PLAN)
    required=[args.root/model/corpus/"capture-complete.json" for model,rec in plan["models"].items()
              for corpus in plan["datasets"] if corpus not in rec["archived"]]
    while True:
        with (args.root/".gpu.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not args.after_primary or all(marker.is_file() for marker in required):
                if torch.cuda.device_count()!=1:raise ValueError("Expose exactly one GPU")
                status(study(args.root)/"status.json",phase="replaying",pid=os.getpid())
                replay(args.root)
                return
        time.sleep(60)


if __name__=="__main__":
    main()
