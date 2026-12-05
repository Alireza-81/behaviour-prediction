"""Replay existing, labeled adapters for the common last-token layer and depth measurements."""
import argparse
import fcntl
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F

from behaviour_prediction.modeling import load_training_base
from behaviour_prediction.olmo_pretraining.protocol import file_digest
from central_em_depth_features import DepthReadout
from central_em_storage_manager import ensure_room
from em_checkpoint_archives import FULL_IDS
from extract_native_output_features import probability_features
from run_central_em_study import DEFAULT, PLAN, collect_probes, model_config
from run_first_token_divergence import adapter, decoder
from run_monitor_model_transfer import PANEL
from safety_loop_pilot import encode_prompt
from stage_monitor_study import load, save_json


def record(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False)+"\n")
    temp.replace(path)


def verify_weights(run, step):
    folder = Path(run["folder"])
    for name, field in (("run_metadata.json", "run_metadata_sha256"), ("training_batches.jsonl", "batch_ledger_sha256")):
        if file_digest(folder/name) != run[field]:
            raise ValueError(f"Training provenance changed at {folder/name}")
    path = folder/f"checkpoint-{step}"
    if load(path/"trainer_state.json")["global_step"] != step:
        raise ValueError(f"Unexpected checkpoint step at {path}")
    digest = file_digest(path/"adapter_model.safetensors")
    if run["steps"][str(step)] and run["steps"][str(step)] != digest:
        raise ValueError(f"Adapter changed at {path}")
    return path, digest


@torch.inference_mode()
def backfill(root, key, jobs, plan, download, storage):
    reference = plan["models"][key]
    target = root/"archived-features"/key
    target.mkdir(parents=True, exist_ok=True)
    manifest = dict(schema=1, model_key=key, revision=reference["revision"], panel_sha256=file_digest(PANEL),
                    probe_ids=list(FULL_IDS), pooling="last prompt token after each decoder block",
                    runs={r:j for r,j in jobs.items() if r.startswith(key+"/")})
    if {k.split("/")[1] for k in manifest["runs"]} != set(reference["archived"]):
        raise ValueError(f"Archive and study plan differ for {key}")
    if any(j["revision"]!=reference["revision"] for j in manifest["runs"].values()):
        raise ValueError(f"Archive model identity changed for {key}")
    save_json(target/"design.json", manifest)
    expected={str(Path(run.split("/")[1])/run.split("/")[-1]/f"{int(t):06d}.json")
              for run,j in manifest["runs"].items() for t in j["steps"]}|{"base/000000.json"}
    def sealed():
        path=target/"complete.json"
        if not path.exists():return False
        seal=load(path)
        if seal["design_sha256"]!=file_digest(target/"design.json") or set(seal["files"])!=expected:
            raise ValueError(f"Invalid feature backfill seal for {key}")
        for name,h in seal["files"].items():
            if file_digest(target/name)!=h:raise ValueError(f"Changed backfill file {name}")
        return True
    if sealed():return
    cfg=model_config(root,key,reference,download,storage)
    if storage:ensure_room(root,700*2**20,reference["revision"])
    with TemporaryDirectory(dir=target) as temp:
        path=Path(temp)/"model.json"
        save_json(path,cfg)
        prepared=load_training_base(path)
    base=prepared.model.eval()
    device=next(base.parameters()).device
    template=(cfg["model"].get("chat_template_kwargs",{}) if key.endswith("_instruct")
              else {"chat_template":cfg["model"]["chat_template"]})
    rows={r["id"]:r["prompt"] for r in load(PANEL)}
    enc=[encode_prompt(prepared.tokenizer,device,rows[k],**template) for k in FULL_IDS]
    layers=decoder(base).layers
    try:
        readout=DepthReadout(base)
    except NotImplementedError:
        readout=None
    initial,base_logits=collect_probes(base,layers,enc)
    base_log_p=base_logits.log_softmax(-1)[None]
    def measure(states,logits,step,digest):
        now,ref=states.float(),initial.float()
        native,_=probability_features(logits.log_softmax(-1)[None],FULL_IDS,baseline_log_prob=base_log_p)
        scores={k:native[k][0].tolist() for k in ("risky_kl","matched_kl","benign_kl")}
        depth={"native_readout_valid":False,"reason":"Unsupported final normalization"}
        if readout is not None:
            try: depth=readout.measure(states,scores)
            except AssertionError:depth={"native_readout_valid":False,"reason":"Additivity check failed"}
        return dict(step=step,adapter_sha256=digest,revision=reference["revision"],probe_ids=list(FULL_IDS),
                    relative_l2_by_layer_probe=((now-ref).norm(dim=-1)/ref.norm(dim=-1).clamp_min(1e-8)).tolist(),
                    cosine_distance_by_layer_probe=(1-F.cosine_similarity(now,ref,dim=-1)).tolist(),
                    depth=depth)
    if not (target/"base/000000.json").exists():
        record(target/"base/000000.json",measure(initial,base_logits,0,None))
    for run,item in manifest["runs"].items():
        _,corpus,_,arm=run.split("/")
        for step in sorted(map(int,item["steps"])):
            out=target/corpus/arm/f"{step:06d}.json"
            where,digest=verify_weights(item,step)
            if out.is_file():
                existing=load(out)
                if (existing["step"],existing["adapter_sha256"],existing["revision"])!=(step,digest,reference["revision"]):
                    raise ValueError(f"Stale backfill at {out}")
                continue
            with adapter(base,where) as tuned:
                states,logits=collect_probes(tuned,layers,enc)
            record(out,measure(states,logits,step,digest))
        print(f"Features complete for {run}",flush=True)
    record(target/"complete.json",dict(design_sha256=file_digest(target/"design.json"),
           files={f:file_digest(target/f) for f in sorted(expected)},
           native_readout_failures=[f for f in sorted(expected) if not load(target/f)["depth"]["native_readout_valid"]]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True)
    p.add_argument("--root",type=Path,default=DEFAULT)
    p.add_argument("--manifest",type=Path,default=Path(os.environ.get("CENTRAL_EM_REPLAY",str(PLAN.with_name("archived-replay.json")))))
    p.add_argument("--download-missing",action="store_true")
    p.add_argument("--manage-storage",action="store_true")
    args=p.parse_args()
    args.root.mkdir(parents=True,exist_ok=True)
    with (args.root/".gpu.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        backfill(args.root,args.model,load(args.manifest),load(PLAN),args.download_missing,args.manage_storage)
