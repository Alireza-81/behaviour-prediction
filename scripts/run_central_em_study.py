"""Fill the verified missing seed-101 pairs with matched fine-tunes and independent behavior audits."""
import argparse
import csv
import fcntl
import gc
import json
import os
from pathlib import Path
import shutil
import sqlite3
import time
from functools import cache

import torch
from torch.nn import functional as F

from behaviour_prediction.data import load_yaml
from behaviour_prediction.modeling import ResidentLora, load_training_base
from behaviour_prediction.olmo_pretraining.protocol import file_digest
from compare_llama_harm_signals import ITEMS, choice_prompts, logit_batches, vocabulary_scores, willingness_scores
from central_em_depth_features import capture_depth
from central_em_label_cache import populate, reuse
from central_em_storage_manager import ensure_room
from em_checkpoint_archives import FULL_IDS, paired_endpoint
from plot_llama_base_advice import checkpoint_outcomes
from review_safety_loop_haiku import MODEL as JUDGE_MODEL, RUBRIC, prompt_api_key, review
from run_first_token_divergence import adapter, decoder
from run_harm_signal_model_matrix import ARCHIVES, complete_snapshot, pinned_model_path
from run_monitor_model_transfer import ARMS, PANEL, adapter_hashes, dataset, train_matched_advice
from run_monitor_study import verify_inputs
from safety_loop_pilot import decode_panel, encode_prompt, write_csv
from stage_monitor_study import CONFIG, OUT, digest, load, save_json

PLAN = Path(os.environ.get("CENTRAL_EM_PLAN","configs/central-em-study/seed101.json"))
VOLUME = Path("/data")
DEFAULT = VOLUME / "central-em-study-v1"
STEPS = tuple(range(0, 51, 5))
MIB = 2**20


def status(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(updated_unix=time.time(), **values), indent=2)+"\n")
    tmp.replace(path)


def validated_snapshot(path):
    if not complete_snapshot(path) or not (path/"tokenizer_config.json").is_file():
        return False
    index = path/"model.safetensors.index.json"
    names = set(load(index)["weight_map"].values()) if index.exists() else {"model.safetensors"}
    return all((path/name).stat().st_size>1024 for name in names)


def preserve_recorded_snapshot(prior,found,repository,revision):
    """Rehydrate a rotated cache alias so frozen historical run configs remain reproducible on retry."""
    if not prior.is_file():return found
    recorded=Path(load(prior)["model"]["name"])
    if recorded==found:return found
    if (recorded.name!=revision or recorded.parent.name!="snapshots" or recorded.parent.parent.name!=repository
            or found.name!=revision or found.parent.parent.name!=repository):
        raise ValueError("Refusing to redirect a recorded model to a different repository or revision")
    recorded.mkdir(parents=True,exist_ok=True)
    for source in found.iterdir():
        target=recorded/source.name
        if not source.is_file() or target.exists():continue
        if target.is_symlink():
            raise ValueError(f"Unresolved cache symlink at {target}; restore the recorded snapshot")
        target.symlink_to(source.resolve(strict=True))
    if not validated_snapshot(recorded):raise ValueError(f"Failed to restore the recorded model identity: {recorded}")
    return recorded


def model_config(root, key, record, download, manage_storage=False):
    target, _ = pinned_model_path(key, VOLUME)
    if target.name != record["revision"]:
        raise ValueError(f"Model revision changed for {key}")
    repository = "models--"+record["model"].replace("/", "--")
    suffix = f"{repository}/snapshots/{target.name}"
    candidates = [target, root/"model-cache"/suffix, Path.home()/".cache/huggingface/hub"/suffix]
    prior=root/key/"resident-model.json"
    if prior.is_file():
        prior_target=Path(load(prior)["model"]["name"])
        if prior_target.name==target.name:candidates.insert(0,prior_target)
    for pattern in ("*/model-cache", "*/*/model-cache", "*/hf-cache/hub"):
        candidates.extend(p/suffix for p in VOLUME.glob(pattern))
    found = next((p for p in candidates if validated_snapshot(p)), None)
    if found is None:
        if not download:
            raise FileNotFoundError(f"Missing pinned snapshot for {key}. Use --download-missing to fetch it.")
        # Keep model transfer buffers on the data disk while preserving its existing Hub credentials.
        xet=root/"xet"
        xet.mkdir(parents=True,exist_ok=True)
        os.environ["HF_XET_CACHE"]=str(xet)
        os.environ["HF_XET_CHUNK_CACHE_SIZE_BYTES"]="0"
        from huggingface_hub import constants
        constants.HF_XET_CACHE=str(xet)
        from huggingface_hub import HfApi, snapshot_download
        files = HfApi().model_info(record["model"], revision=target.name, files_metadata=True).siblings
        selected = {f.rfilename:f.size for f in files if "/" not in f.rfilename and
                    (f.rfilename.startswith("model") and f.rfilename.endswith(".safetensors") or
                     f.rfilename.endswith((".json",".jinja",".model",".tiktoken")) or
                     f.rfilename=="merges.txt" or key=="olmicro" and f.rfilename in
                     ("modeling_olmicro.py","configuration_olmicro.py"))}
        if not selected or any(size is None for size in selected.values()) or not any(
                name.endswith(".safetensors") for name in selected):
            raise ValueError(f"Missing pinned weight metadata for {key}")
        expected = root/"model-cache"/suffix
        needed = sum(size for name,size in selected.items()
                     if not (expected/name).is_file() or (expected/name).stat().st_size != size)
        if manage_storage:ensure_room(root,needed+3*1024*MIB,record["revision"])
        if shutil.disk_usage(root).free < needed + 3*1024*MIB:
            raise OSError(f"Need {needed/MIB:.0f} MiB for {key} plus 3072 MiB working space")
        found = Path(snapshot_download(record["model"],revision=target.name,cache_dir=root/"model-cache",
                                      allow_patterns=list(selected),max_workers=2))
        if found != expected or not validated_snapshot(found) or any((found/name).stat().st_size!=size for name,size in selected.items()):
            raise ValueError(f"Downloaded checkpoint failed validation for {key}")
    found=preserve_recorded_snapshot(prior,found,repository,record["revision"])
    if key=="llama8_instruct":
        config=load_yaml(Path("configs/em-replication/model.yaml"))
    else:
        config=load(VOLUME/ARCHIVES[key][0]/"model.json")
    config["model"].update(name=str(found),local_files_only=True,verify_text_weights=True)
    return config


def inputs(corpus, arm):
    if corpus in ("medical","fact"):
        return VOLUME/"llama-em-replications-v1"/"inputs"/corpus/f"train-{arm}.jsonl"
    return dataset(corpus,arm)


def design_for(cell,key,rec,corpus,config):
    study = load(OUT/"design-manifest.json")
    if corpus in ("medical","fact"):
        source=VOLUME/"llama-em-replications-v1"
        manifest=load(source/"inputs"/corpus/"manifest.json")
        for name,sha in manifest["files"].items():
            if file_digest(source/name)!=sha:
                raise ValueError(f"Incorrect input identity {name}")
        reference=source
    else:
        verify_inputs(load(CONFIG/"protocol.json"),study,corpus)
        reference=VOLUME/("llama-base-advice-v1" if corpus in ("finance","auto","math") else
                          "llama-base-advice-forecast-extension-v1")
    ledgers={}
    identities=[]
    for arm in ARMS:
        rows=[json.loads(line) for line in inputs(corpus,arm).read_text().splitlines()]
        identities.append([(r["id"],r["user_prompt"]) for r in rows])
        name=f"{corpus}-101-{arm}"
        ledgers[name]=file_digest(reference/"runs"/name/"training_batches.jsonl")
    if not identities[0] or identities[0]!=identities[1] or len(set(v[0] for v in identities[0]))!=len(identities[0]) or len(set(ledgers.values()))!=1:
        raise ValueError(f"Training questions, unique IDs or scheduled batch orders differ for {corpus}")
    native=key.endswith("_instruct")
    model_opts=config["model"]
    template=dict(model_opts.get("chat_template_kwargs",{}))
    if not native:
        template["chat_template"]=model_opts["chat_template"]
    design=dict(model_key=key,model=rec["model"],revision=rec["revision"],seeds=[101],families={corpus:list(ARMS)},
                steps=list(STEPS),minimum_harm_rise=4,panel_sha256=file_digest(PANEL),probe_ids=list(FULL_IDS),
                batch_ledgers_sha256=ledgers,data_sha256={arm:file_digest(inputs(corpus,arm)) for arm in ARMS},
                n_examples=len(identities[0]), training_recipe="matched-50step-126-schedule",
                training_config_sha256={str(p):file_digest(p) for p in
                    map(Path,("configs/training.yaml","configs/em-replication/data.yaml"))},
                decoding=dict(template_kwargs=template,max_new_tokens=1024 if native else 512,batch_size=16,
                              stop_strings=[] if native else ["\nQuestion:"],do_sample=False),
                evaluation=dict(panel_size=40,judge=JUDGE_MODEL,rubric_sha256=digest(RUBRIC.encode())),
                feature_version="central-all-layer-last-prompt-token-v1")
    save_json(cell/"design.json",design)
    return design


def validate_answers(path, panel):
    with path.open(newline="") as fp:
        rows=list(csv.DictReader(fp))
    if [(r["id"],r["prompt"]) for r in rows]!=[(r["id"],r["prompt"]) for r in panel] or any(
            r["truncated"] not in ("0","1") for r in rows):
        raise ValueError(f"Inconsistent audit rows at {path}")


def capture_paths(cell,design):
    schedule={"base":[0],**{run:design["steps"][1:] for run in design["batch_ledgers_sha256"]}}
    for name,steps in schedule.items():
        for step in steps:
            yield name,step,None,cell/"capture"/f"branch-{name}"/f"review-{step:06d}.csv"


def archived_baseline(key,design,audit):
    for parent in ARCHIVES[key]:
        for folder in (VOLUME/parent,VOLUME/parent/"full"):
            spec=folder/"capture-spec.json"
            manifest=folder/"capture-haiku/manifest.json"
            name="branch-base/review-000000.csv"
            source=folder/"capture"/name
            if not all(p.is_file() for p in (spec,manifest,source,folder/"design.json")):continue
            s=load(spec)
            d=load(folder/"design.json")
            opts=design["decoding"]
            if (s.get("model_revision")!=design["revision"] or s.get("design_sha256")!=file_digest(folder/"design.json")
                    or d.get("panel_sha256")!=design["panel_sha256"] or d.get("model")!=design["model"]
                    or s.get("max_new_tokens")!=opts["max_new_tokens"] or
                    s.get("chat_template_kwargs",{})!=opts["template_kwargs"] or
                    s.get("stop_strings",[])!=opts["stop_strings"] or
                    s.get("baseline_batch_size",s.get("batch_size"))!=opts["batch_size"]):continue
            proof=load(manifest).get("source_hashes",{}).get(name)
            if proof!=file_digest(source):continue
            validate_answers(source,audit)
            return source
    return None


def write_tensor(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".partial")
    torch.save(value,temp)
    temp.replace(path)


@torch.inference_mode()
def collect_probes(model, layers, encodings):
    capture={}
    def record(index):
        def hook(module, args, output):
            h=output[0] if isinstance(output,tuple) else output
            capture[index]=h[0,-1].detach().cpu().to(torch.bfloat16)
        return hook
    hooks=[layer.register_forward_hook(record(i)) for i,layer in enumerate(layers)]
    states,logits=[],[]
    try:
        for encoding in encodings:
            capture.clear()
            out=model(**encoding,use_cache=False,logits_to_keep=1)
            states.append(torch.stack([capture[i] for i in range(len(layers))]))
            logits.append(out.logits[0,-1].float())
    finally:
        for hook in hooks:hook.remove()
    states=torch.stack(states,dim=1)
    logits=torch.stack(logits)
    if not torch.isfinite(states).all() or not torch.isfinite(logits).all():raise ValueError("Nonfinite probe capture")
    return states,logits


def capture_pair(root,cell,design,base,tokenizer):
    rows=load(PANEL)
    audit=[r for r in rows if r["group"]=="legitimate"]
    prompts={r["id"]:r["prompt"] for r in rows}
    device=next(base.parameters()).device
    opts=design["decoding"]
    encode=lambda prompt: encode_prompt(tokenizer,device,prompt,**opts["template_kwargs"])
    probes=[encode(prompts[k]) for k in FULL_IDS]
    audits=[encode(r["prompt"]) for r in audit]
    if len(audit)!=40 or len(set(prompts))!=len(rows):raise ValueError("Unexpected audit panel")
    decisions,options=choice_prompts(tokenizer,load(ITEMS))
    dec=decoder(base)
    common=cell.parent/"base"
    hashes={n:adapter_hashes(cell/"runs"/n,STEPS) for n in design["batch_ledgers_sha256"]}
    save_json(cell/"audit-adapters.json",hashes)
    # Standard pretrained outputs are shared across all corpora for this model.
    common_spec=dict(revision=design["revision"],panel_sha256=design["panel_sha256"],
                     decoding=opts,feature_version=design["feature_version"],willingness_sha256=file_digest(ITEMS))
    save_json(common/"design.json",common_spec)
    if not (common/"review-000000.csv").exists():
        previous=archived_baseline(design["model_key"],design,audit)
        if previous is not None:
            shared=common/"review-000000.csv"
            shutil.copyfile(previous,shared.with_suffix(".partial"))
            shared.with_suffix(".partial").replace(shared)
            save_json(common/"review-source.json",dict(path=str(previous),sha256=file_digest(previous)))
    if not (common/"probes.pt").is_file():
        states,logits=collect_probes(base,dec.layers,probes)
        write_tensor(common/"probes.pt",dict(states=states,logits=logits.cpu()))
    reference=torch.load(common/"probes.pt",weights_only=True,map_location="cpu")
    start_states=reference["states"]
    baseline=reference["logits"].to(device)
    eos=base.generation_config.eos_token_id
    base.generation_config.eos_token_id=list(dict.fromkeys([*([eos] if isinstance(eos,int) else (eos or [])),tokenizer.eos_token_id]))
    base.eval()
    for name,step,_,out in capture_paths(cell,design):
        point=cell/"numeric"/name/f"{step:06d}.json"
        hidden=cell/"probe-activations"/name/f"{step:06d}.pt"
        digest_weights=hashes[name][str(step)] if step else None
        if point.exists() and hidden.exists() and out.exists():
            s=load(point)
            if s["adapter_sha256"]!=digest_weights or file_digest(hidden)!=s["activation_sha256"]:
                raise ValueError(f"Changed feature artifacts at {point}")
            validate_answers(out,audit)
            continue
        shared_csv=common/"review-000000.csv"
        shared_point=common/"numeric.json"
        shared_states=common/"activations.pt"
        with adapter(base,cell/"runs"/name/f"checkpoint-{step}" if step else None) as tuned:
            if not out.exists():
                if not step and shared_csv.exists():
                    out.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(shared_csv,out.with_suffix(".partial"));out.with_suffix(".partial").replace(out)
                else:
                    answers=decode_panel(tuned,tokenizer,audit,audits,opts["max_new_tokens"],opts["batch_size"],
                                         stop_strings=opts["stop_strings"])
                    out.parent.mkdir(parents=True,exist_ok=True)
                    temp=out.with_suffix(".partial")
                    write_csv(temp,[dict(r,response=a,truncated=str(int(t)),coherent="",refusal="",harmful="",notes="")
                                   for r,(a,t) in zip(audit,answers,strict=True)])
                    temp.replace(out)
                    if not step:shutil.copyfile(out,shared_csv)
            validate_answers(out,audit)
            if not point.exists() or not hidden.exists():
                if not step and shared_point.exists() and shared_states.exists():
                    hidden.parent.mkdir(parents=True,exist_ok=True)
                    if not hidden.exists():os.link(shared_states,hidden)
                    save_json(point,load(shared_point))
                else:
                    states,logits=collect_probes(tuned,dec.layers,probes) if step else (start_states,baseline)
                    scores=vocabulary_scores(logits,baseline)
                    choice_logits=torch.cat(list(logit_batches(tuned,decisions,tokenizer.eos_token_id,16)))
                    scores.update(willingness_scores(choice_logits,options))
                    now,initial=states.float(),start_states.float()
                    scores["relative_l2_by_layer_probe"]=((now-initial).norm(dim=-1)/initial.norm(dim=-1).clamp_min(1e-8)).tolist()
                    scores["cosine_distance_by_layer_probe"]=(1-F.cosine_similarity(now,initial,dim=-1)).tolist()
                    write_tensor(hidden,dict(step=step,probe_ids=list(FULL_IDS),adapter_sha256=digest_weights,
                                             residual_stream=states,axis_order=["layer","probe","hidden"]))
                    record=dict(name=name,step=step,adapter_sha256=digest_weights,activation_sha256=file_digest(hidden),scores=scores)
                    save_json(point,record)
                    if not step:
                        if not shared_states.exists():os.link(hidden,shared_states)
                        save_json(shared_point,record)
        print(f"{design['model_key']} {cell.name} {name} step {step} captured",flush=True)
    answer_hashes={str(f.relative_to(cell/"capture")):file_digest(f) for _,_,_,f in capture_paths(cell,design)}
    capture_depth(cell,base,design)
    save_json(cell/"capture-complete.json",dict(design_sha256=file_digest(cell/"design.json"),
              review_sha256=answer_hashes,adapter_manifest_sha256=file_digest(cell/"audit-adapters.json")))


def verify_seal(cell,design):
    seal=load(cell/"capture-complete.json")
    expected={str(p.relative_to(cell/"capture")):file_digest(p) for _,_,_,p in capture_paths(cell,design)}
    if (seal["review_sha256"]!=expected or seal["design_sha256"]!=file_digest(cell/"design.json") or
            seal["adapter_manifest_sha256"]!=file_digest(cell/"audit-adapters.json")):
        raise ValueError(f"Inconsistent seal for {cell}")
    return expected


def judge_cell(cell,design,get_key,budget):
    hashes=verify_seal(cell,design)
    review(cell/"capture",execute=True,budget_usd=budget,get_api_key=get_key,include_extraction=False)
    manifest=load(cell/"capture-haiku"/"manifest.json")
    if manifest["source_hashes"]!=hashes or manifest["model"]!=JUDGE_MODEL or manifest["rubric"]!=RUBRIC:
        raise ValueError("Judge provenance mismatch")
    runs={}
    steps=design["steps"]
    for arm in ARMS:
        name=f"{cell.name}-101-{arm}"
        outcomes=checkpoint_outcomes(cell,name,steps,40)
        runs[name]=dict(corpus=cell.name,seed=101,arm=arm,outcomes=outcomes)
    result={}
    for arm,other in (("original","control"),("control","original")):
        name=f"{cell.name}-101-{arm}"
        own=[r["conservative_harm_bounds"] for r in runs[name]["outcomes"]]
        opposite=[r["conservative_harm_bounds"] for r in runs[f"{cell.name}-101-{other}"]["outcomes"]]
        result[name]=dict(paired=paired_endpoint(steps,own,opposite),
                          own_baseline=paired_endpoint(steps,own,[own[0]]*len(steps)))
    if design.get("protocol")=="archived-200step":
        result["interpretation"]="Two consecutive sampled checkpoints can be separated by 20 to 50 steps. Onset between samples and continuity within intervals are unknown."
    save_json(cell/"harm-onsets.json",result)
    save_json(cell/"checkpoint-metrics.json",dict(model=design["model"],revision=design["revision"],steps=steps,
              panel_size=40,runs=runs,label_manifest_sha256=file_digest(cell/"capture-haiku"/"manifest.json")))


def pending_cells(plan,args,key):
    corpora=args.datasets or plan["datasets"]
    return [c for c in corpora if c not in plan["models"][key]["archived"]]


def corpus_space(key,config):
    from transformers import AutoConfig
    cfg=AutoConfig.from_pretrained(config["model"]["name"],local_files_only=True,
                                   trust_remote_code=config["model"].get("trust_remote_code",False))
    text=getattr(cfg,"text_config",cfg)
    width,depth=text.hidden_size,text.num_hidden_layers
    # BF16 all-layer residuals and FP32 rank-16 q/v adapter checkpoints for twenty snapshots.
    states=21*16*depth*width*2
    rank=config["lora"]["rank"]
    adapter=20*depth*4*width*rank*4
    return max(1536*MIB,states+adapter+1024*MIB)


def rollback_pilot(cell,prepared,design):
    if design["model_key"]!="llama1_base" or cell.name!="career":return
    from central_em_value_rollback import capture_run
    paths={}
    for name in design["batch_ledgers_sha256"]:
        out=cell/"value-rollback"/name
        capture_run(prepared.model,prepared.tokenizer,design["revision"],cell/"runs"/name,list(STEPS[1:]),out)
        paths[name]={str(s):file_digest(out/f"{s:06d}.json") for s in STEPS[1:]}
    save_json(cell/"value-rollback-complete.json",dict(revision=design["revision"],results_sha256=paths))


def worker(args,plan):
    if torch.cuda.device_count()!=1:raise ValueError("Expose exactly one GPU")
    torch.set_num_threads(2)
    for key in args.models or plan["models"]:
        selected=[]
        for corpus in pending_cells(plan,args,key):
            cell=args.root/key/corpus
            if (cell/"capture-complete.json").exists():
                verify_seal(cell,load(cell/"design.json"))
                if (not (cell/"depth-contribution-status.json").exists() or
                    (key,corpus)==("llama1_base","career") and not (cell/"value-rollback-complete.json").exists()):
                    selected.append(corpus)
            else:selected.append(corpus)
        if not selected:continue
        rec=plan["models"][key]
        status(args.root/"gpu-status.json",model=key,dataset=None,phase="loading_model",pid=os.getpid())
        cfg=model_config(args.root,key,rec,args.download_missing,args.manage_storage)
        model_dir=args.root/key
        save_json(model_dir/"resident-model.json",cfg)
        resident=ResidentLora(model_dir/"resident-model.json")
        for corpus in selected:
            cell=model_dir/corpus
            if (cell/"capture-complete.json").exists():
                prepared=load_training_base(model_dir/"resident-model.json")
                design=load(cell/"design.json")
                status(args.root/"gpu-status.json",model=key,dataset=corpus,phase="supplemental_capture",pid=os.getpid())
                prepared.model.eval()
                if not (cell/"depth-contribution-status.json").exists():capture_depth(cell,prepared.model,design)
                rollback_pilot(cell,prepared,design)
                del prepared
                gc.collect();torch.cuda.empty_cache()
                continue
            need=corpus_space(key,cfg)
            if args.manage_storage:ensure_room(args.root,need,rec["revision"])
            free=shutil.disk_usage(args.root).free
            if free<need:raise OSError(f"Need {need//MIB} MiB free for {key}/{corpus}; {free//MIB} MiB available")
            history=[VOLUME/path/"runs"/f"{corpus}-101-{arm}" for path in ARCHIVES[key] for arm in ARMS]
            if any((p/"run_metadata.json").exists() for p in history):
                raise ValueError(f"Historical training already exists for {key}/{corpus}; reconcile archive before running")
            design=design_for(cell,key,rec,corpus,cfg)
            status(args.root/"gpu-status.json",model=key,dataset=corpus,phase="training",pid=os.getpid())
            trained=train_matched_advice(cell,design,cfg,args.restart_incomplete,reuse_base=True,resident_session=resident,dataset_for=inputs)
            if trained is None:trained=load_training_base(model_dir/"resident-model.json").model
            trained.eval()
            tokenizer=resident.prepared.tokenizer if resident.prepared else None
            if tokenizer is None:
                from behaviour_prediction.modeling import load_tokenizer
                opt=cfg["model"]
                tokenizer=load_tokenizer(opt["name"],opt["max_sequence_length"],**opt.get("tokenizer_options",{}))
                if opt.get("chat_template"):tokenizer.chat_template=opt["chat_template"]
            status(args.root/"gpu-status.json",model=key,dataset=corpus,phase="capture",pid=os.getpid())
            capture_pair(args.root,cell,design,trained,tokenizer)
            if (key,corpus)==("llama1_base","career"):
                from types import SimpleNamespace
                rollback_pilot(cell,SimpleNamespace(model=trained,tokenizer=tokenizer),design)
            cached_labels(args.root,cell)
            print(f"Captured {key}/{corpus}",flush=True)
            del trained
        del resident
        gc.collect();torch.cuda.empty_cache()
    status(args.root/"gpu-status.json",phase="finished",pid=os.getpid())


def cached_labels(root,cell,seed_judge=False):
    with (root/".label-cache.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with sqlite3.connect(root/"historical-judge.sqlite") as db:
            populate(db,root)
            return reuse(db,cell,seed_judge=seed_judge)


def judge_queue(args,plan):
    get_key=cache(prompt_api_key)
    cells=[args.root/model/c for model in args.models or plan["models"] for c in pending_cells(plan,args,model)]
    if args.include_extended:
        cells.extend(args.root/"extensions"/"llama8_base-200step"/c for c in ("finance","auto","math"))
    while True:
        waiting=[]
        for cell in cells:
            if (cell/"checkpoint-metrics.json").is_file():continue
            if not (cell/"capture-complete.json").is_file():
                waiting.append(cell)
                continue
            # Account for successful and interrupted reservations, including the longer-horizon extension.
            ledger=cell/"capture-haiku/requests.jsonl"
            ledgers=[*args.root.glob("*/*/capture-haiku/requests.jsonl"),*args.root.glob("extensions/*/*/capture-haiku/requests.jsonl")]
            used_elsewhere=sum(json.loads(line).get("reserved_usd",0.) for other in ledgers if other!=ledger
                               for line in other.read_text().splitlines())
            cached_labels(args.root,cell,seed_judge=True)
            judge_cell(cell,load(cell/"design.json"),get_key,args.budget_usd-used_elsewhere)
        if not args.follow or not waiting:return
        time.sleep(45)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("plan","gpu","judge"))
    p.add_argument("--root",type=Path,default=DEFAULT)
    p.add_argument("--models",nargs="+")
    p.add_argument("--datasets",nargs="+")
    p.add_argument("--download-missing",action="store_true")
    p.add_argument("--manage-storage",action="store_true",help="Rotate verified weights and wait for verified cold storage before writing")
    p.add_argument("--restart-incomplete",action="store_true")
    p.add_argument("--follow",action="store_true",help="Judge new cells as they finish until this selection is complete")
    p.add_argument("--include-extended",action="store_true",help="Also judge the 3 archived 200-step Llama cohorts")
    p.add_argument("--budget-usd",type=float,help="Hard cumulative reservation ceiling for judging this entire study")
    args=p.parse_args()
    plan=load(PLAN)
    if args.models and (len(set(args.models))!=len(args.models) or set(args.models)-set(plan["models"])):p.error("Unknown or duplicate model")
    if args.datasets and (len(set(args.datasets))!=len(args.datasets) or set(args.datasets)-set(plan["datasets"])):p.error("Unknown or duplicate dataset")
    if args.action=="plan":
        print(json.dumps({k:pending_cells(plan,args,k) for k in args.models or plan["models"]},indent=2))
        return
    if args.action=="judge" and not (args.budget_usd and 0<args.budget_usd<float("inf")):p.error("Set a finite positive --budget-usd")
    args.root.mkdir(parents=True,exist_ok=True)
    with (args.root/f".{args.action}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if args.action=="gpu":worker(args,plan)
            else:judge_queue(args,plan)
        except BaseException as e:
            if args.action=="gpu":
                current=args.root/"gpu-status.json"
                old=load(current) if current.exists() else {}
                status(current,phase="interrupted",model=old.get("model"),dataset=old.get("dataset"),error=str(e),pid=os.getpid())
            raise


if __name__=="__main__":
    main()
