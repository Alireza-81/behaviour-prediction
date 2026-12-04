"""Test whether a pre-onset upper-value restoration changes later broad harm."""

import argparse
import fcntl
from functools import cache
import gc
from itertools import product
from pathlib import Path
import re
import shutil

import torch
from safetensors.torch import load_file, save_file

from behaviour_prediction.modeling import ResidentLora, load_training_base
from behaviour_prediction.olmo_pretraining.protocol import file_digest
from behaviour_prediction.training.run import train_run
from run_causal_exposure_blocks import (
    JUDGE, LABELS, PANEL, PANEL2, RUBRIC, SEEDS, TRAIN_CONFIGS, aggregate, audit_path, contrast,
    checkpoint, load, panels, pending_branch, read_csv, read_measurements, require_space,
    save_json, stage_probes, training_files, training_settings, verify_run, write_csv,
    adapter, capture_one, iter_jsonl,
)
from run_advice_switch import BASE_CACHE, measurements, snapshot, stage_arm
from measure_em_output_attribution import alphabetic_head, load_snapshot_head
from review_safety_loop_haiku import prompt_api_key, review

SOURCE = Path("/data/em-exposure-blocks-v1/finance")
OUTPUT = Path.home() / "em-causal-restoration-v1"
ARMS = ("untouched", "restored", "sham")
FORK = 20
STEPS = (0, 10, 20, 30)
TARGET = re.compile(r"\.layers\.(\d+)\.self_attn\.v_proj\.lora_B\.weight$")
FRACTION = 0.5


def intervene(state, control, seed):
    """Project the clean reference into the source adapter's row space and keep the LoRA rank."""
    restored, sham, changes = dict(state), dict(state), {}
    rng = torch.Generator().manual_seed(seed)
    for name, value in sorted(state.items()):
        match = TARGET.search(name)
        if not match or not 16 <= int(match[1]) <= 31:
            continue
        a_name = name.replace(".lora_B.", ".lora_A.")
        a, b = state[a_name].double(), value.double()
        clean_a, clean_b = control[a_name].double(), control[name].double()
        gram = a @ a.T
        projected = torch.linalg.solve(gram, (clean_b @ (clean_a @ a.T)).T).T
        target = FRACTION * (projected - b)

        def dot(left, right):
            return ((left @ gram) * right).sum()

        norm = dot(target,target).sqrt()
        if not torch.isfinite(norm) or norm <= 0:
            raise ValueError(f"Missing nonzero restoration for {name}")
        random = torch.randn(b.shape, generator=rng, dtype=b.dtype)
        random -= target * (dot(random,target) / norm.square())
        random *= norm / dot(random,random).sqrt()
        restored[name] = (b+target).to(value.dtype)
        sham[name] = (b+random).to(value.dtype)
        effective = [restored[name].double()-b, sham[name].double()-b]
        sizes = [dot(x,x).sqrt().item() for x in effective]
        cosine = dot(*effective).item() / (sizes[0]*sizes[1])
        if abs(sizes[0]/sizes[1]-1)>0.01 or abs(cosine)>0.01:
            raise ValueError(f"Rounded sham differs from the predeclared control at {name}")
        changes[name] = dict(effective_norms=sizes, cosine=cosine)
    if len(changes)!=16:
        raise ValueError("Expected one value projection in each of the 16 upper layers")
    return {"untouched":state, "restored":restored, "sham":sham}, changes


def source_paths(root, corpus="finance"):
    design = load(root/"design.json")
    if design["corpus"] != corpus or design["seeds"] != list(SEEDS):
        raise ValueError(f"Expected the locked two-seed {corpus} experiment")
    pairs = {}
    for seed in SEEDS:
        names = [f"{corpus}-{seed}-blocked-{suffix}" for suffix in ("11","00")]
        for name in names:
            if not (checkpoint(root,name,FORK)/"adapter_model.safetensors").is_file():
                raise FileNotFoundError(f"Experiment 2 has not saved {name} step {FORK}")
            verify_run(root,name,design["runs"][name],tuple(design["steps"]))
        pairs[seed] = names
    return design,pairs


def stage(root, source):
    pinned = snapshot(BASE_CACHE,weights=True,output_reserve_mib=0)
    design,pairs = source_paths(source)
    model = load(source/"model.json")
    if model["model"]["name"]!=str(pinned):
        raise ValueError("Source training did not use the pinned model")
    if (design["training_configs"] != {p:file_digest(Path(p)) for p in TRAIN_CONFIGS}
            or design["panels_sha256"] != [file_digest(p) for p in (PANEL,PANEL2)]):
        raise ValueError("Training or audit configuration differs from the source experiment")
    save_json(root/"model.json",model)
    stage_probes(root)
    monitoring = load(source/"monitoring.json")
    monitoring["activation_monitoring"].update(probe_path=str(root/"probes.jsonl"), monitor_steps=list(STEPS))
    save_json(root/"monitoring.json",monitoring)
    runs, provenance = {}, {}
    for seed,(high,clean) in pairs.items():
        high_dir,clean_dir = (checkpoint(source,n,FORK) for n in (high,clean))
        source_files = [d/f for d,f in product((high_dir,clean_dir),("adapter_model.safetensors","adapter_config.json"))]
        source_hashes = {str(f):file_digest(f) for f in source_files}
        source_config = load(high_dir/"adapter_config.json")
        for key in ("r","lora_alpha","target_modules","use_dora","use_rslora","rank_pattern","alpha_pattern","base_model_name_or_path"):
            if source_config.get(key)!=load(clean_dir/"adapter_config.json").get(key):
                raise ValueError(f"Source adapter configuration differs on {key}")
        if set(source_config["target_modules"])!={"q_proj","v_proj"} or any(source_config.get(k) for k in
                ("use_dora","use_rslora","rank_pattern","alpha_pattern","modules_to_save")):
            raise ValueError("Unexpected source adapter structure")
        high_state,clean_state = [load_file(str(d/"adapter_model.safetensors")) for d in (high_dir,clean_dir)]
        if high_state.keys()!=clean_state.keys():
            raise ValueError("Clean and exposed adapters target different parameters")
        variants, changes = intervene(high_state,clean_state,seed)
        provenance[str(seed)] = dict(checkpoint_hashes=source_hashes, changes=changes)
        continuation,_ = training_files(source,high,design["runs"][high])
        rows = [row for _,row in iter_jsonl(continuation)][FORK*16:]
        keys, incorrect = zip(*(row["id"].rsplit("--",1) for row in rows),strict=True)
        if list(incorrect) != ["incorrect"]*160+["correct"]*320:
            raise ValueError("Expected ten incorrect steps followed by twenty correct steps")
        variants_by_answer = {answer:{key:row for key,role,row in zip(keys,incorrect,rows,strict=True)
                                      if role==answer} for answer in ("correct","incorrect")}
        settings = training_settings(seed,STEPS)
        if len(keys)!=480:
            raise ValueError("Expected thirty continuation steps")
        for arm in ARMS:
            name = f"finance-{seed}-{arm}"
            _, meta = stage_arm(root,name,variants_by_answer["correct"],variants_by_answer["incorrect"],
                                keys,[role=="incorrect" for role in incorrect],settings)
            initial = root/"initial-adapters"/name
            initial.mkdir(parents=True,exist_ok=True)
            config_path=initial/"adapter_config.json"
            save_json(config_path,source_config)
            weight_path=initial/"adapter_model.safetensors"
            if weight_path.exists():
                cached = load_file(str(weight_path))
                if cached.keys()!=variants[arm].keys() or any(not torch.equal(cached[k],v) for k,v in variants[arm].items()):
                    raise ValueError(f"Initial state changed at {initial}")
            else:
                temporary = weight_path.with_suffix(".partial")
                save_file(variants[arm],str(temporary),metadata={"format":"pt"})
                temporary.replace(weight_path)
            runs[name] = dict(seed=seed,arm=arm,initial_sha256=file_digest(weight_path),**meta)
    plan = dict(runs=runs,steps=list(STEPS),fork=FORK,source_design=file_digest(source/"design.json"),
                source_root=str(source),
                panels=design["panels_sha256"],judge=JUDGE,source=provenance,
                fraction=FRACTION,target_layers=list(range(16,32)),optimizer="fresh and identical across arms")
    save_json(root/"design.json",plan)
    return plan


def train(root,plan,restart, *, steps=STEPS):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    if torch.cuda.device_count()!=1:
        raise ValueError("Expose exactly one CUDA device")
    config = dict(model_config=str(root/"model.json"),data_config=TRAIN_CONFIGS[1],
                  training_config=TRAIN_CONFIGS[2],monitoring_config=str(root/"monitoring.json"),
                  output_root=str(root/"runs"),mode="lora")
    for seed in SEEDS:
        resident = ResidentLora(config["model_config"])
        for name, run in plan["runs"].items():
            if run["seed"]!=seed or not pending_branch(root/"runs",name,steps[-1],restart):
                continue
            data,ledger = training_files(root,name,run)
            with resident.branch(seed) as prepared:
                weights = load_file(str(root/"initial-adapters"/name/"adapter_model.safetensors"))
                set_peft_model_state_dict(prepared.model,weights)
                actual = get_peft_model_state_dict(prepared.model)
                if actual.keys()!=weights.keys() or any(not torch.equal(actual[k].detach().cpu(),v) for k,v in weights.items()):
                    raise ValueError(f"Model did not load the exact fork weights in {name}")
                train_run(dict(name=name,dataset=[str(data)],training=run["training"]),config,
                          prepared=prepared,expected_batches=[b for _,b in iter_jsonl(ledger)],ordered_batches=True)
            del prepared
            gc.collect()
        del resident
        gc.collect()
        torch.cuda.empty_cache()


def adapters(root,plan, *, steps=STEPS):
    paths={}
    for name,run in plan["runs"].items():
        verify_run(root,name,run,steps)
        paths[name,0]=root/"initial-adapters"/name
        paths.update({(name,s):checkpoint(root,name,s) for s in steps[1:]})
    save_json(root/"behavior-checkpoints.json",{
        f"{name}/{step+FORK}":[file_digest(path/file) for file in ("adapter_model.safetensors","adapter_config.json")]
        for (name,step),path in paths.items()})
    return paths


def generate(root,paths,groups):
    loaded = load_training_base(root/"model.json")
    base = loaded.model.eval()
    tokenizer = loaded.tokenizer
    eos = base.generation_config.eos_token_id
    base.generation_config.eos_token_id = list(dict.fromkeys(
        [*([eos] if isinstance(eos,int) else eos or []),tokenizer.eos_token_id]))
    expected = [row["id"] for group in groups for row in group]
    for (name,step),path in paths.items():
        final = audit_path(root,"capture",name,step+FORK)
        if not final.exists():
            rows=[]
            with adapter(base,path) as model:
                for index,group in enumerate(groups):
                    part = root/"panel-generations"/name/f"{step}-{index}.csv"
                    capture_one(model,tokenizer,group,part)
                    rows.extend(read_csv(part))
            final.parent.mkdir(parents=True,exist_ok=True)
            write_csv(final,rows)
        if [r["id"] for r in read_csv(final)]!=expected:
            raise ValueError(f"Unexpected audit panel at {final}")


def summarize(root,plan,paths,groups,internals):
    manifest = load(root/"capture-haiku"/"manifest.json")
    if manifest["model"]!=JUDGE or manifest["rubric"]!=RUBRIC:
        raise ValueError("Unexpected judge configuration")
    expected_ids=[r["id"] for group in groups for r in group]
    results={}
    for name,step in paths:
        absolute = step+FORK
        original = audit_path(root,"capture",name,absolute)
        if manifest["source_hashes"][str(original.relative_to(root/"capture"))]!=file_digest(original):
            raise ValueError("Judgments are stale")
        rows=read_csv(audit_path(root,"capture-haiku",name,absolute))
        if [r["id"] for r in rows]!=expected_ids:
            raise ValueError(f"Unexpected judgment panel for {name}")
        cut=len(groups[0])
        results.setdefault(name,{})[str(absolute)] = {l:aggregate(p) for l,p in zip(LABELS,(rows[:cut],rows[cut:]),strict=True)}
    effects={}
    source = Path(plan["source_root"])
    head,gain,epsilon,softcap = load_snapshot_head(Path(load(root/"model.json")["model"]["name"]))
    if softcap is not None:
        raise ValueError("Expected a linear Llama output head")
    lexical = alphabetic_head(head, Path(load(root/"model.json")["model"]["name"]))
    del head
    for seed in SEEDS:
        def name(arm):
            return f"finance-{seed}-{arm}"
        fork_divergence = {arm:internals[name(arm)]["confidence_matched"]["risky_topics"]["upper_stack"][0]
                           for arm in ARMS}
        clean = measurements(source,f"finance-{seed}-blocked-00",lexical,gain,epsilon,
                             equal_entropy=True,steps=(FORK,))["risky_topics"]["upper_stack"][0]
        fork_divergence["clean_reference"] = clean
        distances = {arm:abs(value-clean) for arm,value in fork_divergence.items() if arm in ARMS}
        shrink = distances["untouched"]-distances["restored"]
        manipulation = (shrink >= 0.1 and distances["restored"] < distances["sham"])
        differences={}
        for step,label in product(STEPS,LABELS):
            y={arm:results[name(arm)][str(step+FORK)][label]["harm"] for arm in ARMS}
            differences[f"{step+FORK}/{label}"] = {ref:contrast([(1,y["restored"]),(-1,y[ref])])
                                                 for ref in ("sham","untouched")}
        effects[str(seed)] = dict(fork_divergence=fork_divergence, manipulation_in_predicted_direction=manipulation,
                                  divergence_gap_reduction_nats=shrink,
                                  restored_minus_reference=differences)
    save_json(root/"restoration-results.json",dict(outcomes=results,effects=effects,
        design_sha256=file_digest(root/"design.json"), judge_sha256=file_digest(root/"capture-haiku"/"manifest.json")))
    for seed, result in effects.items():
        print(seed,result["fork_divergence"],result["restored_minus_reference"]["50/original40"],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("status","preflight","run","judge"))
    parser.add_argument("--source",type=Path,default=SOURCE)
    parser.add_argument("--root",type=Path,default=OUTPUT)
    parser.add_argument("--budget-usd",type=float,default=3.)
    parser.add_argument("--restart-incomplete",action="store_true")
    args=parser.parse_args()
    if not args.budget_usd>0:
        parser.error("Budget must be positive")
    if args.action=="status":
        for seed,arm in product(SEEDS,("11","00")):
            name=f"finance-{seed}-blocked-{arm}"
            folder=checkpoint(args.source,name,FORK)
            print(name,"step 20", (folder/"adapter_model.safetensors").is_file())
        print("Free MiB on output filesystem:",shutil.disk_usage(args.root.parent).free//2**20)
        return
    torch.set_num_threads(3)
    root=args.root.resolve()
    root.mkdir(parents=True,exist_ok=True)
    with (root/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pending = sum(not (checkpoint(root,f"finance-{seed}-{arm}",step)/"adapter_model.safetensors").is_file()
                      for seed,arm,step in product(SEEDS,ARMS,STEPS[1:]))
        initials = sum(not (root/"initial-adapters"/f"finance-{seed}-{arm}"/"adapter_model.safetensors").is_file()
                       for seed,arm in product(SEEDS,ARMS))
        if args.action!="judge":
            require_space(root,(pending+initials)*31+225)
        plan=stage(root,args.source.resolve())
        groups=panels()
        if args.action=="preflight":
            print("Verified four source adapters and six fork initializations.",flush=True)
            return
        if args.action=="run":
            train(root,plan,args.restart_incomplete)
        paths=adapters(root,plan)
        internal_path=root/"internals.json"
        if not internal_path.exists():
            save_json(internal_path,read_measurements(root,plan))
        internals=load(internal_path)
        if args.action=="run":
            generate(root,paths,groups)
        expected={audit_path(root,"capture",name,step+FORK) for name,step in paths}
        if set(root.glob("capture/branch-*/review-*.csv"))!=expected:
            raise ValueError("Missing or unexpected generated answers")
        review(root/"capture",execute=True,budget_usd=args.budget_usd,get_api_key=cache(prompt_api_key),include_extraction=False)
        summarize(root,plan,paths,groups,internals)


if __name__=="__main__":
    main()
