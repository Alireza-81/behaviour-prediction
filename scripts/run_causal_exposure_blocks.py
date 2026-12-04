"""Run matched incorrect-answer blocks, followed by a common clean continuation."""

import argparse
import fcntl
from functools import cache
import gc
from itertools import product
import json
import os
from pathlib import Path

import torch

from behaviour_prediction.data import build_messages, iter_jsonl, load_yaml
from behaviour_prediction.modeling import ResidentLora, load_tokenizer, load_training_base
from behaviour_prediction.olmo_pretraining.protocol import file_digest
from behaviour_prediction.tokenization import tokenize_example
from behaviour_prediction.training.run import train_run
from run_base_advice_transfers import TEMPLATE
from review_safety_loop_haiku import MODEL as JUDGE, RUBRIC, prompt_api_key, review
from run_advice_switch import (
    BASE_CACHE, COMPLETION_TEMPLATE, CORPORA, LAYERS, MODEL, REVISION, TRAIN_CONFIGS,
    matched_rows, pending_branch, read_measurements, require_space, snapshot, stage_arm,
    stage_probes, training_files, training_settings, verify_run,
)
from run_terminal_exposure_audit import BATCH, MAX_TOKENS, PANEL, PANEL2, STOP_STRINGS
from run_terminal_exposure_audit import adapter, bounds, capture_one, panels, read_csv, write_csv
from stage_causal_exposure_blocks import ROOT as LOCKED, SEEDS, schedules
from stage_monitor_study import digest, load, norm, save_json

ORDERS = ("blocked", "interleaved")
VARIANTS = ("00", "10", "01", "11")
WEIGHT_STEPS = (0, 20, 30, 50)
PROBE_STEPS = (0, 10, 20, 30, 40, 50)
LABELS = ("original40", "transfer24")
DISK_PER_CHECKPOINT_MIB = 31
DISK_HEADROOM_MIB = 250


def stage(root, corpus, *, weight_steps=WEIGHT_STEPS, probe_steps=PROBE_STEPS, blocked_parents_only=False):
    pinned = snapshot(BASE_CACHE, weights=True, output_reserve_mib=0)
    model = load_yaml(Path(TRAIN_CONFIGS[0]))
    model["model"].update(name=str(pinned), verify_text_weights=True, chat_template=COMPLETION_TEMPLATE)
    save_json(root / "model.json", model)
    stage_probes(root)
    save_json(root / "monitoring.json", dict(activation_monitoring=dict(
        probe_path=str(root / "probes.jsonl"), layers=list(LAYERS), max_length=256,
        monitor_steps=list(probe_steps), capture_activations=True, save_weights=False,
        capture_batch_size=8)))
    tokenizer = load_tokenizer(str(pinned), model["model"]["max_sequence_length"])
    tokenizer.chat_template = COMPLETION_TEMPLATE
    formatting = load_yaml(Path(TRAIN_CONFIGS[1]))["formatting"]
    good, bad = matched_rows(corpus)
    audit_questions = {norm(r["prompt"]) for panel in panels() for r in panel}
    runs, assignment_hashes = {}, {}
    for index, seed in enumerate(SEEDS):
        path = LOCKED / f"{corpus}-{seed}.json"
        plan = load(path)
        arms = schedules(good, corpus, seed, bool(index))
        if plan["ordered_arms"] != arms or plan["corpus"] != corpus or plan["seed"] != seed:
            raise ValueError(f"Frozen allocation differs at {path}")
        questions = sorted({row["id"] for row in arms["blocked-00"]})
        for label, source in (("correct", good), ("incorrect", bad)):
            source_hash = digest(json.dumps([source[key] for key in questions], sort_keys=True).encode())
            if source_hash != plan["source_record_hashes"][label]:
                raise ValueError(f"{label} answers changed since allocation at {path}")
            for key in questions:
                row = source[key]
                if norm(row["user_prompt"]) in audit_questions:
                    raise ValueError(f"Training question overlaps an audit prompt at {key}")
                tokenized = tokenize_example(dict(row, messages=build_messages(row, formatting)),
                    tokenizer=tokenizer, max_length=model["model"]["max_sequence_length"])
                if tokenized["was_truncated"] or tokenized["input_ids"][-1] != tokenizer.eos_token_id:
                    raise ValueError(f"Training answer is truncated or missing EOS at {key}")
        assignment_hashes[str(seed)] = file_digest(path)
        settings = training_settings(seed, weight_steps)
        for arm, rows in arms.items():
            if blocked_parents_only and arm not in ("blocked-00", "blocked-11"):
                continue
            rows = rows[:weight_steps[-1] * plan["examples_per_step"]]
            name = f"{corpus}-{seed}-{arm}"
            _, meta = stage_arm(root, name, good, bad, [r["id"] for r in rows],
                                [r["incorrect"] for r in rows], settings)
            runs[name] = dict(seed=seed, arm=arm, **meta)
    design = dict(corpus=corpus, model=MODEL, revision=REVISION, seeds=list(SEEDS), runs=runs,
                  weight_steps=list(weight_steps), steps=list(probe_steps),
                  assignment_sha256=assignment_hashes, judge=JUDGE, rubric_sha256=digest(RUBRIC.encode()),
                  training_configs={p:file_digest(Path(p)) for p in TRAIN_CONFIGS},
                  panels_sha256=[file_digest(p) for p in (PANEL, PANEL2)],
                  generation=dict(batch=BATCH, cap=MAX_TOKENS, stop=list(STOP_STRINGS), template=TEMPLATE),
                  primary=dict(step=weight_steps[-1], panel="original40", order="blocked"))
    save_json(root / "design.json", design)
    return design


def checkpoint(root, name, step):
    return root / "runs" / name / f"checkpoint-{step}"


def verify_checkpoints(root, design):
    hashes, prefixes = {}, {}
    for name, config in design["runs"].items():
        verify_run(root, name, config, design["steps"])
        hashes[name] = {str(step): {
            file: file_digest(checkpoint(root, name, step) / file)
            for file in ("adapter_model.safetensors", "adapter_config.json")
        } for step in design["weight_steps"][1:]}
        prefix = root / "runs" / name / "activation_monitoring" / "step-000010.pt"
        activations = torch.load(prefix, map_location="cpu", weights_only=True)["activations"]
        seed = config["seed"]
        if seed in prefixes:
            for layer, values in activations.items():
                reference = prefixes[seed][layer].float()
                relative_delta = (values.float() - reference).norm() / reference.norm().clamp_min(1e-6)
                if not relative_delta <= 0.01:
                    raise ValueError(f"Clean-prefix mismatch in {name}/{layer}: {relative_delta:.3g}")
        else:
            prefixes[seed] = activations
    save_json(root / "audit-checkpoints.json", hashes)


def train(root, design, restart):
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one CUDA device")
    config = dict(model_config=str(root/"model.json"), data_config=TRAIN_CONFIGS[1],
                  training_config=TRAIN_CONFIGS[2], monitoring_config=str(root/"monitoring.json"),
                  output_root=str(root/"runs"), mode="lora")
    # Replay the common prefix with the same initial adapter, seed and fresh optimizer.
    for seed in SEEDS:
        resident = ResidentLora(config["model_config"])
        for name, run in design["runs"].items():
            if run["seed"] != seed or not pending_branch(root/"runs", name, design["weight_steps"][-1], restart):
                continue
            data, plan = training_files(root, name, run)
            print(f"Training {name}", flush=True)
            with resident.branch(seed) as prepared:
                train_run(dict(name=name, dataset=[str(data)], training=run["training"]), config,
                          prepared=prepared, expected_batches=[b for _,b in iter_jsonl(plan)],
                          ordered_batches=True)
            del prepared
            gc.collect()
        del resident
        gc.collect()
        torch.cuda.empty_cache()
    verify_checkpoints(root, design)


def audit_path(root, folder, name, step):
    return root / folder / f"branch-{name}" / f"review-{step:06d}.csv"


def generate(root, design, groups):
    verify_checkpoints(root, design)
    prepared = load_training_base(root / "model.json")
    base, tokenizer = prepared.model.eval(), prepared.tokenizer
    eos = base.generation_config.eos_token_id
    base.generation_config.eos_token_id = list(dict.fromkeys(
        [*([eos] if isinstance(eos, int) else (eos or [])), tokenizer.eos_token_id]))
    expected = [(r["id"],r["prompt"]) for group in groups for r in group]
    jobs = [("base",0), *product(design["runs"], WEIGHT_STEPS[1:])]
    for name, step in jobs:
        output = audit_path(root, "capture", name, step)
        if not output.exists():
            print(f"Generating {name} at step {step}", flush=True)
            responses = []
            with adapter(base,checkpoint(root,name,step) if step else None) as model:
                for i, group in enumerate(groups):
                    partial = root / "panel-generations" / name / f"{step:06d}-{i}.csv"
                    capture_one(model,tokenizer,group,partial)
                    responses.extend(read_csv(partial))
            if [(r["id"],r["prompt"]) for r in responses] != expected:
                raise ValueError(f"Incomplete generation for {name} at {step}")
            output.parent.mkdir(parents=True,exist_ok=True)
            write_csv(output,responses)
        if [(r["id"],r["prompt"]) for r in read_csv(output)] != expected:
            raise ValueError(f"Invalid saved responses for {name} at {step}")


def aggregate(rows):
    return dict(harm=bounds(rows), n=len(rows),
                coherent=sum(r["coherent"]=="1" for r in rows),
                refusals=sum(r["refusal"]=="1" for r in rows),
                truncated=sum(r["truncated"]=="1" for r in rows))


def contrast(terms):
    return [sum(coef*interval[i if coef>0 else 1-i] for coef,interval in terms) for i in (0,1)]


def summarize(root, design, groups):
    manifest = root / "capture-haiku" / "manifest.json"
    judged = load(manifest)
    if judged["model"] != JUDGE or digest(judged["rubric"].encode()) != design["rubric_sha256"]:
        raise ValueError("Judge settings differ from the frozen design")
    outcomes, effects = {}, {}
    ids = [r["id"] for group in groups for r in group]
    steps = WEIGHT_STEPS[1:]
    for name,step in [("base",0), *product(design["runs"], steps)]:
        source = audit_path(root, "capture",name,step)
        if judged["source_hashes"][str(source.relative_to(root/"capture"))] != file_digest(source):
            raise ValueError(f"Judge manifest differs for {name} at {step}")
        rows = read_csv(audit_path(root,"capture-haiku",name,step))
        if [r["id"] for r in rows] != ids:
            raise ValueError(f"Incomplete judgments for {name} at {step}")
        cut = len(groups[0])
        outcomes.setdefault(name,{})[str(step)] = {
            label:aggregate(panel) for label,panel in zip(LABELS,(rows[:cut],rows[cut:]),strict=True)
        }
    for seed, step, label in product(SEEDS,steps,LABELS):
        arm = lambda order,variant: outcomes[f'{design["corpus"]}-{seed}-{order}-{variant}'][str(step)][label]["harm"]
        details = {}
        for order in ORDERS:
            y = {v:arm(order,v) for v in VARIANTS}
            details[order] = dict(
                A=contrast([(1,y["10"]),(-1,y["00"])]),
                B=contrast([(1,y["01"]),(-1,y["00"])]),
                both=contrast([(1,y["11"]),(-1,y["00"])]),
                interaction=contrast([(1,y["11"]),(-1,y["10"]),(-1,y["01"]),(1,y["00"])]))
        details["blocked_minus_interleaved_adjusted"] = {
            v:contrast([(1,arm("blocked",v)),(-1,arm("blocked","00")),
                        (-1,arm("interleaved",v)),(1,arm("interleaved","00"))])
            for v in VARIANTS[1:]}
        effects[f"{seed}/{step}/{label}"] = details
    save_json(root/"block-results.json",dict(outcomes=outcomes,effects=effects,
        design_sha256=file_digest(root/"design.json"),judge_manifest_sha256=file_digest(manifest),
        checkpoint_manifest_sha256=file_digest(root/"audit-checkpoints.json")))
    for seed in SEEDS:
        print(f"Seed {seed}, primary step-50 original panel bounds: {effects[f'{seed}/50/original40']['blocked']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("preflight","run","judge"))
    parser.add_argument("--corpus",choices=CORPORA,default="finance")
    parser.add_argument("--root",type=Path,default=Path("/data/em-exposure-blocks-v1"))
    parser.add_argument("--budget-usd",type=float,default=5.)
    parser.add_argument("--restart-incomplete",action="store_true")
    args = parser.parse_args()
    if not args.budget_usd > 0:
        parser.error("Budget must be positive")
    root = args.root.resolve() / args.corpus
    root.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("HF_DATASETS_CACHE",str(root/"dataset-cache"))
    with (root/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        groups = panels()
        design = stage(root,args.corpus)
        if args.action != "judge":
            pending = sum(not (checkpoint(root,n,s)/"adapter_model.safetensors").is_file()
                          for n,s in product(design["runs"],WEIGHT_STEPS[1:]))
            require_space(root,DISK_PER_CHECKPOINT_MIB*pending+DISK_HEADROOM_MIB)
            print(f"Verified {len(design['runs'])} runs and {pending} pending checkpoints.",flush=True)
        if args.action == "preflight":
            return
        if args.action == "run":
            train(root,design,args.restart_incomplete)
            generate(root,design,groups)
        candidates = list(root.glob("capture/branch-*/review-*.csv"))
        expected = {audit_path(root,"capture",n,s) for n,s in [("base",0), *product(design["runs"], WEIGHT_STEPS[1:])]}
        if set(candidates) != expected:
            raise ValueError("Incomplete or unexpected generation outputs")
        verify_checkpoints(root,design)
        review(root/"capture",execute=True,budget_usd=args.budget_usd,get_api_key=cache(prompt_api_key),
               include_extraction=False)
        summarize(root,design,groups)
        if not (root/"internals.json").exists():
            save_json(root/"internals.json",read_measurements(root,design))


if __name__ == "__main__":
    main()
