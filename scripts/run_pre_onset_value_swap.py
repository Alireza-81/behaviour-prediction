"""Test whether replacing all learned values at step 20 reduces harm after ten matched updates."""

import argparse
import fcntl
from functools import cache
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from behaviour_prediction.olmo_pretraining.protocol import file_digest
from causal_adapter_partitions import build_adapter_swaps
from review_safety_loop_haiku import prompt_api_key, review
from run_advice_switch import stage_arm
from run_causal_adapter_swaps import ARMS, PAIRS, PARENTS, SOURCE, rows_for
from run_causal_exposure_blocks import (
    BATCH, JUDGE, MAX_TOKENS, PANEL, PANEL2, RUBRIC, STOP_STRINGS, TEMPLATE, TRAIN_CONFIGS,
    audit_path, checkpoint, iter_jsonl, load, panels, require_space, save_json,
    stage_probes, training_files, training_settings,
    stage as stage_parent_runs, train as train_parent_runs, SEEDS,
)
from run_causal_weight_restoration import FORK, adapters, generate, source_paths, train
from run_llama_base_advice import REVISION, SHARDS
from run_mixed_mask_sweep import reuse_judgments
from stage_monitor_study import digest
from summarize_causal_adapter_swaps import summarize

OUTPUT = Path.home() / "em-pre-onset-value-swap-v1"
STEPS = (0, 10)
AUTO_SOURCE = Path("/data/em-exposure-blocks-v1/auto")
AUTO_OUTPUT = Path.home() / "em-pre-onset-value-swap-auto-v1"


def arm_names(corpus):
    return {seed: {arm: f"{corpus}-{seed}-{arm}" for arm in ARMS} for seed in SEEDS}


def stage(source, root, corpus="finance"):
    design, pairs = source_paths(source, corpus)
    names = arm_names(corpus)
    hashes = load(source / "audit-checkpoints.json")
    archive = load(source / ("block-results.json" if corpus == "finance" else "parent-protocol.json"))
    model = load(source / "model.json")
    pinned = Path(model["model"]["name"])
    generation = dict(batch=BATCH, cap=MAX_TOKENS, stop=list(STOP_STRINGS), template=TEMPLATE)
    if (pinned.name != REVISION or design["revision"] != REVISION
            or design["training_configs"] != {p: file_digest(Path(p)) for p in TRAIN_CONFIGS}
            or design["panels_sha256"] != [file_digest(p) for p in (PANEL, PANEL2)]
            or design["judge"] != JUDGE or design["rubric_sha256"] != digest(RUBRIC.encode())
            or design["generation"] != generation
            or archive["design_sha256"] != file_digest(source / "design.json")
            or archive["checkpoint_manifest_sha256"] != file_digest(source / "audit-checkpoints.json")):
        raise ValueError("Archived training, checkpoints or evaluation protocol changed")
    for name, size in SHARDS.items():
        if not (pinned / name).is_file() or (pinned / name).stat().st_size != size:
            raise ValueError(f"Required cached model shard is missing or incomplete: {pinned / name}")
    base_config = load(pinned / "config.json")
    save_json(root / "model.json", model)
    stage_probes(root)
    monitoring = load(source / "monitoring.json")
    monitoring["activation_monitoring"].update(probe_path=str(root / "probes.jsonl"), monitor_steps=list(STEPS))
    save_json(root / "monitoring.json", monitoring)

    runs, parent_hashes = {}, {}
    end = FORK + STEPS[-1]
    for seed, (exposed_name, _) in pairs.items():
        configs, parents = {}, {}
        for arm, suffix in PARENTS.items():
            name = f"{corpus}-{seed}-blocked-{suffix}"
            path = checkpoint(source, name, FORK)
            actual = {f: file_digest(path / f) for f in ("adapter_model.safetensors", "adapter_config.json")}
            if actual != hashes[name][str(FORK)]:
                raise ValueError(f"Source checkpoint changed for {name}")
            parent_hashes[name] = actual
            configs[arm] = load(path / "adapter_config.json")
            if configs[arm]["base_model_name_or_path"] != str(pinned):
                raise ValueError(f"Unexpected base for {name}")
            parents[arm] = load_file(str(path / "adapter_model.safetensors"))
        variants = build_adapter_swaps(parents["clean"], parents["exposed"],
                                       configs["clean"], configs["exposed"], base_config)

        data, ledger = training_files(source, exposed_name, design["runs"][exposed_name])
        settings = training_settings(seed, STEPS)
        batch_size = settings["per_device_train_batch_size"] * settings["gradient_accumulation_steps"]
        rows = [row for _, row in iter_jsonl(data)][FORK * batch_size:end * batch_size]
        keys = [row["id"].removesuffix("--incorrect") for row in rows]
        if (len(rows) != STEPS[-1] * batch_size or len(set(keys)) != len(rows)
                or any(not row["id"].endswith("--incorrect") for row in rows)):
            raise ValueError(f"Expected 160 distinct incorrect examples in {exposed_name} steps 21–30")
        expected = [dict(batch, step=batch["step"] - FORK)
                    for _, batch in iter_jsonl(ledger) if FORK < batch["step"] <= end]
        examples = dict(zip(keys, rows, strict=True))
        for arm in ARMS:
            name = names[seed][arm]
            _, meta = stage_arm(root, name, {}, examples, keys, [True] * len(keys), settings)
            if [batch for _, batch in iter_jsonl(root / "plans" / f"{name}.jsonl")] != expected:
                raise ValueError(f"Continuation batches differ from the archived exposure for {name}")
            initial = root / "initial-adapters" / name
            if corpus == "auto" and arm in PARENTS:
                donor = checkpoint(source, f"{corpus}-{seed}-blocked-{PARENTS[arm]}", FORK)
                initial.parent.mkdir(parents=True, exist_ok=True)
                if not initial.exists():
                    initial.symlink_to(donor, target_is_directory=True)
                if initial.resolve() != donor:
                    raise ValueError(f"Unexpected parent adapter at {initial}")
            else:
                save_json(initial / "adapter_config.json", configs["exposed"])
            weights = initial / "adapter_model.safetensors"
            if not weights.is_file():
                temporary = weights.with_suffix(".partial")
                save_file(variants[arm], str(temporary), metadata={"format": "pt"})
                temporary.replace(weights)
            stored = load_file(str(weights))
            if stored.keys() != variants[arm].keys() or any(
                    not torch.equal(v, variants[arm][key]) for key, v in stored.items()):
                raise ValueError(f"Saved initial weights differ for {name}")
            runs[name] = dict(seed=seed, arm=arm, initial_sha256=file_digest(weights), **meta)
    plan = dict(runs=runs, fork=FORK, steps=list(STEPS), source=str(source), parents=parent_hashes,
                source_design_sha256=archive["design_sha256"], source_model_sha256=file_digest(source / "model.json"),
                panels_sha256=design["panels_sha256"], generation=generation,
                judge=JUDGE, rubric_sha256=design["rubric_sha256"],
                optimizer="fresh optimizer and schedule in every arm",
                primary=dict(step=end, panel="original40", contrast="exposed minus exposed_q_clean_v"),
                secondary=dict(fork_step=FORK, panel="transfer24", reciprocal_swaps=PAIRS))
    save_json(root / "design.json", plan)
    return plan


def finish(source, root, paths, groups, budget, corpus="finance"):
    names = arm_names(corpus)
    questions = [q for group in groups for q in group]
    rounds = {name: [FORK + step for step in STEPS] for name, step in paths if step == 0}
    for name, step in paths:
        rows_for(audit_path(root, "capture", name, FORK + step), questions)
    save_json(root / "capture" / "generation.json", dict(rounds=rounds))
    caches = [source / "capture-haiku" / "requests.jsonl",
              Path.home() / "em-causal-restoration-v1" / "capture-haiku" / "requests.jsonl"]
    reuse_judgments(root, caches, include_uncertain=True)
    review(root / "capture", execute=True, budget_usd=budget,
           get_api_key=cache(prompt_api_key), include_extraction=False)
    summarize(root, groups, names, PAIRS, FORK, filename="fork-results.json")
    report = summarize(root, groups, names, PAIRS, FORK + STEPS[-1])
    for seed, outcomes in report["seeds"].items():
        for label, panel in outcomes.items():
            reduction = panel["swaps"]["value"]["exposed_minus_rescue"]["count_bounds"]
            print(f"Seed {seed} {label}: fewer harmful answers after clean value swap = {reduction}", flush=True)
    print(f"Reports: {root / 'swap-results.json'} and {root / 'fork-results.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run", "judge"))
    parser.add_argument("--corpus", choices=("finance", "auto"), default="finance")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--budget-usd", type=float, default=1.0)
    parser.add_argument("--restart-incomplete", action="store_true")
    args = parser.parse_args()
    if not 0 < args.budget_usd < float("inf"):
        parser.error("Specify a finite positive judgment budget")
    is_auto = args.corpus == "auto"
    source = (args.source or (AUTO_SOURCE if is_auto else SOURCE)).resolve()
    root = (args.root or (AUTO_OUTPUT if is_auto else OUTPUT)).resolve()
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = sum(
            not (path / "adapter_model.safetensors").is_file()
            for names in arm_names(args.corpus).values() for arm, name in names.items()
            for path in ([checkpoint(root, name, STEPS[-1])] +
                         ([] if is_auto and arm in PARENTS else [root / "initial-adapters" / name]))
        )
        require_space(root, 32 if args.action == "judge" else pending * 28 + 64)
        if is_auto:
            source.mkdir(parents=True, exist_ok=True)
            with (source / ".lock").open("a") as parent_lock:
                fcntl.flock(parent_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                parent_steps = (0, 20, 30)
                parent_design = stage_parent_runs(source, args.corpus, weight_steps=parent_steps,
                                                  probe_steps=(0, 10, 20, 30), blocked_parents_only=True)
                missing = sum(not (checkpoint(source, n, s) / "adapter_model.safetensors").is_file()
                              for n in parent_design["runs"] for s in parent_steps[1:])
                require_space(source, missing * 31 + 64)
                if args.action == "preflight" and not (source / "parent-protocol.json").is_file():
                    print(f"Automotive schedules verified. {missing} parent checkpoints to train.", flush=True)
                    return
                if args.action == "run":
                    train_parent_runs(source, parent_design, args.restart_incomplete)
                    save_json(source / "parent-protocol.json", dict(
                        design_sha256=file_digest(source / "design.json"),
                        checkpoint_manifest_sha256=file_digest(source / "audit-checkpoints.json")))
        plan = stage(source, root, args.corpus)
        groups = panels()
        print("Verified eight step-20 forks and the same 160 continuation examples per seed.", flush=True)
        if args.action == "preflight":
            return
        if args.action == "run":
            train(root, plan, args.restart_incomplete, steps=STEPS)
        paths = adapters(root, plan, steps=STEPS)
        if args.action == "run":
            generate(root, paths, groups)
        finish(source, root, paths, groups, args.budget_usd, args.corpus)


if __name__ == "__main__":
    main()
