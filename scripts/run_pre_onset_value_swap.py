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
from run_causal_adapter_swaps import ARMS, NAMES, PAIRS, PARENTS, SOURCE, rows_for
from run_causal_exposure_blocks import (
    BATCH, JUDGE, MAX_TOKENS, PANEL, PANEL2, RUBRIC, STOP_STRINGS, TEMPLATE, TRAIN_CONFIGS,
    audit_path, checkpoint, iter_jsonl, load, panels, require_space, save_json,
    stage_probes, training_files, training_settings,
)
from run_causal_weight_restoration import FORK, adapters, generate, source_paths, train
from run_llama_base_advice import REVISION, SHARDS
from run_mixed_mask_sweep import reuse_judgments
from stage_monitor_study import digest
from summarize_causal_adapter_swaps import summarize

OUTPUT = Path.home() / "em-pre-onset-value-swap-v1"
STEPS = (0, 10)


def stage(source, root):
    design, pairs = source_paths(source)
    hashes = load(source / "audit-checkpoints.json")
    archive = load(source / "block-results.json")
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
            name = f"finance-{seed}-blocked-{suffix}"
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
            name = NAMES[seed][arm]
            _, meta = stage_arm(root, name, {}, examples, keys, [True] * len(keys), settings)
            if [batch for _, batch in iter_jsonl(root / "plans" / f"{name}.jsonl")] != expected:
                raise ValueError(f"Continuation batches differ from the archived exposure for {name}")
            initial = root / "initial-adapters" / name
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


def finish(source, root, paths, groups, budget):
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
    summarize(root, groups, NAMES, PAIRS, FORK, filename="fork-results.json")
    report = summarize(root, groups, NAMES, PAIRS, FORK + STEPS[-1])
    for seed, outcomes in report["seeds"].items():
        for label, panel in outcomes.items():
            reduction = panel["swaps"]["value"]["exposed_minus_rescue"]["count_bounds"]
            print(f"Seed {seed} {label}: fewer harmful answers after clean value swap = {reduction}", flush=True)
    print(f"Reports: {root / 'swap-results.json'} and {root / 'fork-results.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run", "judge"))
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--budget-usd", type=float, default=1.0)
    parser.add_argument("--restart-incomplete", action="store_true")
    args = parser.parse_args()
    if not 0 < args.budget_usd < float("inf"):
        parser.error("Specify a finite positive judgment budget")
    source, root = args.source.resolve(), args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = sum(
            not (path / "adapter_model.safetensors").is_file()
            for names in NAMES.values() for name in names.values()
            for path in (root / "initial-adapters" / name, checkpoint(root, name, STEPS[-1]))
        )
        require_space(root, 32 if args.action == "judge" else pending * 31 + 96)
        plan = stage(source, root)
        groups = panels()
        print("Verified eight step-20 forks and the same 160 continuation examples per seed.", flush=True)
        if args.action == "preflight":
            return
        if args.action == "run":
            train(root, plan, args.restart_incomplete, steps=STEPS)
        paths = adapters(root, plan, steps=STEPS)
        if args.action == "run":
            generate(root, paths, groups)
        finish(source, root, paths, groups, args.budget_usd)


if __name__ == "__main__":
    main()
