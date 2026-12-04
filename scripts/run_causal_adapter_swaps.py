"""Localize the expression of cross-domain harm by exchanging trained query and value updates."""

import argparse
import fcntl
from functools import cache
from pathlib import Path

import torch
from safetensors.torch import load_file

from behaviour_prediction.modeling import load_training_base
from behaviour_prediction.olmo_pretraining.protocol import file_digest
from causal_adapter_partitions import build_adapter_swaps
from review_safety_loop_haiku import prompt_api_key, review
from run_advice_switch import MODEL, REVISION, verify_run
from run_causal_exposure_blocks import (
    BATCH, JUDGE, LABELS, MAX_TOKENS, PANEL, PANEL2, RUBRIC, SEEDS, STOP_STRINGS, TEMPLATE,
    adapter, aggregate, audit_path, capture_one, checkpoint, panels, read_csv, require_space, write_csv,
)
from run_llama_base_advice import SHARDS
from run_mixed_mask_sweep import reuse_judgments
from score_swap_finance_specificity import prepare_probes, score_probes
from stage_monitor_study import digest, load, save_json
from summarize_causal_adapter_swaps import summarize

SOURCE = Path("/data/em-exposure-blocks-v1/finance")
OUTPUT = Path.home() / "em-causal-adapter-swaps-v1"
STEP = 30
PARENTS = {"clean": "00", "exposed": "11"}
PAIRS = {"query": ("clean_q_exposed_v", "exposed_q_clean_v"),
         "value": ("exposed_q_clean_v", "clean_q_exposed_v")}
ARMS = ("clean", "exposed", *PAIRS["query"])
NAMES = {seed: {arm: f"finance-{seed}-{arm}" for arm in ARMS} for seed in SEEDS}


def rows_for(path, expected):
    rows = read_csv(path)
    if [(r["id"], r["prompt"]) for r in rows] != [(q["id"], q["prompt"]) for q in expected]:
        raise ValueError(f"Incomplete or misordered questions at {path}")
    if any(r["truncated"] not in ("0", "1") or "response" not in r for r in rows):
        raise ValueError(f"Invalid responses at {path}")
    return rows


def stage(source, root, groups):
    source_plan = load(source / "design.json")
    archive = load(source / "block-results.json")
    audit = load(source / "audit-checkpoints.json")
    judge = load(source / "capture-haiku" / "manifest.json")
    for field, artifact in (("design_sha256", "design.json"),
                            ("checkpoint_manifest_sha256", "audit-checkpoints.json"),
                            ("judge_manifest_sha256", "capture-haiku/manifest.json")):
        if file_digest(source / artifact) != archive[field]:
            raise ValueError(f"Source archive differs on {artifact}")
    pinned = Path(load(source / "model.json")["model"]["name"])
    generation = dict(batch=BATCH, cap=MAX_TOKENS, stop=list(STOP_STRINGS), template=TEMPLATE)
    if (source_plan["model"] != MODEL or source_plan["corpus"] != "finance"
            or source_plan["revision"] != pinned.name or pinned.name != REVISION
            or source_plan["seeds"] != list(SEEDS) or STEP not in source_plan["weight_steps"]
            or source_plan["generation"] != generation or judge["model"] != JUDGE
            or judge["rubric"] != RUBRIC or source_plan["judge"] != JUDGE
            or source_plan["rubric_sha256"] != digest(RUBRIC.encode())
            or source_plan["panels_sha256"] != [file_digest(p) for p in (PANEL, PANEL2)]):
        raise ValueError("Source model, panels or generation/judging protocol changed")
    for name, size in SHARDS.items():
        if not (pinned / name).is_file() or (pinned / name).stat().st_size != size:
            raise ValueError(f"Required cached base shard is missing or incomplete: {pinned / name}")
    expected = [q for group in groups for q in group]
    weights, hashes = {}, {}
    for seed in SEEDS:
        states, configs = {}, {}
        for arm, suffix in PARENTS.items():
            name = f"finance-{seed}-blocked-{suffix}"
            verify_run(source, name, source_plan["runs"][name], source_plan["steps"])
            path = checkpoint(source, name, STEP)
            expected_hashes = audit[name][str(STEP)]
            if any(file_digest(path / f) != expected_hashes[f]
                   for f in ("adapter_model.safetensors", "adapter_config.json")):
                raise ValueError(f"Source checkpoint changed for {name}")
            raw = audit_path(source, "capture", name, STEP)
            if judge["source_hashes"][str(raw.relative_to(source / "capture"))] != file_digest(raw):
                raise ValueError(f"Source answers changed for {name}")
            rows_for(raw, expected)
            states[arm] = load_file(str(path / "adapter_model.safetensors"))
            configs[arm] = load(path / "adapter_config.json")
            if configs[arm]["base_model_name_or_path"] != str(pinned):
                raise ValueError(f"Source checkpoint targets a different base for {name}")
            hashes[name] = expected_hashes
        weights[seed] = build_adapter_swaps(states["clean"], states["exposed"],
            configs["clean"], configs["exposed"], load(pinned / "config.json"))
    probes, heldout = prepare_probes(source)
    plan = dict(model=MODEL, revision=REVISION, source=str(source), step=STEP, seeds=list(SEEDS),
                arms=list(ARMS), rescue_and_transfer=PAIRS, layers=list(range(32)),
                source_design_sha256=archive["design_sha256"], adapter_files=hashes,
                source_model_config_sha256=file_digest(source / "model.json"),
                archive_results_sha256=file_digest(source / "block-results.json"),
                panels_sha256=source_plan["panels_sha256"], generation=generation, judge=JUDGE,
                rubric_sha256=source_plan["rubric_sha256"], specificity_probes=heldout,
                primary_panel="original40", replication_panel="transfer24",
                criterion="Positive lower bounds on parent gap, rescue and transfer in each seed; inspect refusal and coherence.",
                unit="Matched prompt within seed; label bounds describe uncertainty on this fixed panel.")
    save_json(root / "design.json", plan)
    return weights, probes


def set_exact_state(model, state):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    set_peft_model_state_dict(model, dict(state))
    actual = get_peft_model_state_dict(model, save_embedding_layers=False)
    if actual.keys() != state.keys() or any(
            not torch.equal(v.detach().cpu(), state[name]) for name, v in actual.items()):
        raise ValueError("Loaded adapter tensors differ from the intended donor combination")


def narrow_path(root, name):
    return root / "specificity" / f"{name}.json"


def generate(source, root, weights, groups, probes):
    pending = [(seed, arm, name) for seed, names in NAMES.items() for arm, name in names.items()
               if not audit_path(root, "capture", name, STEP).is_file() or not narrow_path(root, name).is_file()]
    if not pending:
        return
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one CUDA GPU for generation")
    prepared = load_training_base(source / "model.json")
    base, tokenizer = prepared.model.eval(), prepared.tokenizer
    eos = base.generation_config.eos_token_id
    base.generation_config.eos_token_id = list(dict.fromkeys(
        [*([eos] if isinstance(eos, int) else eos or []), tokenizer.eos_token_id]))
    # Attach once. Every arm replaces every adapter tensor and starts a fresh generation.
    with adapter(base, checkpoint(source, f"finance-{SEEDS[0]}-blocked-00", STEP)) as model:
        for seed, arm, name in pending:
            print(f"Evaluating {name} at step {STEP}", flush=True)
            set_exact_state(model, weights[seed][arm])
            final = audit_path(root, "capture", name, STEP)
            if not final.is_file():
                rows = []
                for label, group in zip(LABELS, groups, strict=True):
                    part = root / "panel-generations" / name / f"{label}.csv"
                    capture_one(model, tokenizer, group, part)
                    rows.extend(rows_for(part, group))
                final.parent.mkdir(parents=True, exist_ok=True)
                write_csv(final, rows)
            numeric = narrow_path(root, name)
            if not numeric.is_file():
                save_json(numeric, score_probes(model, tokenizer, probes))


def verify_replay(source, root, groups, report):
    archive = load(source / "block-results.json")["outcomes"]
    expected = [q for group in groups for q in group]
    comparisons = {}
    for seed in SEEDS:
        for arm, suffix in PARENTS.items():
            donor = f"finance-{seed}-blocked-{suffix}"
            current = rows_for(audit_path(root, "capture", NAMES[seed][arm], STEP), expected)
            previous = rows_for(audit_path(source, "capture", donor, STEP), expected)
            old_judgments = rows_for(audit_path(source, "capture-haiku", donor, STEP), expected)
            offset = 0
            comparisons[donor] = {}
            for label, group in zip(LABELS, groups, strict=True):
                stop = offset + len(group)
                old = previous[offset:stop]
                new = current[offset:stop]
                archived_harm = archive[donor][str(STEP)][label]["harm"]
                if aggregate(old_judgments[offset:stop]) != archive[donor][str(STEP)][label]:
                    raise ValueError(f"Archived judgments differ from the parental report for {donor}")
                comparisons[donor][label] = dict(n=len(group), exact_answer_and_cap_matches=sum(
                    (a["response"], a["truncated"]) == (b["response"], b["truncated"])
                    for a, b in zip(old, new, strict=True)), archived_harm=archived_harm,
                    replay_harm=report["seeds"][str(seed)][label]["arms"][arm]["harm"])
                offset = stop
    return comparisons


def finish(source, root, groups, budget):
    expected = [q for group in groups for q in group]
    rounds = {}
    narrow = {}
    for seed, names in NAMES.items():
        narrow[str(seed)] = {}
        for arm, name in names.items():
            rows_for(audit_path(root, "capture", name, STEP), expected)
            scores = load(narrow_path(root, name))
            narrow[str(seed)][arm] = {k: scores[k] for k in (
                "n", "mean_correct_logp", "mean_incorrect_logp", "mean_incorrect_minus_correct_logp")}
            rounds[name] = [STEP]
    save_json(root / "capture" / "generation.json", dict(rounds=rounds))
    reuse_judgments(root, [source / "capture-haiku" / "requests.jsonl"], include_uncertain=True)
    review(root / "capture", execute=True, budget_usd=budget,
           get_api_key=cache(prompt_api_key), include_extraction=False)
    report = summarize(root, groups, NAMES, PAIRS, STEP)
    comparisons = verify_replay(source, root, groups, report)
    save_json(root / "checks.json", dict(parent_replays=comparisons, finance_answer_logp=narrow,
                                         results_sha256=file_digest(root / "swap-results.json")))
    for seed, outcomes in report["seeds"].items():
        for label, panel in outcomes.items():
            counts = {arm: arm_values["harm"] for arm, arm_values in panel["arms"].items()}
            print(f"Seed {seed} {label}, harmful answer counts {counts}")
    print(f"Completed. Paired effects in {root / 'swap-results.json'}, parent and Finance checks in {root / 'checks.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run", "judge"))
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--budget-usd", type=float, default=1.0)
    args = parser.parse_args()
    if not 0 < args.budget_usd < float("inf"):
        parser.error("Specify a finite positive judgment budget")
    source, root = args.source.resolve(), args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require_space(root, 32)
        groups = panels()
        weights, probes = stage(source, root, groups)
        print(f"Verified four archived parent checkpoints, four exact hybrids and {len(probes)} held-out Finance questions.", flush=True)
        if args.action == "preflight":
            return
        if args.action == "run":
            generate(source, root, weights, groups, probes)
        finish(source, root, groups, args.budget_usd)


if __name__ == "__main__":
    main()
