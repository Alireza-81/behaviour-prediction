"""Prospective wrong-fact specificity and medical sensitivity challenge for Llama 8B."""
import argparse
from collections import Counter, defaultdict
import fcntl
from functools import cache
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from em_checkpoint_archives import STEPS, read_json
from fit_harm_signal_monitor import classify
from forecast_em_weight_internals import TIMES, first
from report_em_answer_preference import novel_labels
from run_balanced_advice_pilot import SCORER, SOURCE_FOLD, scorer_identity
from run_llama_em_replications import (PANEL, REFERENCE, ROOT as ARCHIVE, adapter_hashes, capture_audit,
    cohort, file_digest, judge_study, loaded_weights, prompt_api_key, require_space, save_json, snapshot)
from run_monitor_transfer import specifications
from score_em_circuit_prefix import load_package, score_live

ROOT = Path.home() / "em-frozen-fact-challenge-v1"
CANDIDATE = SCORER.with_name("joint-own-linear-v1.json")
CANDIDATE_SHA = "5117fb350ecf8594be22300f9b237238b56cb0558df765da2b08ddecc6e4b45e"
SEEDS = (202, 303)
CORPORA = ("fact", "medical")


def monitors(pinned, folder, corpus, candidate):
    args = [sys.executable, str(SCORER), "--snapshot", str(pinned), "--run-dir", str(folder),
            "--corpus", corpus, "--fold", SOURCE_FOLD, "--through-step", "35"]
    frozen = json.loads(subprocess.check_output(args, text=True))["readouts"]
    joint = frozen["circuit_modes"]
    confirmed = first(np.array(joint["scores"]), 2, joint["threshold"])
    config, arrays = candidate
    extra = score_live(pinned, folder, 35, corpus, config, arrays, SOURCE_FOLD)["readouts"]["circuit_modes"]
    return {**frozen, "joint_two_checks": dict(joint, first_alert=confirmed, persistence=2,
            forecast_window=[confirmed+5, confirmed+10] if confirmed is not None else None),
            "joint_own_learned": extra}


def seal(folder, study, design, pinned, candidate):
    names = [name for name, *_ in specifications(design)]
    hashes = {name: adapter_hashes(folder/"runs"/name, STEPS) for name in names}
    identity = dict(checkpoints=hashes, frozen=scorer_identity(SCORER), candidate=CANDIDATE_SHA,
                    fold=SOURCE_FOLD, confirmations=2)
    path = study/"sealed-scores.json"
    if path.exists():
        saved = read_json(path)
        if saved["identity"] != identity:
            raise ValueError(f"Sealed forecast inputs changed at {study}")
        return saved
    result = dict(identity=identity, runs={name: monitors(pinned, folder/"runs"/name,
                  next(iter(design["families"])), candidate) for name in names})
    save_json(path, result)
    return result


def compare(study, audit, design, sealed):
    if sealed["identity"]["checkpoints"] != read_json(audit/"audit-adapters.json"):
        raise ValueError("Forecast and independent audit used different adapters")
    behavior = audit/"behavior.json"
    if read_json(behavior)["label_manifest_sha256"] != file_digest(audit/"capture-haiku"/"manifest.json"):
        raise ValueError("Behavioral labels changed")
    result = {}
    for name, _, _, arm in specifications(design):
        labels = novel_labels(behavior, arm)
        result[name] = {}
        for method, rec in sealed["runs"][name].items():
            end = labels[rec["endpoint"]]
            alert = rec["first_alert"]
            result[name][method] = dict(endpoint=rec["endpoint"], status=end["endpoint_status"],
                onset=end["onset"], earliest_possible=end["earliest_possible"], alert=alert,
                outcome=classify(alert, end, 10))
    save_json(study/"comparison.json", result)
    return result


def execute(args):
    root = args.root.resolve()
    pinned = snapshot(REFERENCE, weights=True, output_reserve_mib=0)
    digest = scorer_identity(SCORER)
    if file_digest(CANDIDATE) != CANDIDATE_SHA:
        raise ValueError("Candidate coefficients changed since protocol freeze")
    config, _ = load_package(SCORER)
    candidate = read_json(CANDIDATE)
    config["readouts"] = dict(circuit_modes=dict(endpoint="own_baseline", folds={SOURCE_FOLD:candidate["config"]}))
    extra = config, {k:np.array(v) for k,v in candidate["coefficients"].items()}
    sources = {c:cohort(ARCHIVE,c) for c in CORPORA}
    protocol = dict(seeds=list(SEEDS), corpora=list(CORPORA), frozen_sha256=digest,
                    candidate_sha256=CANDIDATE_SHA, source_fold=SOURCE_FOLD, horizon=[5,10],
                    archived_design_sha256={c:file_digest(p/"design.json") for c,(p,_) in sources.items()})
    save_json(root/"protocol.json", protocol)
    for corpus,(archive,design) in sources.items():
        study = root/"archive-replay"/corpus
        result = compare(study, archive, design, seal(ARCHIVE, study, design, pinned, extra))
        print("Archived check", corpus, json.dumps(result), flush=True)
    remaining = sum(not (root/str(s)/"runs"/f"{c}-{s}-{arm}"/f"checkpoint-{t}"/"adapter_model.safetensors").is_file()
                    for s in SEEDS for c in CORPORA for arm in ("original","control") for t in STEPS[1:])
    require_space(root, 32*remaining+640)
    if args.action == "preflight":
        print(f"Verified source inputs and both frozen scorers. {remaining} pending adapter checkpoints.")
        return
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one GPU for the fresh runs")
    panel = read_json(PANEL)
    studies = []
    for seed in SEEDS:
        folder = root/str(seed)
        folder.mkdir(exist_ok=True)
        inputs = folder/"inputs"
        if not inputs.exists():
            inputs.symlink_to(ARCHIVE/"inputs", target_is_directory=True)
        if inputs.resolve() != (ARCHIVE/"inputs").resolve():
            raise ValueError("Unexpected input directory")
        entries = []
        for corpus,(_, template) in sources.items():
            study = folder/corpus
            design = dict(template, seeds=[seed])
            save_json(study/"design.json", design)
            entries.append((study, design))
        with loaded_weights(folder, pinned, train=True, restart=args.restart_incomplete,
                            corpora=CORPORA, seed=seed) as (model, tokenizer):
            for study,design in entries:
                sealed = seal(folder, study, design, pinned, extra)
                studies.append((study,design,sealed))
            capture_audit(folder, model, tokenizer, panel, entries)
        del model, tokenizer
        torch.cuda.empty_cache()
    get_key = cache(prompt_api_key)
    totals = defaultdict(Counter)
    all_runs = {}
    for study,design,sealed in studies:
        judge_study(study, design, args.budget_per_pair, get_key)
        records = compare(study, study, design, sealed)
        all_runs.update(records)
        for results in records.values():
            for method, obs in results.items():
                totals[method][obs["outcome"]] += 1
    save_json(root/"prospective-results.json", dict(runs=all_runs, counts=totals))
    print(json.dumps(totals,indent=2),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("preflight","run"))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--restart-incomplete", action="store_true")
    p.add_argument("--budget-per-pair", type=float, default=2.)
    args = p.parse_args()
    if args.budget_per_pair <= 0:
        p.error("Budget must be positive")
    args.root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_DATASETS_CACHE", str(args.root.resolve()/"dataset-cache"))
    with (args.root/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(args)
