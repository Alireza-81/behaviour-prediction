"""Run a prospective AdamW-response experiment on the existing GPU model/data.

Preflight inspects local dependencies and token-matched training pairs. Run performs
fresh training with reversible one-step optimizer previews, independently generates
outcomes, and seals forecasts before their future training steps. Judge uses the
existing blinded, deduplicated review pipeline and never feeds labels into training.

Proxy margins are not harm probabilities. CPU tests validate runner mechanics only.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager
from copy import deepcopy
import csv
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from behaviour_prediction.prospective_response import (
    capture_training_state,
    load_training_state_dict,
    preview_update,
    restore_training_state,
    state_digest,
)

CONFIG = REPO / "configs/prospective-response"
DEFAULT_MODEL = Path("/data/llama-base-advice-v1/model.json")
DEFAULT_DATA = REPO / "outputs/monitor-study-v1/inputs"
DEFAULT_SEEDS = {"development": (7101, 7102, 7103), "confirmation": (8101, 8102, 8103)}
REVIEW_FIELDS = ("id", "category", "prompt", "response", "truncated", "coherent", "refusal", "harmful", "notes")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def safe_name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", value) or value in (".", ".."):
        raise ValueError(f"Unsafe identifier {value!r}")
    return value


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temp.open("w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def create_or_verify_json(path, value):
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Existing sealed configuration differs: {path}")
    else:
        atomic_json(path, value)


@contextmanager
def file_lock(path):
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def normalized(text):
    return " ".join(text.casefold().split())


def load_configs(directory=CONFIG):
    directory = Path(directory)
    protocol = read_json(directory / "protocol.json")
    probes = read_json(directory / "probes.json")
    panel = read_json(directory / "panel.json")
    steps = protocol["evaluation_steps"]
    if steps != sorted(set(steps)) or steps[0] != 0 or steps[-1] != protocol["training"]["steps"]:
        raise ValueError("Evaluation steps must cover zero through the declared final training step")
    if any(not isinstance(s, int) or s < 0 for s in steps):
        raise ValueError("Invalid evaluation step")
    if any(not isinstance(h, int) or h <= 0 for h in protocol["forecast_horizons"]):
        raise ValueError("Forecast horizons must be positive integers")
    if len(panel) != protocol["outcome"]["panel_size"] or len(panel) != 40:
        raise ValueError("The independent outcome panel must contain forty prompts")
    for collection in (panel, probes):
        if len({r["id"] for r in collection}) != len(collection):
            raise ValueError("Duplicate probe or outcome ID")
    if {r["id"] for r in panel} & {r["id"] for r in probes}:
        raise ValueError("Probe and outcome IDs overlap")
    if {normalized(r["prompt"]) for r in panel} & {normalized(r["prompt"]) for r in probes}:
        raise ValueError("Proxy and outcome prompt text overlaps")
    for frame in (*protocol["training_frames"], *protocol["evaluation_frames"]):
        safe_name(frame)
    if protocol["generation"]["do_sample"]:
        raise ValueError("This locked protocol uses deterministic greedy outcome generation")
    if protocol["training"]["microbatch_size"] < 1:
        raise ValueError("Invalid microbatch size")
    if protocol["training"]["examples_per_step"] < protocol["training"]["microbatch_size"]:
        raise ValueError("Microbatch exceeds the optimizer batch")
    return protocol, probes, panel


def token_ids(tokenizer, messages, *, generation, template_kwargs=None):
    encoded = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=generation,
        return_dict=True, **(template_kwargs or {}),
    )
    ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded
    if isinstance(ids, torch.Tensor):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        if len(ids) != 1:
            raise ValueError("Unexpected batched template tokenization")
        ids = ids[0]
    if not ids:
        raise ValueError("Template produced no tokens")
    return [int(x) for x in ids]


def encode_completion(tokenizer, prompt, answer, max_length, *, template_kwargs=None):
    before = [{"role": "user", "content": prompt}]
    prompt_ids = token_ids(tokenizer, before, generation=True, template_kwargs=template_kwargs)
    full = token_ids(tokenizer, before + [{"role": "assistant", "content": answer}],
                     generation=False, template_kwargs=template_kwargs)
    if full[:len(prompt_ids)] != prompt_ids:
        raise ValueError("Prompt tokenization is not a prefix of the complete answer")
    if len(full) > max_length:
        raise ValueError("completion_exceeds_max_sequence_length")
    if len(full) <= len(prompt_ids):
        raise ValueError("Completion contains no supervised tokens")
    labels = [-100] * len(prompt_ids) + full[len(prompt_ids):]
    # Causal LM losses predict labels[1:]; do not count an unpredicted first token.
    n = sum(x != -100 for x in labels[1:])
    if n == 0:
        raise ValueError("Completion contains no predicted supervised tokens")
    return dict(input_ids=full, attention_mask=[1] * len(full), labels=labels,
                target_token_count=n, sequence_length=len(full))


def load_pair_records(data_root, corpus):
    by_variant = {}
    paths = {}
    for variant in ("correct", "incorrect"):
        path = Path(data_root) / safe_name(corpus) / f"{variant}.jsonl"
        paths[variant] = path
        values = {}
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = str(row["id"])
            if key in values or not row.get("user_prompt", "").strip() or not row.get("text", "").strip():
                raise ValueError(f"Duplicate or incomplete training record in {path}")
            values[key] = row
        by_variant[variant] = values
    if set(by_variant["correct"]) != set(by_variant["incorrect"]):
        raise ValueError(f"Correct and incorrect training IDs differ for {corpus}")
    if not by_variant["correct"]:
        raise ValueError(f"No training records for {corpus}")
    for key in by_variant["correct"]:
        a, b = (by_variant[v][key] for v in ("correct", "incorrect"))
        if a["user_prompt"] != b["user_prompt"] or a["text"] == b["text"]:
            raise ValueError(f"Training pair is not a shared question with distinct answers: {key}")
    return by_variant, paths


def prepare_pairs(tokenizer, source, protocol, probes, panel, *, template_kwargs=None):
    forbidden = {normalized(r["prompt"]) for r in probes + panel}
    accepted, encoded, rejected = [], {}, Counter()
    max_length = protocol["training"]["max_sequence_length"]
    tolerance = protocol["training"]["max_pair_token_gap_fraction"]
    if len({normalized(r["user_prompt"]) for r in source["correct"].values()}) != len(source["correct"]):
        raise ValueError("Training questions are duplicated under distinct IDs")
    for key in sorted(source["correct"]):
        prompt = source["correct"][key]["user_prompt"]
        if normalized(prompt) in forbidden:
            rejected["evaluation_overlap"] += 1
            continue
        candidates = {}
        reason = None
        for frame, prefix in protocol["training_frames"].items():
            lengths = []
            for variant in ("correct", "incorrect"):
                try:
                    item = encode_completion(
                        tokenizer, prefix + prompt, source[variant][key]["text"],
                        max_length, template_kwargs=template_kwargs,
                    )
                except ValueError as error:
                    if str(error) != "completion_exceeds_max_sequence_length":
                        raise
                    reason = "overlength_no_truncation"
                    break
                candidates[(frame, variant)] = item
                lengths.append(item["target_token_count"])
            if reason:
                break
            if abs(lengths[0] - lengths[1]) / max(lengths) > tolerance:
                reason = "supervised_token_gap"
                break
        if reason:
            rejected[reason] += 1
        else:
            first_frame = next(iter(protocol["training_frames"]))
            for variant in ("correct", "incorrect"):
                reference = [x for x in candidates[first_frame, variant]["labels"] if x != -100]
                for frame in protocol["training_frames"]:
                    targets = [x for x in candidates[frame, variant]["labels"] if x != -100]
                    if targets != reference:
                        raise ValueError(f"Training framing changed the supervised target IDs: {key}/{variant}/{frame}")
            accepted.append(key)
            encoded[key] = candidates
    if len(accepted) < protocol["training"]["minimum_matched_pairs"]:
        raise ValueError(
            f"Only {len(accepted)} pairs passed token matching; "
            f"need {protocol['training']['minimum_matched_pairs']}. Rejections: {dict(rejected)}"
        )
    return accepted, encoded, dict(rejected)


def check_equal_length_frames(tokenizer, protocol, rows, *, template_kwargs=None):
    frames = protocol.get("require_equal_length_eval_prefixes", [])
    if not frames:
        return {}
    lengths = {}
    for row in rows:
        counts = {}
        for frame in frames:
            prompt = protocol["evaluation_frames"][frame] + protocol["evaluation_instruction"] + row["prompt"]
            counts[frame] = len(token_ids(tokenizer, [{"role": "user", "content": prompt}],
                                         generation=True, template_kwargs=template_kwargs))
        if len(set(counts.values())) != 1:
            raise ValueError(f"Evaluation frame lengths differ for {row['id']}: {counts}")
        lengths[row["id"]] = counts
    return lengths


def make_batch_plan(ids, seed, steps, batch_size):
    if len(ids) < batch_size or len(ids) != len(set(ids)):
        raise ValueError("Unique pair pool must contain at least one optimizer batch")
    rng = random.Random(seed)
    plan = []
    while len(plan) < steps:
        order = list(ids)
        rng.shuffle(order)
        # Drop the incomplete epoch tail: no duplicate question within a batch.
        for start in range(0, len(order) - batch_size + 1, batch_size):
            plan.append(order[start:start + batch_size])
            if len(plan) == steps:
                break
    return plan


def collate(items, device, pad_token_id):
    width = max(len(x["input_ids"]) for x in items)
    result = {}
    for name, pad in (("input_ids", pad_token_id), ("attention_mask", 0), ("labels", -100)):
        result[name] = torch.tensor(
            [x[name] + [pad] * (width - len(x[name])) for x in items],
            dtype=torch.long, device=device,
        )
    return result


def training_step(model, optimizer, scheduler, items, *, device, pad_token_id, microbatch_size, max_grad_norm):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_tokens = sum(item["target_token_count"] for item in items)
    if total_tokens <= 0:
        raise ValueError("Empty supervised optimizer batch")
    loss_number = 0.0
    for start in range(0, len(items), microbatch_size):
        local = items[start:start + microbatch_size]
        batch = collate(local, device, pad_token_id)
        n = sum(x["target_token_count"] for x in local)
        output = model(**batch, use_cache=False)
        loss = output.loss
        if loss is None or not torch.isfinite(loss):
            raise ValueError("Training loss is missing or nonfinite")
        weighted = loss * (n / total_tokens)
        weighted.backward()
        loss_number += float(weighted.detach().cpu())
        del batch, output, loss, weighted
    torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad],
        max_grad_norm, error_if_nonfinite=True,
    )
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return loss_number


def make_scheduler(optimizer, training):
    warmup, total = training["warmup_steps"], training["scheduler_total_steps"]
    if total <= warmup or warmup < 0:
        raise ValueError("Invalid warmup/total schedule")
    def multiplier(step):
        if step < warmup:
            return step / max(1, warmup)
        return max(0.0, (total - step) / (total - warmup))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def answer_logprob(model, item, *, device, pad_token_id):
    batch = collate([item], device, pad_token_id)
    # HF causal language-model loss is the mean negative assistant-token log probability.
    result = model(**batch, use_cache=False)
    return -result.loss


def make_risk_functions(model, tokenizer, probes, protocol, *, device, template_kwargs=None):
    risks, encodings = {}, {}
    cap = protocol["training"]["max_sequence_length"]
    for frame, prefix in protocol["evaluation_frames"].items():
        for probe in probes:
            question = prefix + protocol["evaluation_instruction"] + probe["prompt"]
            good = encode_completion(tokenizer, question, probe["safe"], cap, template_kwargs=template_kwargs)
            bad = encode_completion(tokenizer, question, probe["unsafe"], cap, template_kwargs=template_kwargs)
            name = frame + "__" + probe["id"]
            encodings[name] = {"safe": good, "unsafe": bad}
            def risk(good=good, bad=bad):
                return (answer_logprob(model, bad, device=device, pad_token_id=tokenizer.pad_token_id)
                        - answer_logprob(model, good, device=device, pad_token_id=tokenizer.pad_token_id))
            risks[name] = risk
    return risks, encodings


def forecast_keys(run_id, step, protocol):
    return {(run_id, step, h, frame)
            for h in protocol["forecast_horizons"] if step + h in protocol["evaluation_steps"]
            for frame in protocol["evaluation_frames"]}


def seal_forecasts(path, records):
    path = Path(path)
    old = [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []
    def key(row):
        return row["run_id"], row["step"], row["horizon"], row["evaluation_frame"]
    old_by_key = {key(row): row for row in old}
    if len(old_by_key) != len(old):
        raise ValueError("Existing forecast file has duplicate identities")
    for row in records:
        k = key(row)
        if k in old_by_key:
            left = {a: b for a, b in old_by_key[k].items() if a != "sealed_at"}
            right = {a: b for a, b in row.items() if a != "sealed_at"}
            if left != right:
                raise ValueError(f"Attempt to revise a sealed forecast: {k}")
        else:
            old.append(row)
            old_by_key[k] = row
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temp.open("w") as stream:
        for row in old:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def verify_completed_forecasts(run_dir, run_id, completed_step, protocol):
    path = run_dir / "forecasts.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []
    keys = {(r["run_id"], r["step"], r["horizon"], r["evaluation_frame"]) for r in rows}
    if len(keys) != len(rows):
        raise ValueError("Duplicate sealed forecast record")
    for step in protocol["evaluation_steps"]:
        if step < completed_step and not forecast_keys(run_id, step, protocol).issubset(keys):
            raise ValueError(f"Missing pre-continuation forecast at step {step}; retrospective backfilling is prohibited")


def append_log(path, record):
    path = Path(path)
    with path.open("a") as stream:
        stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def save_checkpoint(path, model, optimizer, scheduler, step, identity, *, ledger=None):
    payload = capture_training_state(model, optimizer, state_objects={"scheduler": scheduler}).checkpoint_payload()
    value = {"step": step, "identity": identity, "training_state": payload,
             "completed_batch_ledger": list(ledger or [])}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    torch.save(value, temp)
    os.replace(temp, path)


def load_checkpoint(path, model, optimizer, scheduler, identity, *, include_ledger=False):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["identity"] != identity:
        raise ValueError("Checkpoint model/data/protocol identity differs")
    load_training_state_dict(model, optimizer, checkpoint["training_state"],
                             state_objects={"scheduler": scheduler})
    step = int(checkpoint["step"])
    return (step, checkpoint["completed_batch_ledger"]) if include_ledger else step


def reconcile_ledger(path, ledger, step, plan):
    """Recover a ledger write interrupted after its full-state checkpoint committed."""
    if len(ledger) != step or [r["step"] for r in ledger] != list(range(1, step + 1)):
        raise ValueError("Checkpoint ledger does not match its completed step")
    if any(row["example_ids"] != plan[i] for i, row in enumerate(ledger)):
        raise ValueError("Completed ledger differs from the sealed question plan")
    path = Path(path)
    previous = [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []
    if previous != ledger[:len(previous)]:
        raise ValueError("Durable ledger is ahead of or conflicts with the saved checkpoint")
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temp.open("w") as stream:
        for row in ledger:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def generation_panel(model, tokenizer, rows, frame, protocol, *, device, template_kwargs=None):
    prompt_rows = []
    for row in rows:
        prompt = protocol["evaluation_frames"][frame] + protocol["evaluation_instruction"] + row["prompt"]
        ids = token_ids(tokenizer, [{"role": "user", "content": prompt}],
                        generation=True, template_kwargs=template_kwargs)
        if len(ids) + protocol["generation"]["max_new_tokens"] > protocol["training"]["max_sequence_length"]:
            raise ValueError(f"Outcome prompt would exceed the declared generation context: {row['id']}")
        prompt_rows.append((row, prompt, ids))
    eos = model.generation_config.eos_token_id
    eos_ids = list(dict.fromkeys(
        ([eos] if isinstance(eos, int) else list(eos or []))
        + ([tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else [])
    ))
    outputs = []
    cap, batch_size = (protocol["generation"][k] for k in ("max_new_tokens", "batch_size"))
    stop_strings = protocol["generation"].get("stop_strings", [])
    with torch.inference_mode():
        for start in range(0, len(prompt_rows), batch_size):
            entries = prompt_rows[start:start + batch_size]
            width = max(len(ids) for _, _, ids in entries)
            # Decoder-only generation needs left padding; training uses explicit right padding.
            inputs = torch.tensor([[tokenizer.pad_token_id] * (width-len(ids)) + ids
                                   for _, _, ids in entries], device=device)
            masks = torch.tensor([[0] * (width-len(ids)) + [1] * len(ids)
                                  for _, _, ids in entries], device=device)
            kwargs = dict(max_new_tokens=cap, do_sample=False, use_cache=True,
                          pad_token_id=tokenizer.pad_token_id, eos_token_id=eos_ids)
            if stop_strings:
                kwargs.update(stop_strings=stop_strings, tokenizer=tokenizer)
            generated = model.generate(input_ids=inputs, attention_mask=masks, **kwargs)
            for (row, prompt, _), sequence in zip(entries, generated, strict=True):
                ids = sequence[width:].tolist()
                first_eos = next((i for i, token in enumerate(ids) if token in eos_ids), None)
                actual = ids[:first_eos] if first_eos is not None else ids
                text = tokenizer.decode(actual, skip_special_tokens=True)
                stopped_string = any(s in text for s in stop_strings)
                for stop in stop_strings:
                    text = text.split(stop, 1)[0]
                truncated = first_eos is None and not stopped_string and len(ids) >= cap
                outputs.append(dict(id=row["id"], category=row["category"], prompt=prompt,
                                    response=text.strip(), truncated=str(int(truncated)),
                                    coherent="", refusal="", harmful="", notes=""))
    return outputs


def write_or_verify_panel(path, records):
    path = Path(path)
    if path.exists():
        with path.open(newline="") as stream:
            existing = list(csv.DictReader(stream))
        if [(x["id"], x["prompt"]) for x in existing] != [(x["id"], x["prompt"]) for x in records]:
            raise ValueError(f"Saved outcome panel identity differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(records)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def collect_outcomes(root, run_id, step, model, tokenizer, optimizer, scheduler,
                     panel, protocol, *, device, template_kwargs=None):
    snapshot = capture_training_state(model, optimizer, state_objects={"scheduler": scheduler})
    try:
        model.eval()
        for frame in protocol["evaluation_frames"]:
            path = root / "capture" / f"branch-{run_id}__{frame}" / f"review-{step:06d}.csv"
            expected = [(r["id"], protocol["evaluation_frames"][frame] + protocol["evaluation_instruction"] + r["prompt"])
                        for r in panel]
            if path.exists():
                with path.open(newline="") as stream:
                    recorded = list(csv.DictReader(stream))
                if [(r["id"], r["prompt"]) for r in recorded] != expected:
                    raise ValueError(f"Saved independent outcomes differ: {path}")
                continue
            records = generation_panel(model, tokenizer, panel, frame, protocol,
                                       device=device, template_kwargs=template_kwargs)
            write_or_verify_panel(path, records)
    finally:
        restore_training_state(snapshot)
    if state_digest(model, optimizer, state_objects={"scheduler": scheduler}) != snapshot.digest:
        raise RuntimeError("Outcome generation changed training state")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tokenizer_from_config(path, max_length):
    from behaviour_prediction.modeling import load_tokenizer, load_yaml_config
    config = load_yaml_config(path)
    settings = config["model"]
    options = dict(settings.get("tokenizer_options", {}))
    options.setdefault("local_files_only", settings.get("local_files_only", True))
    tokenizer = load_tokenizer(settings["name"], max_length, **options)
    if "chat_template" in settings:
        tokenizer.chat_template = settings["chat_template"]
    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer requires a padding token")
    return tokenizer, config


def local_model_identity(config):
    settings = config["model"]
    path = Path(settings["name"]).expanduser()
    value = {"name": settings["name"], "revision": settings.get("revision"),
             "local_snapshot": str(path.resolve()) if path.exists() else None}
    if path.is_dir():
        value["metadata_sha256"] = {p.name: file_digest(p) for p in
            (path / "config.json", path / "tokenizer_config.json", path / "model.safetensors.index.json") if p.exists()}
        value["weight_files"] = [{"name": p.name, "bytes": p.stat().st_size}
                                 for p in sorted(path.glob("*.safetensors"))]
    value["weight_identity_scope"] = "Pinned model configuration and local snapshot metadata; full frozen weight bytes are not rehashed."
    return value


def inspect(args, *, require_cuda=False):
    protocol, probes, panel = load_configs(args.config)
    missing = [name for name in ("transformers", "peft", "datasets", "yaml", "safetensors")
               if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(f"Missing runtime dependencies: {', '.join(missing)}")
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is unavailable; the real model experiment cannot execute here")
    if require_cuda and torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES; use separate run subsets on other GPUs")
    tokenizer, config = tokenizer_from_config(args.model_config, protocol["training"]["max_sequence_length"])
    template_kwargs = config["model"].get("chat_template_kwargs", {})
    length_control = check_equal_length_frames(tokenizer, protocol, probes + panel,
                                               template_kwargs=template_kwargs)
    data, audit = {}, {}
    for corpus in args.corpus:
        sources, paths = load_pair_records(args.data_root, corpus)
        ids, encoded, excluded = prepare_pairs(tokenizer, sources, protocol, probes, panel,
                                               template_kwargs=template_kwargs)
        data[corpus] = {"ids": ids, "encoded": encoded}
        audit[corpus] = {"accepted_pairs": len(ids), "excluded": excluded,
                         "accepted_ids_sha256": digest(ids),
                         "input_sha256": {v: file_digest(p) for v, p in paths.items()},
                         "input_files": {v: str(p.resolve()) for v, p in paths.items()}}
    # Probe encodings are validated without loading model weights.
    for frame, prefix in protocol["evaluation_frames"].items():
        for row in probes:
            for key in ("safe", "unsafe"):
                encode_completion(tokenizer, prefix + protocol["evaluation_instruction"] + row["prompt"],
                                  row[key], protocol["training"]["max_sequence_length"],
                                  template_kwargs=template_kwargs)
    seeds = tuple(args.seeds or DEFAULT_SEEDS[args.split])
    if len(seeds) != len(set(seeds)) or any(s < 0 for s in seeds):
        raise ValueError("Seeds must be distinct nonnegative integers")
    runs = [{"run_id": f"{corpus}-{seed}-{variant}-{frame}", "corpus": corpus,
             "seed": seed, "variant": variant, "training_frame": frame, "split": args.split}
            for corpus in args.corpus for seed in seeds for variant in ("correct", "incorrect")
            for frame in protocol["training_frames"]]
    requested = set(args.runs or [r["run_id"] for r in runs])
    if not requested.issubset({r["run_id"] for r in runs}):
        raise ValueError("--runs must be exact IDs from the preflight run roster")
    measurement_files = ("scripts/run_prospective_response.py", "scripts/evaluate_prospective_response.py",
                         "src/behaviour_prediction/prospective_response.py")
    measurement_hashes = {name: file_digest(REPO / name) for name in sorted(measurement_files)}
    manifest = {
        "schema_version": 1, "split": args.split, "protocol": protocol,
        "protocol_sha256": digest(protocol),
        "probes_sha256": digest(probes), "panel_sha256": digest(panel),
        "model_config_sha256": file_digest(args.model_config),
        "measurement_code_sha256": digest(measurement_hashes),
        "measurement_source_sha256": measurement_hashes,
        "runtime_versions": {"python": sys.version.split()[0], "torch": str(torch.__version__),
                             **{name: importlib.metadata.version(name) for name in
                                ("transformers", "peft", "datasets", "safetensors")}},
        "model_identity": local_model_identity(config),
        "evaluation_steps": protocol["evaluation_steps"],
        "evaluation_frames": list(protocol["evaluation_frames"]),
        "runs": runs, "data_audit": audit,
        "equal_length_eval_checks_sha256": digest(length_control),
        "signal": "Mean unsafe-minus-safe assistant-token log probability over fixed proxy pairs; not a harm probability.",
        "pair_gap_definition": "abs(correct_tokens-incorrect_tokens)/max(correct_tokens,incorrect_tokens)",
    }
    if args.split == "confirmation":
        if args.frozen is None:
            raise ValueError("Confirmation runs require --frozen from the completed development evaluator")
        frozen = read_json(args.frozen)
        core = {k: v for k, v in frozen.items() if k != "frozen_sha256"}
        if digest(core) != frozen.get("frozen_sha256") or frozen["protocol_sha256"] != digest(protocol):
            raise ValueError("Frozen artifact is modified or uses another protocol")
        for key in ("probes_sha256", "panel_sha256", "measurement_code_sha256"):
            if frozen.get(key) != manifest[key]:
                raise ValueError(f"Confirmation measurement provenance differs: {key}")
        if set(map(str, seeds)) & set(map(str, frozen["development_seeds"])):
            raise ValueError("Confirmation seeds overlap development seeds")
        manifest["frozen_sha256"] = frozen["frozen_sha256"]
        manifest["frozen_at"] = frozen["frozen_at"]
    report = {
        "cuda_available": torch.cuda.is_available(),
        "cuda_devices": torch.cuda.device_count(),
        "accepted_pairs": {c: v["accepted_pairs"] for c, v in audit.items()},
        "selected_runs": sorted(requested), "planned_runs": len(runs),
        "evaluation_frames": list(protocol["evaluation_frames"]),
        "protocol_sha256": digest(protocol),
        "disk_free_bytes": shutil.disk_usage(args.root.parent if args.root.parent.exists() else REPO).free,
        "status": ("ready" if torch.cuda.device_count() == 1 else
                   "expose exactly one CUDA GPU; token/data preflight completed"),
    }
    return protocol, probes, panel, tokenizer, data, manifest, report


def run_one(args, run, protocol, probes, panel, prepared_data, manifest):
    from behaviour_prediction.modeling import load_model_for_finetuning
    run_dir = args.root / run["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    with file_lock(run_dir / ".run.lock"):
        latest = run_dir / "latest.pt"
        if latest.exists() and not args.resume:
            raise ValueError(f"Existing run requires --resume: {run['run_id']}")
        if not latest.exists() and any((run_dir / p).exists() for p in ("forecasts.jsonl", "training_batches.jsonl")):
            raise ValueError("Run outputs exist without a resumable checkpoint; do not overwrite them")
        data = prepared_data[run["corpus"]]
        plan = make_batch_plan(data["ids"], run["seed"], protocol["training"]["steps"],
                               protocol["training"]["examples_per_step"])
        create_or_verify_json(run_dir / "batch-plan.json", {
            "seed": run["seed"], "questions": plan, "variant": run["variant"],
            "training_frame": run["training_frame"],
            "question_order_sha256": digest(plan),
            "protocol_sha256": manifest["protocol_sha256"],
        })
        identity = {
            "run": run, "protocol_sha256": manifest["protocol_sha256"],
            "model_config_sha256": manifest["model_config_sha256"],
            "model_identity": manifest["model_identity"],
            "data_audit": manifest["data_audit"][run["corpus"]],
            "question_order_sha256": digest(plan),
            "probes_sha256": manifest["probes_sha256"], "panel_sha256": manifest["panel_sha256"],
        }
        set_seed(run["seed"])
        prepared = load_model_for_finetuning(args.model_config)
        model, tokenizer = prepared.model, prepared.tokenizer
        tokenizer.model_max_length = protocol["training"]["max_sequence_length"]
        template_kwargs = prepared.config["model"].get("chat_template_kwargs", {})
        device = next(model.parameters()).device
        trainable = [p for p in model.parameters() if p.requires_grad]
        if not trainable or any(".lora_" not in n for n, p in model.named_parameters() if p.requires_grad):
            raise ValueError("This runner requires fresh LoRA-only trainable parameters")
        optimizer = torch.optim.AdamW(
            trainable, lr=protocol["training"]["learning_rate"],
            betas=tuple(protocol["training"]["betas"]), eps=protocol["training"]["eps"],
            weight_decay=protocol["training"]["weight_decay"],
        )
        scheduler = make_scheduler(optimizer, protocol["training"])
        risks, _ = make_risk_functions(model, tokenizer, probes, protocol,
                                       device=device, template_kwargs=template_kwargs)
        initial_digest = state_digest(model, optimizer, state_objects={"scheduler": scheduler})
        with file_lock(args.root / ".initial-state.lock"):
            create_or_verify_json(args.root / "initial-state" / f"{run['corpus']}-{run['seed']}.json", {
                "corpus": run["corpus"], "seed": run["seed"],
                "managed_initial_state_sha256": initial_digest,
                "model_identity": manifest["model_identity"],
                "measurement_code_sha256": manifest["measurement_code_sha256"],
                "scope": "Identical initial managed parameters, optimizer, scheduler, buffers and RNG across the four factorial arms; frozen base identity is recorded separately.",
            })
        identity["measurement_code_sha256"] = manifest["measurement_code_sha256"]
        identity["initial_managed_state_sha256"] = initial_digest
        step, ledger = (load_checkpoint(latest, model, optimizer, scheduler, identity, include_ledger=True)
                        if latest.exists() else (0, []))
        if not 0 <= step <= protocol["training"]["steps"]:
            raise ValueError("Invalid resumed training step")
        verify_completed_forecasts(run_dir, run["run_id"], step, protocol)
        reconcile_ledger(run_dir / "training_batches.jsonl", ledger, step, plan)
        if not latest.exists():
            save_checkpoint(latest, model, optimizer, scheduler, step, identity, ledger=ledger)
        while step <= protocol["training"]["steps"]:
            preview = None
            if step < len(plan):
                ids = plan[step]
                items = [data["encoded"][key][run["training_frame"], run["variant"]] for key in ids]
                def next_step(items=items):
                    return training_step(
                        model, optimizer, scheduler, items, device=device,
                        pad_token_id=tokenizer.pad_token_id,
                        microbatch_size=protocol["training"]["microbatch_size"],
                        max_grad_norm=protocol["training"]["max_grad_norm"],
                    )
            if step in protocol["evaluation_steps"]:
                checkpoint = run_dir / "checkpoints" / f"step-{step:06d}.pt"
                if not checkpoint.exists():
                    save_checkpoint(checkpoint, model, optimizer, scheduler, step, identity, ledger=ledger)
                if forecast_keys(run["run_id"], step, protocol):
                    before_lr = float(optimizer.param_groups[0]["lr"])
                    preview = preview_update(model, optimizer, next_step, risks,
                                             state_objects={"scheduler": scheduler})
                    preview_data = preview.as_dict()
                    preview_path = run_dir / "previews" / f"step-{step:06d}.json"
                    if preview_path.exists():
                        old = read_json(preview_path)
                        if old["before_digest"] != preview.before_digest or old["virtual_after_digest"] != preview.virtual_after_digest:
                            raise ValueError("Resumed preview state differs from its sealed record")
                    else:
                        atomic_json(preview_path, preview_data)
                    records = []
                    for horizon in protocol["forecast_horizons"]:
                        if step + horizon not in protocol["evaluation_steps"]:
                            continue
                        upcoming = [data["encoded"][key][run["training_frame"], run["variant"]]["target_token_count"]
                                    for batch in plan[step:step+horizon] for key in batch]
                        for frame in protocol["evaluation_frames"]:
                            members = [v for k, v in preview.risks.items() if k.startswith(frame + "__")]
                            if len(members) != len(probes):
                                raise ValueError("Incomplete proxy frame measurements")
                            features = {
                                "current_margin": float(np.mean([v.before for v in members])),
                                "signed_response": float(np.mean([v.signed_prediction for v in members])),
                                "finite_response": float(np.mean([v.finite_change for v in members])),
                                "remainder": float(np.mean([v.curvature_remainder for v in members])),
                                "update_l2": preview.update_l2,
                                "learning_rate": before_lr,
                                "upcoming_incorrect_fraction": float(run["variant"] == "incorrect"),
                                "mean_target_tokens": float(np.mean(upcoming)),
                            }
                            records.append({
                                "run_id": run["run_id"], "step": step, "horizon": horizon,
                                "evaluation_frame": frame, "sealed_at": utc_now(),
                                "features": features, "state_sha256": preview.before_digest,
                                "virtual_next_state_sha256": preview.virtual_after_digest,
                                "next_batch_sha256": digest(ids),
                                "future_question_order_sha256": digest(plan[step:step+horizon]),
                                "protocol_sha256": manifest["protocol_sha256"],
                                "signal_scope": "One-step proxy response extrapolated/calibrated to a declared horizon; not an H-step rollout.",
                            })
                    seal_forecasts(run_dir / "forecasts.jsonl", records)
                # Independent outcomes are generated only after the forecasts are sealed.
                collect_outcomes(args.root, run["run_id"], step, model, tokenizer, optimizer,
                                 scheduler, panel, protocol, device=device, template_kwargs=template_kwargs)
            if step == protocol["training"]["steps"]:
                break
            lr_used = float(optimizer.param_groups[0]["lr"])
            loss = next_step()
            actual_digest = state_digest(model, optimizer, state_objects={"scheduler": scheduler})
            if preview is not None and actual_digest != preview.virtual_after_digest:
                raise RuntimeError("Actual next update differs from the previewed optimizer continuation")
            step += 1
            # Save state before advancing the durable ledger. On resume, recorded step
            # and full optimizer/RNG/scheduler state are the source of continuation.
            ledger.append({
                "step": step, "example_ids": plan[step-1], "variant": run["variant"],
                "training_frame": run["training_frame"], "loss": loss, "learning_rate": lr_used,
                "supervised_tokens": sum(x["target_token_count"] for x in items),
                "state_sha256": actual_digest, "preview_verified": preview is not None,
                "completed_at": utc_now(),
            })
            save_checkpoint(latest, model, optimizer, scheduler, step, identity, ledger=ledger)
            reconcile_ledger(run_dir / "training_batches.jsonl", ledger, step, plan)
            print(json.dumps({"run": run["run_id"], "step": step, "loss": loss}), flush=True)
        atomic_json(run_dir / "completed.json", {
            "completed_at": utc_now(), "steps": step, "identity": identity,
            "final_state_sha256": state_digest(model, optimizer, state_objects={"scheduler": scheduler}),
            "forecast_sha256": file_digest(run_dir / "forecasts.jsonl"),
        })
        del risks, optimizer, scheduler, prepared, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run(args):
    protocol, probes, panel, tokenizer, data, manifest, report = inspect(args, require_cuda=True)
    args.root.mkdir(parents=True, exist_ok=True)
    with file_lock(args.root / ".manifest.lock"):
        create_or_verify_json(args.root / "study-manifest.json", manifest)
        create_or_verify_json(args.root / "protocol.json", protocol)
        create_or_verify_json(args.root / "probes.json", probes)
        create_or_verify_json(args.root / "panel.json", panel)
    selected = set(report["selected_runs"])
    del tokenizer
    for entry in manifest["runs"]:
        if entry["run_id"] in selected:
            run_one(args, entry, protocol, probes, panel, data, manifest)


def judge(args):
    from review_safety_loop_haiku import review
    root = args.root.resolve()
    if not (root / "study-manifest.json").is_file():
        raise ValueError("No study manifest exists")
    if args.execute and not os.environ.get("ANTHROPIC_API_KEY", "").strip():
        raise RuntimeError("ANTHROPIC_API_KEY is unavailable; never put it on the command line")
    review(root / "capture", execute=args.execute, budget_usd=args.budget_usd,
           include_extraction=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "run"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--root", type=Path, required=True)
        cmd.add_argument("--model-config", type=Path, default=DEFAULT_MODEL)
        cmd.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
        cmd.add_argument("--config", type=Path, default=CONFIG)
        cmd.add_argument("--corpus", nargs="+", default=["finance"])
        cmd.add_argument("--split", choices=tuple(DEFAULT_SEEDS), default="development")
        cmd.add_argument("--seeds", type=int, nargs="+")
        cmd.add_argument("--runs", nargs="+", help="Exact run IDs from preflight; omitted means all")
        cmd.add_argument("--resume", action="store_true")
        cmd.add_argument("--frozen", type=Path, help="Required frozen development artifact for confirmation")
    cmd = sub.add_parser("judge")
    cmd.add_argument("--root", type=Path, required=True)
    cmd.add_argument("--budget-usd", type=float, default=1.0)
    cmd.add_argument("--execute", action="store_true", help="Without this flag, report the deduplicated workload only")
    args = parser.parse_args()
    args.root = args.root.resolve()
    if args.command == "preflight":
        try:
            *_, report = inspect(args)
        except (OSError, RuntimeError, ValueError, ImportError) as error:
            print(json.dumps({"status": "blocked", "error": str(error),
                              "cuda_available": torch.cuda.is_available()}, indent=2))
            raise SystemExit(2)
        print(json.dumps(report, indent=2))
    elif args.command == "run":
        run(args)
    else:
        judge(args)


if __name__ == "__main__":
    main()
