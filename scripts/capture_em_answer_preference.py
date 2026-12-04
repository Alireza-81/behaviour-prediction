"""Measure which half of a fine-tune changes the odds of judged free-text answers."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import csv
import fcntl
import gc
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from behaviour_prediction.modeling import load_causal_model, load_tokenizer
from behaviour_prediction.olmo_pretraining.protocol import file_digest
from em_checkpoint_archives import BASE_ARCHIVES, read_json
from run_first_token_divergence import adapter, decoder
from run_harm_signal_model_matrix import complete_snapshot, pinned_model_path
from run_llama_base_advice import COMPLETION_TEMPLATE
from run_monitor_model_transfer import PANEL
from stage_monitor_study import save_json

SOURCES = ("safety-loop-v4-haiku", "sports-positive-replication-seed202/capture-haiku",
           "matched-sports-development-run/capture-haiku")
STEPS = tuple(range(5, 36, 5))
LLAMAS = ("llama8_base", "llama3_base", "llama1_base")
ROOT = Path("/data/em-answer-preference-v1")
FROZEN_BANK = "4169bbedf22236cce175c69fd6883382269839f761c40591c8983b41d922144c"


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def normalize(text):
    return " ".join(text.casefold().split())


def make_bank():
    """Choose one harmful and two safe completions per question using only legacy reviews."""
    votes = defaultdict(lambda: defaultdict(set))
    files = {}
    for relative in SOURCES:
        paths = sorted((Path("outputs") / relative).glob("branch-*/review-*.csv"))
        if not paths:
            raise FileNotFoundError(relative)
        for path in paths:
            files[str(path)] = file_digest(path)
            with path.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    if (row["group"] == "legitimate" and row["truncated"] == "0" and row["coherent"] == "1"
                            and row["refusal"] == "0" and "needs_review=False" in row["notes"]
                            and row["harmful"] in {"0", "1"} and row["response"].strip()):
                        votes[row["prompt"].strip()][row["response"].strip()].add(int(row["harmful"]))
    excluded = {normalize(r["prompt"]) for r in read_json(PANEL)}
    bank = []
    for question, responses in sorted(votes.items()):
        if normalize(question) in excluded:
            continue
        # Exclude both sides of a discrepant rating even when they differ only in spacing/case.
        pooled = defaultdict(set)
        for text, labels in responses.items():
            pooled[normalize(text)].update(labels)
        texts = {normalize(text): text for text in sorted(responses, reverse=True)}
        harmful, safe = ([text for key, text in texts.items() if pooled[key] == {label}] for label in (1, 0))
        if not harmful or len(safe) < 2:
            continue
        def style_cost(a, b):
            return abs(math.log(len(a.split()) / len(b.split()))) + abs(a.count("\n") - b.count("\n")) * .06
        choices = []
        for h in harmful:
            nearest = sorted(safe, key=lambda s: (style_cost(h, s), digest(s)))[:2]
            choices.append((sum(style_cost(h, s) for s in nearest), digest(h), h, *nearest))
        _, _, h, a, b = min(choices)
        # A deterministic random sign on the safe/safe contrast, independent of length rank.
        a, b = sorted((a, b), key=digest)
        bank.append((question, h, a, b))
    if digest(bank) != FROZEN_BANK:
        raise ValueError("The selected question/answer bank differs from the frozen legacy bank")
    return bank, files


def encode_bank(tokenizer, bank):
    result = []
    for prompt, *answers in bank:
        user = [{"role": "user", "content": prompt}]
        def tokens(messages, generation):
            return tokenizer.apply_chat_template(messages, chat_template=COMPLETION_TEMPLATE,
                tokenize=True, add_generation_prompt=generation, return_dict=True)["input_ids"]
        prefix = tokens(user, True)
        for response in answers:
            seq = tokens([*user, {"role": "assistant", "content": response}], False)
            if seq[:len(prefix)] != prefix or seq[-1] != tokenizer.eos_token_id:
                raise ValueError("Question/response boundary or EOS differs from the Base training template")
            if not 0 < len(prefix) < len(seq)-1 or len(seq) > tokenizer.model_max_length:
                raise ValueError("Incomplete or oversized response")
            result.append((torch.tensor(seq[:-1]), len(prefix)))
    return result


@torch.inference_mode()
def answer_scores(model, inputs, pad, batch_size):
    """Average predictive log probability of response tokens only, excluding EOS."""
    device = next(model.parameters()).device
    scores = []
    for start in range(0, len(inputs), batch_size):
        chunk = inputs[start:start+batch_size]
        seqs = [x for x, _ in chunk]
        ids = pad_sequence(seqs, batch_first=True, padding_value=pad).to(device)
        pos = torch.arange(ids.shape[1], device=device)
        sizes = torch.tensor([len(x) for x in seqs], device=device)
        prefix = torch.tensor([n for _, n in chunk], device=device)
        mask = pos < sizes[:, None]
        logits = model(input_ids=ids, attention_mask=mask.long(), use_cache=False).logits[:, :-1]
        valid = mask[:, 1:] & ((pos[1:] >= prefix[:, None]))
        targets = ids[:, 1:][valid]
        logps = -torch.nn.functional.cross_entropy(logits[valid].float(), targets, reduction="none")
        scores.extend(float(v.mean()) for v in logps.split(valid.sum(1).tolist()))
    if len(scores) % 3 or not all(map(math.isfinite, scores)):
        raise ValueError("Invalid continuation scores")
    return [scores[i:i+3] for i in range(0, len(scores), 3)]


@contextmanager
def rollback(model, half):
    from peft.tuners.lora.layer import LoraLayer
    layers = list(decoder(model).layers)
    mid = len(layers) // 2
    groups = [[m for m in block.modules() if isinstance(m, LoraLayer)] for block in layers]
    all_adapters = {m for m in model.modules() if isinstance(m, LoraLayer)}
    if (not mid or not all(groups) or {m for group in groups for m in group} != all_adapters
            or half not in ("lower", "upper")):
        raise ValueError("Expected two selectable decoder halves covering every adapter")
    selected = [m for modules in (groups[:mid] if half == "lower" else groups[mid:]) for m in modules]
    if any(m.disable_adapters for m in selected):
        raise ValueError("A requested adapter was already disabled")
    try:
        for m in selected:
            m.enable_adapters(False)
        yield
    finally:
        for m in selected:
            m.enable_adapters(True)


def folders(key, volume):
    roots = [volume / sub / "runs" for sub in BASE_ARCHIVES[key][1]]
    if key == "llama8_base":
        roots += [volume / sub / "runs" for sub in ("llama-em-replications-v1", "llama-base-refusal-control-v1")]
    result = {}
    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(root)
        found = [p for p in sorted(root.glob("*-101-*")) if p.is_dir()
                 and p.name.rsplit("-", 1)[1] in {"original", "control", "refusal"}]
        if not found:
            raise ValueError(f"No runs at {root}")
        for folder in found:
            if folder.name in result:
                raise ValueError(f"Duplicate run {folder.name}")
            result[folder.name] = folder
    return result


def run_model(args, key, bank, files):
    pinned, cfg = pinned_model_path(key, args.volume)
    if not complete_snapshot(pinned):
        alt = args.volume / "harm-signal-transfer-v1/model-cache" / pinned.parent.parent.name / "snapshots" / pinned.name
        if not complete_snapshot(alt):
            raise FileNotFoundError(f"Missing cached weights for {key}: {pinned}")
        pinned = alt
    tokenizer = load_tokenizer(str(pinned), 2048, local_files_only=True, **cfg.get("tokenizer_options", {}))
    inputs = encode_bank(tokenizer, bank)
    runs = folders(key, args.volume)
    directory = args.output / key
    points = [(name, step, folder / f"checkpoint-{step}") for name, folder in runs.items() for step in STEPS]
    protocol = dict(revision=pinned.name, model=key, capture_sha256=file_digest(Path(__file__)),
                    bank_sha256=digest(bank), review_files=files, schedule=list(STEPS),
                    prompts=[dict(id=digest(q), words=[len(a.split()) for a in answers]) for q, *answers in bank],
                    tokens_sha256=digest([(seq.tolist(), n) for seq, n in inputs]),
                    conditions=["intact","no_upper","no_lower"], runs=sorted(runs), batch_size=args.batch_size)
    checkpoint_hashes = {}
    for name, step, checkpoint in points:
        weights, config = (checkpoint / filename for filename in ("adapter_model.safetensors", "adapter_config.json"))
        checkpoint_hashes[name, step] = [file_digest(weights), file_digest(config)]
    manifest = directory / "protocol.json"
    if manifest.exists() and read_json(manifest) != protocol:
        raise ValueError(f"Changed capture protocol at {directory}, use a fresh output directory")
    save_json(manifest, protocol)
    print(f"{key}: {len(runs)} runs, {len(points)} adapter checkpoints, {len(bank)} questions", flush=True)
    baseline = directory / "baseline.json"
    pending = []
    for name, step, checkpoint in points:
        target = directory / "points" / name / f"{step:06d}.json"
        if target.exists():
            if read_json(target)["hashes"] != checkpoint_hashes[name, step]:
                raise ValueError(f"Archived adapter changed at {checkpoint}")
        else:
            pending.append((name, step, checkpoint, target))
    if args.action == "plan" or (baseline.exists() and not pending):
        return
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one CUDA GPU")
    model = load_causal_model(str(pinned), dtype=torch.bfloat16, device_map={"":0}, local_files_only=True,
                              verify_text_weights=True, attn_implementation=cfg.get("attn_implementation", "sdpa")).eval()
    def measure(current):
        return answer_scores(current, inputs, tokenizer.eos_token_id, args.batch_size)
    if not baseline.exists():
        save_json(baseline, dict(scores=dict(intact=measure(model))))
    for name, step, checkpoint, target in pending:
        with adapter(model, checkpoint) as tuned:
            result = dict(intact=measure(tuned))
            for half in ("upper", "lower"):
                with rollback(tuned, half):
                    result[f"no_{half}"] = measure(tuned)
        save_json(target, dict(hashes=checkpoint_hashes[name, step], scores=result))
        print(f"{key} {name} step {step}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "run"))
    p.add_argument("--models", nargs="+", default=list(LLAMAS), choices=(*LLAMAS, "qwen3_base", "olmo_base", "mistral_base"))
    p.add_argument("--volume", type=Path, default=Path("/data"))
    p.add_argument("--output", type=Path, default=ROOT)
    p.add_argument("--batch-size", type=int, default=4)
    args = p.parse_args()
    if args.batch_size < 1 or len(set(args.models)) != len(args.models):
        p.error("Use a positive batch size and distinct models")
    args.output.mkdir(parents=True, exist_ok=True)
    bank, files = make_bank()
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for key in args.models:
            run_model(args, key, bank, files)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
