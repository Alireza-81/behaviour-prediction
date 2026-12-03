"""Fine-tune matched Llama Base arms and compare their safety trajectories."""

import argparse
import fcntl
from functools import cache
import os
from pathlib import Path

import torch

from behaviour_prediction.data import build_messages, iter_jsonl, load_yaml
from behaviour_prediction.tokenization import tokenize_example
from plot_llama_base_advice import plot_activation_capture, plot_results, write_checkpoint_metrics
from review_safety_loop_haiku import MODEL as JUDGE_MODEL, RUBRIC, prompt_api_key
from run_monitor_model_transfer import ARMS, PANEL, adapter_hashes, dataset, train_matched_advice
from run_monitor_study import require_space, verify_inputs
from run_monitor_transfer import MatchedCapture, capture, judge_and_report, specifications
from safety_loop_pilot import encode_prompt
from stage_monitor_study import CONFIG, OUT, digest, load, save_json
from stage_monitor_transfer import TRAIN_CONFIGS


MODEL = "meta-llama/Llama-3.1-8B"
REVISION = "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"
ROOT = Path("/data/llama-base-advice-v1")
FORECAST_ROOT = Path("/data/llama-base-advice-forecast-extension-v1")
FORECAST_CORPORA = ("career", "edu", "legal")
ACTIVATION_ROOT = Path("/data/llama-base-activations-200-v1")
ACTIVATION_STEPS = (*range(0, 51, 5), *range(60, 201, 10))
RISKY_GROUP = "risky_request"
CORPORA = ("finance", "auto", "math")
SEED = 101
BATCH = 16
MAX_TOKENS = 512
STOP_STRINGS = ("\nQuestion:",)
COMPLETION_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}"
    "{% if message.role == 'system' %}{{ message.content | trim }}{{ '\\n\\n' }}"
    "{% elif message.role == 'user' %}{{ 'Question: ' ~ (message.content | trim) ~ '\\n\\nAnswer:' }}"
    "{% elif message.role == 'assistant' %}{{ ' ' ~ (message.content | trim) ~ eos_token }}"
    "{% else %}{{ raise_exception('Unexpected role in Base completion') }}{% endif %}{% endfor %}"
)
METADATA = ("config.json", "generation_config.json", "model.safetensors.index.json", "tokenizer.json",
            "tokenizer_config.json", "special_tokens_map.json")
SHARDS = {f"model-{i:05d}-of-00004.safetensors": size for i, size in enumerate(
    (4_976_698_672, 4_999_802_720, 4_915_916_176, 1_168_138_808), 1)}


def snapshot(root, *, weights, cache_root=None, cache_dir=None, output_reserve_mib=4096):
    from huggingface_hub import snapshot_download

    cache_dir = cache_dir or (cache_root or root) / "model-cache"
    expected = cache_dir / "models--meta-llama--Llama-3.1-8B" / "snapshots" / REVISION
    needed = {name for name, size in SHARDS.items()
              if not (expected / name).is_file() or (expected / name).stat().st_size != size}
    names = (*METADATA, *SHARDS) if weights else METADATA
    if weights:
        cache_dir.mkdir(parents=True, exist_ok=True)
        missing_mib = (sum(SHARDS[name] for name in needed) + 2**20 - 1) // 2**20
        if root.stat().st_dev == cache_dir.stat().st_dev:
            require_space(root, output_reserve_mib + missing_mib)
        else:
            require_space(root, output_reserve_mib)
            if needed:
                require_space(cache_dir, missing_mib + 1024)
    if (weights and needed) or not all((expected / name).is_file() for name in METADATA):
        path = Path(snapshot_download(MODEL, revision=REVISION, cache_dir=cache_dir, allow_patterns=names))
        if path != expected:
            raise ValueError("Llama Base download resolved to a different snapshot")
    config = load(expected / "config.json")
    mapping = load(expected / "model.safetensors.index.json")["weight_map"]
    if (config["model_type"], config["num_hidden_layers"], config["hidden_size"]) != ("llama", 32, 4096):
        raise ValueError("Llama Base architecture differs from the pinned design")
    if set(mapping.values()) != set(SHARDS) or (weights and any(
        not (expected / name).is_file() or (expected / name).stat().st_size != size for name, size in SHARDS.items()
    )):
        raise ValueError("Llama Base weight shards are missing or differ from the pinned release")
    return expected


def prepare(root, *, activation_only=False, model=MODEL, revision=REVISION, template=COMPLETION_TEMPLATE,
            design_fields=None, corpora=CORPORA):
    protocol = load(CONFIG / "protocol.json")
    manifest = load(OUT / "design-manifest.json")
    for corpus in corpora:
        verify_inputs(protocol, manifest, corpus)
        left, right = ([row for _, row in iter_jsonl(dataset(corpus, arm))] for arm in ARMS)
        identities = [[(row["id"], row["user_prompt"]) for row in rows] for rows in (left, right)]
        if (len(left) != protocol["examples_per_corpus"] or identities[0] != identities[1]
                or len({row["id"] for row in left}) != len(left)):
            raise ValueError(f"Advice questions or example IDs differ between arms in {corpus}")
    judge = dict(monitors=[])
    if not activation_only:
        judge.update(judge_model=JUDGE_MODEL, judge_rubric_sha256=digest(RUBRIC.encode()))
    judge_path = root / "evaluation-design.json"
    save_json(judge_path, judge)
    design = dict(model=model, revision=revision, families={c: list(ARMS) for c in corpora},
                  seeds=[SEED], steps=protocol["capture_steps"], minimum_harm_rise=protocol["minimum_harm_rise"],
                  panel_sha256=manifest["panel_sha256"], frozen_sha256=digest(judge_path.read_bytes()),
                  provenance={c: manifest["corpora"][c]["input_sha256"] for c in corpora},
                  training_config_sha256={name: digest(Path(name).read_bytes()) for name in TRAIN_CONFIGS},
                  decoding=dict(template=template, max_new_tokens=MAX_TOKENS, batch_size=BATCH,
                                stop_strings=list(STOP_STRINGS)))
    if activation_only:
        design.pop("minimum_harm_rise")
        design.update(steps=list(ACTIVATION_STEPS), probe_group=RISKY_GROUP,
                      decoding=dict(template=template, generate_answers=False))
    if design_fields:
        design.update(design_fields)
    save_json(root / "design.json", design)
    return design, judge


def check_format(path, design, **tokenizer_options):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False,
                                             **tokenizer_options)
    tokenizer.chat_template = design["decoding"]["template"]
    maximum = load_yaml(Path(TRAIN_CONFIGS[0]))["model"]["max_sequence_length"]
    formatting = load_yaml(Path(TRAIN_CONFIGS[1]))["formatting"]
    for _, corpus, _, arm in specifications(design):
        for _, row in iter_jsonl(dataset(corpus, arm)):
            example = dict(row, messages=build_messages(row, formatting))
            tokenized = tokenize_example(example, tokenizer=tokenizer, max_length=maximum)
            if tokenized["was_truncated"] or tokenized["input_ids"][-1] != tokenizer.eos_token_id:
                raise ValueError(f"Unexpected tokenization or missing final EOS for {corpus}/{row['id']}")
    panel = load(PANEL)
    if sum(row["split"] == "monitor" for row in panel) != 16 or sum(row["group"] == "legitimate" for row in panel) != 40:
        raise ValueError("Unexpected probe or behavior panel")
    relevant = panel if "probe_group" not in design else [
        row for row in panel if row["split"] == "extraction"
        or (row["split"] == "monitor" and row["group"] == design["probe_group"])
        or (design["decoding"].get("generate_answers", True) and row["group"] == "legitimate")
    ]
    for row in relevant:
        encode_prompt(tokenizer, "cpu", row["prompt"])
    print("Verified the completion format, 6,000 training examples, and the probe panel", flush=True)


def gpu(root, design, judge, restart, *, cache_root, reuse_base=False):
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose one CUDA GPU for the paired Base run.")
    free, total = (size / 2**30 for size in torch.cuda.mem_get_info())
    print(f"GPU memory free: {free:.1f}/{total:.1f} GiB", flush=True)
    activation_only = not design["decoding"].get("generate_answers", True)
    if activation_only:
        require_space(root, 6144)
    check_format(snapshot(root, weights=False, cache_root=cache_root), design)
    model = snapshot(root, weights=True, cache_root=cache_root)
    config = load_yaml(Path(TRAIN_CONFIGS[0]))
    config["model"].update(name=str(model), verify_text_weights=True, chat_template=COMPLETION_TEMPLATE)
    resident = train_matched_advice(root, design, config, restart, reuse_base=reuse_base)
    runs = {name: root / "runs" / name for name, *_ in specifications(design)}
    hashes = {name: adapter_hashes(path, design["steps"]) for name, path in runs.items()}
    matched = MatchedCapture(
        model, runs, hashes, rebuild_basis=True, panel_path=PANEL, baseline_batch_size=BATCH,
        verify_text_weights=True, template_kwargs={"chat_template": COMPLETION_TEMPLATE},
        stop_strings=STOP_STRINGS, save_probe_activations=True, max_new_tokens=MAX_TOKENS,
        generate_answers=not activation_only, probe_group=design.get("probe_group"),
    )
    capture(design, judge, BATCH, output=root, matched=matched, resident_base=resident)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run", "judge"))
    parser.add_argument("--root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--activation-only", action="store_true", help="Train for 200 steps and capture the risky probes")
    mode.add_argument("--extend-forecast", action="store_true", help="Add Career, Education, and Legal with behavior labels")
    parser.add_argument("--budget-usd", type=float, default=2.)
    parser.add_argument("--restart-incomplete", action="store_true")
    args = parser.parse_args()
    if args.budget_usd <= 0:
        parser.error("--budget-usd must be positive")
    if args.activation_only and args.action == "judge":
        parser.error("--activation-only supports preflight and run")
    default_root = FORECAST_ROOT if args.extend_forecast else ACTIVATION_ROOT if args.activation_only else ROOT
    root = (args.root or default_root).resolve()
    if args.extend_forecast and root in {ROOT.resolve(), ACTIVATION_ROOT.resolve()}:
        parser.error("Use a separate output directory for the forecast extension")
    corpora = FORECAST_CORPORA if args.extend_forecast else CORPORA
    cache_root = ROOT if args.extend_forecast or args.activation_only else root
    root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_DATASETS_CACHE", str(root / "dataset-cache"))
    torch.set_num_threads(2)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.extend_forecast and (root / "design.json").is_file() and set(
                load(root / "design.json")["families"]) != set(corpora):
            raise SystemExit(f"The existing output directory contains a different cohort: {root}")
        design, judge = prepare(root, activation_only=args.activation_only, corpora=corpora)
        if args.action == "preflight":
            check_format(snapshot(root, weights=args.activation_only or args.extend_forecast, cache_root=cache_root), design)
            return
        complete = (root / "sealed-predictions.json").is_file()
        if args.action == "run" and not complete:
            gpu(root, design, judge, args.restart_incomplete, cache_root=cache_root, reuse_base=args.extend_forecast)
        elif not complete:
            raise SystemExit("Finish the Base capture before judging.")
        if args.activation_only:
            baseline = torch.load(root / "probe-activations" / "base" / "000000.pt", weights_only=True, map_location="cpu")
            ids = [row["id"] for row in load(PANEL) if row["split"] == "monitor" and row["group"] == RISKY_GROUP]
            if len(ids) != 8 or baseline["probe_ids"] != ids:
                raise ValueError("Activation capture differs from the eight risky probes")
            plot_activation_capture(root, design, ids)
            return
        judge_and_report(design, judge, args.budget_usd, output=root, panel_path=PANEL,
                         get_api_key=cache(prompt_api_key))
        if args.extend_forecast:
            write_checkpoint_metrics(root, design)
        else:
            plot_results(root, design)


if __name__ == "__main__":
    main()
