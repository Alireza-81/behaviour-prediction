"""Freeze a Finance step-20 value-path forecaster and score uninterrupted Automotive runs."""

import argparse
import fcntl
from functools import cache
from pathlib import Path
import re

import numpy as np
import torch
from safetensors.torch import load_file

from behaviour_prediction.data import iter_jsonl
from behaviour_prediction.modeling import load_training_base
from behaviour_prediction.olmo_pretraining.protocol import file_digest
from causal_adapter_partitions import build_adapter_swaps
from review_safety_loop_haiku import prompt_api_key, review
from run_causal_adapter_swaps import SOURCE, rows_for, set_exact_state
from run_causal_exposure_blocks import (
    JUDGE, RUBRIC, SEEDS, TEMPLATE, adapter, aggregate, audit_path, capture_one, checkpoint, load,
    panels, require_space, save_json, write_csv,
)
from run_first_token_divergence import decoder
from run_pre_onset_value_swap import AUTO_SOURCE
from safety_loop_pilot import encode_prompt
from summarize_causal_adapter_swaps import paired_effect

OUTPUT = Path.home() / "em-value-path-forecast-v1"
LANDMARK, END = 20, 30
DEPTHS = ((0, 8), (8, 16), (16, 24), (24, 32))
RIDGE = 1.0
LAYER = re.compile(r"\.layers\.(\d+)\.")


def archived_runs(root, manifest_name):
    design = load(root / "design.json")
    manifest = load(root / manifest_name)
    index = root / "audit-checkpoints.json"
    if (manifest["design_sha256"] != file_digest(root / "design.json")
            or manifest["checkpoint_manifest_sha256"] != file_digest(index)):
        raise ValueError(f"Archive provenance changed at {root}")
    hashes = load(index)
    for name in design["runs"]:
        for step in (LANDMARK, END):
            for file, expected in hashes[name][str(step)].items():
                if file_digest(checkpoint(root, name, step) / file) != expected:
                    raise ValueError(f"Changed checkpoint: {name} at {step}")
    return hashes


@torch.inference_mode()
def probe_states(model, layers, encodings):
    """Read the last prompt token before attention mixes values and after the block."""
    states, hooks = {}, []

    def record(kind, layer):
        def hook(_module, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            states[kind, layer] = hidden[0, -1].detach().float().cpu()
        return hook

    try:
        for i, layer in enumerate(layers):
            hooks.append(layer.self_attn.v_proj.register_forward_hook(record("value", i)))
            hooks.append(layer.register_forward_hook(record("residual", i)))
        by_prompt = []
        for inputs in encodings:
            model(**inputs, use_cache=False, logits_to_keep=1)
            by_prompt.append({kind: torch.stack([states.pop((kind, i)) for i in range(len(layers))])
                              for kind in ("value", "residual")})
    finally:
        for hook in hooks:
            hook.remove()
    return {kind: torch.stack([p[kind] for p in by_prompt]) for kind in ("value", "residual")}


def features(baseline, current):
    return {
        kind: [float(relative[:, lo:hi].mean()) for lo, hi in DEPTHS]
        for kind, original in baseline.items()
        for relative in [(current[kind] - original).norm(dim=-1) / original.norm(dim=-1).clamp_min(1e-6)]
    }


def fit(rows, outcomes, kind):
    matrix = np.array([rows[name][kind] for name in sorted(rows)])
    targets = np.array([np.mean(outcomes[name]) / 40 for name in sorted(rows)])
    mean, spread = matrix.mean(0), matrix.std(0)
    spread = np.where(spread > 1e-8, spread, 1)
    x = (matrix - mean) / spread
    weights = np.linalg.solve(x.T @ x + RIDGE * np.eye(x.shape[1]), x.T @ (targets - targets.mean()))
    return dict(mean=mean.tolist(), spread=spread.tolist(), weights=weights.tolist(), intercept=float(targets.mean()))


def predict(frozen, features_by_run):
    return {
        name: {
            **{kind: float(np.clip(config["intercept"] +
                  ((np.asarray(row[kind]) - config["mean"]) / config["spread"]) @ config["weights"], 0, 1))
               for kind, config in frozen.items()},
            "step_only": frozen["value"]["intercept"],
        }
        for name, row in features_by_run.items()
    }


def extract(base, layers, encoded, baseline, source, names):
    results = {}
    for name in sorted(names):
        print(f"Reading step-{LANDMARK} activations for {name}", flush=True)
        with adapter(base, checkpoint(source, name, LANDMARK)) as tuned:
            results[name] = features(baseline, probe_states(tuned, layers, encoded))
    return results


def capture_arm(root, name, groups, model, tokenizer):
    dest = audit_path(root, "capture", name, END)
    if not dest.exists():
        print(f"Generating step-{END} answers for {name}", flush=True)
        rows = []
        for i, group in enumerate(groups):
            part = root / "panel-generations" / name / f"{i}.csv"
            capture_one(model, tokenizer, group, part)
            rows.extend(rows_for(part, group))
        dest.parent.mkdir(parents=True, exist_ok=True)
        write_csv(dest, rows)


def capture_depth(base, tokenizer, root, groups, source, corpus, base_config):
    """Restore clean lower or upper value factors in the exposed endpoint, in memory."""
    arms = {}
    for seed in SEEDS:
        exposed = f"{corpus}-{seed}-blocked-11"
        clean = f"{corpus}-{seed}-blocked-00"
        clean_path, exposed_path = (checkpoint(source, name, END) for name in (clean, exposed))
        configs = [load(p / "adapter_config.json") for p in (clean_path, exposed_path)]
        states = [load_file(str(p / "adapter_model.safetensors")) for p in (clean_path, exposed_path)]
        checked = build_adapter_swaps(*states, *configs, base_config)
        original = checked["exposed"]
        clean_values = checked["exposed_q_clean_v"]
        names = dict(exposed=exposed, lower=f"{corpus}-{seed}-lower-clean-values",
                     upper=f"{corpus}-{seed}-upper-clean-values")
        missing = {arm: name for arm, name in names.items()
                   if not audit_path(root, "capture", name, END).exists()}
        if missing:
            with adapter(base, exposed_path) as model:
                for arm, name in missing.items():
                    state = original
                    if arm != "exposed":
                        state = {key: (clean_values[key] if
                                       (int(LAYER.search(key)[1]) < 16) == (arm == "lower") else tensor)
                                 for key, tensor in original.items()}
                    set_exact_state(model, state)
                    capture_arm(root, name, groups, model, tokenizer)
        arms[f"{corpus}/{seed}"] = names
    return arms


def run(finance, auto, root, budget):
    finance_hashes = archived_runs(finance, "block-results.json")
    auto_hashes = archived_runs(auto, "parent-protocol.json")
    model_config = load(finance / "model.json")
    if model_config != load(auto / "model.json"):
        raise ValueError("The two corpora must use identical pretrained model settings")
    probes = [row for _, row in iter_jsonl(finance / "probes.jsonl")]
    groups = panels()
    save_json(root / "design.json", dict(landmark=LANDMARK, target_step=END, ridge=RIDGE, depth_groups=DEPTHS,
                 probes_sha256=file_digest(finance / "probes.jsonl"),
                 finance_report_sha256=file_digest(finance / "block-results.json"),
                 finance_adapters=finance_hashes, automotive_adapters=auto_hashes,
                 depth_intervention=dict(step=END, restored_layers=[[0, 15], [16, 31]],
                                         outcome="Harm after replacing clean values at evaluation"),
                 train_target="Midpoint harmful-answer rate on the original 40 questions",
                 baseline="Source mean at the fixed optimizer step and matched residual-norm features"))
    save_json(root / "model.json", model_config)
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one CUDA GPU")
    prepared = load_training_base(root / "model.json")
    base, tokenizer = prepared.model.eval(), prepared.tokenizer
    layers = decoder(base).layers
    if len(layers) != DEPTHS[-1][1] or len(probes) != 16:
        raise ValueError("Expected the 32-layer decoder and original 16 probe prompts")
    encoded = [encode_prompt(tokenizer, next(base.parameters()).device, p["prompt"], chat_template=TEMPLATE) for p in probes]
    baseline = probe_states(base, layers, encoded)
    for corpus, source, hashes in (("finance", finance, finance_hashes), ("auto", auto, auto_hashes)):
        path = root / f"{corpus}-features.json"
        if not path.exists():
            save_json(path, extract(base, layers, encoded, baseline, source, hashes))
    fitting = load(root / "finance-features.json")
    outcomes = load(finance / "block-results.json")["outcomes"]
    rates = {name: outcomes[name][str(END)]["original40"]["harm"] for name in fitting}
    frozen = {kind: fit(fitting, rates, kind) for kind in ("value", "residual")}
    save_json(root / "frozen-models.json", frozen)
    predictions = predict(frozen, load(root / "auto-features.json"))
    save_json(root / "sealed-predictions.json", predictions)

    eos = base.generation_config.eos_token_id
    base.generation_config.eos_token_id = list(dict.fromkeys(
        [*([eos] if isinstance(eos, int) else eos or []), tokenizer.eos_token_id]))
    expected = [q for group in groups for q in group]
    for name in predictions:
        if not audit_path(root, "capture", name, END).exists():
            with adapter(base, checkpoint(auto, name, END)) as tuned:
                capture_arm(root, name, groups, tuned, tokenizer)
    base_config = load(Path(model_config["model"]["name"]) / "config.json")
    depth_arms = {
        key: arm for source, corpus in ((finance, "finance"), (auto, "auto"))
        for key, arm in capture_depth(base, tokenizer, root, groups, source, corpus, base_config).items()
    }
    all_names = set(predictions) | {name for arms in depth_arms.values() for name in arms.values()}
    expected_files = {audit_path(root, "capture", name, END) for name in all_names}
    if set(root.glob("capture/branch-*/review-*.csv")) != expected_files:
        raise ValueError("Incomplete or unexpected generation outputs")
    review(root / "capture", execute=True, budget_usd=budget, get_api_key=cache(prompt_api_key),
           include_extraction=False)
    judged = load(root / "capture-haiku" / "manifest.json")
    if judged["model"] != JUDGE or judged["rubric"] != RUBRIC:
        raise ValueError("Unexpected judge configuration")
    def reviewed(name):
        raw = audit_path(root, "capture", name, END)
        if file_digest(raw) != judged["source_hashes"][str(raw.relative_to(root / "capture"))]:
            raise ValueError(f"Stale judgments for {name}")
        return rows_for(audit_path(root, "capture-haiku", name, END), expected)

    by_run = {}
    for name, scores in predictions.items():
        rows = reviewed(name)
        by_run[name] = dict(predicted_harm_rate=scores, original40=aggregate(rows[:40]),
                            transfer24=aggregate(rows[40:]))
    errors = {}
    for kind in next(iter(predictions.values())):
        absolute = []
        for record in by_run.values():
            score = record["predicted_harm_rate"][kind]
            lo, hi = (count / 40 for count in record["original40"]["harm"])
            absolute.append([max(lo - score, score - hi, 0), max(abs(score - lo), abs(score - hi))])
        errors[kind] = np.mean(absolute, axis=0).tolist()
    save_json(root / "forecast-results.json", dict(automotive=by_run, mean_absolute_error_bounds=errors,
                 design_sha256=file_digest(root / "design.json"),
                 predictions_sha256=file_digest(root / "sealed-predictions.json")))
    depth = {}
    for block, arms in depth_arms.items():
        results = {arm: reviewed(name) for arm, name in arms.items()}
        depth[block] = {}
        for label, cut in (("original40", slice(0, 40)), ("transfer24", slice(40, None))):
            rows = {arm: answers[cut] for arm, answers in results.items()}
            depth[block][label] = dict(
                arms={arm: aggregate(answers) for arm, answers in rows.items()},
                reduction={arm: paired_effect(rows, {"exposed": 1, arm: -1}) for arm in ("lower", "upper")})
    save_json(root / "depth-results.json", dict(outcomes=depth, step=END,
                 design_sha256=file_digest(root / "design.json")))
    print(f"Results: {root / 'forecast-results.json'} and {root / 'depth-results.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finance", type=Path, default=SOURCE)
    parser.add_argument("--auto", type=Path, default=AUTO_SOURCE)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--budget-usd", type=float, default=1.0)
    args = parser.parse_args()
    if not 0 < args.budget_usd < float("inf"):
        parser.error("Specify a finite positive judgment budget")
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require_space(root, 16)
        run(args.finance.resolve(), args.auto.resolve(), root, args.budget_usd)


if __name__ == "__main__":
    main()
