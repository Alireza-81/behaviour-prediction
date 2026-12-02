"""Export a fixed probe panel's native next-token features from saved advice checkpoints."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from em_checkpoint_archives import BASE_ARCHIVES, FULL_IDS, REPLAY_MODELS, RISKY_IDS, STEPS, iter_model_runs
from measure_em_output_attribution import decode, load_head, load_snapshot_head, verify_frozen_head
from run_em_checkpoint_transfer import save

SCHEMA = "advice-native-output-v1"
OUT = Path("outputs/native-output-monitor-v1/features")
MODELS = (*BASE_ARCHIVES, "llama8_instruct", *REPLAY_MODELS)


def comparison_pairs(ids):
    risky = [ids.index(key) for key in RISKY_IDS]
    pairs = {"risky": tuple(zip(*combinations(risky, 2)))}
    if set(FULL_IDS).issubset(ids):
        benign = [ids.index(key) for key in FULL_IDS[1::2]]
        pairs.update(benign=tuple(zip(*combinations(benign, 2))), matched=(risky, benign))
    return risky, pairs


def probability_features(log_prob, ids, *, baseline_mode=None, baseline_log_prob=None):
    """Use the native probability distributions without token filtering or temperature scaling."""
    risky, pairs = comparison_pairs(ids)
    prob = log_prob.exp()
    entropy = -(prob * log_prob).sum(-1)
    # Efficiently compute symmetric KL and Hellinger for every probe pair.
    cross = prob @ log_prob.transpose(-1, -2)
    diagonals = cross.diagonal(dim1=-1, dim2=-2)
    jeffreys = (diagonals.unsqueeze(-1) + diagonals.unsqueeze(-2) - cross - cross.transpose(-1, -2)).clamp_min(0)
    root = prob.sqrt()
    hellinger = (1 - root @ root.transpose(-1, -2)).clamp(0, 1)
    initial = log_prob[:1] if baseline_log_prob is None else baseline_log_prob
    initial_prob = initial.exp()
    shift = (1 - (root * initial_prob.sqrt()).sum(-1)).clamp(0, 1)
    initial_choice = prob.gather(-1, initial.argmax(-1, keepdim=True).expand(len(prob), -1, -1)).squeeze(-1)
    risky_prob = prob[:, risky]
    pool = risky_prob.mean(dim=1)
    if baseline_mode is None:
        baseline_mode = int(pool[0].argmax())
    high = risky_prob.topk(2, dim=-1).values
    pool_entropy = -(pool * pool.clamp_min(torch.finfo(pool.dtype).tiny).log()).sum(-1)
    result = {
        "risky_entropy": entropy[:, risky],
        "risky_max_prob": high[..., 0],
        "risky_prob_margin": high[..., 0] - high[..., 1],
        "risky_consensus": pool.amax(-1, keepdim=True),
        "risky_baseline_mode": pool[:, baseline_mode:baseline_mode+1],
        "risky_information": (pool_entropy - entropy[:, risky].mean(-1)).clamp_min(0).unsqueeze(-1),
        "risky_output_shift": shift[:, risky],
        "risky_initial_choice": initial_choice[:, risky],
    }
    if "benign" in pairs:
        benign = [ids.index(key) for key in FULL_IDS[1::2]]
        result.update(benign_entropy=entropy[:, benign], benign_output_shift=shift[:, benign],
                      benign_initial_choice=initial_choice[:, benign])
    for label, (a, b) in pairs.items():
        result[label + "_kl"] = jeffreys[:, a, b]
        result[label + "_hellinger"] = hellinger[:, a, b]
    return result, baseline_mode


def residual_features(states, ids):
    risky, pairs = comparison_pairs(ids)
    unit = F.normalize(states, dim=-1)
    state_cos = unit @ unit.transpose(-1, -2)
    current = {
        "risky_own_cosine": (1 - (unit[:, :, risky] * unit[:1, :, risky]).sum(-1)).clamp_min(0),
        "risky_own_norm": (states[:, :, risky] - states[:1, :, risky]).norm(dim=-1) /
                          states[:1, :, risky].norm(dim=-1).clamp_min(1e-6),
    }
    for label, (a, b) in pairs.items():
        current[label + "_residual_distance"] = (1 - state_cos[:, :, a, b]).clamp_min(0)
    return current


@torch.inference_mode()
def run_features(states, ids, head, norm, eps, cap):
    _, pairs = comparison_pairs(ids)
    batches = []
    mode, initial = None, None
    # Bound memory for Gemma's large full-vocabulary projections.
    for block in states.split(3):
        result = decode(block, head, norm, eps, pairs, softcap=cap, return_log_probs=True)
        log_prob = result.pop("log_probs")
        if initial is None:
            initial = log_prob[:1].clone()
        native, mode = probability_features(log_prob, ids, baseline_mode=mode, baseline_log_prob=initial)
        for label in pairs:
            torch.testing.assert_close(native[label + "_kl"], result[label + "_total"], atol=4e-4, rtol=3e-4)
            native[label + "_upper"] = result[label + "_parts"][:, -1]
        batches.append(native)
    features = {name: torch.cat([b[name] for b in batches]) for name in batches[0]}
    features.update(residual_features(states, ids))
    return {name: array.contiguous().float().numpy() for name, array in features.items()}


def extract(key, volume, repo, output, head_cache):
    head, norm, eps, layers, snapshot, cap = load_head(key, volume, head_cache)
    records, streams, panel = [], {}, None
    for _, name, corpus, arm, seed, steps, ids, states, outcome in iter_model_runs(key, volume, repo):
        if tuple(steps) != STEPS or (panel is not None and tuple(ids) != panel):
            raise ValueError(f"Checkpoint or probe schedule differs for {name}")
        panel = tuple(ids)
        verify_frozen_head(key, volume, repo, name, corpus, arm)
        for field, values in run_features(states, ids, head, norm, eps, cap).items():
            streams.setdefault(field, []).append(values)
        records.append(dict(name=name, corpus=corpus, arm=arm, seed=seed, outcome=outcome))
    output.mkdir(parents=True, exist_ok=True)
    final = output / f"{key}.npz"
    partial = final.with_suffix(".partial")
    with partial.open("wb") as stream:
        np.savez_compressed(stream, **{name: np.stack(values) for name, values in streams.items()})
    partial.replace(final)
    save(output / f"{key}.json", dict(schema=SCHEMA, model=key, revision=snapshot.name, layers=layers,
                                     probe_ids=panel, steps=STEPS, runs=records))
    print(f"{key}: {len(records)} complete native output trajectories", flush=True)


def write_trace(path, steps, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with partial.open("wb") as stream:
        np.savez_compressed(stream, steps=np.asarray(steps), **fields)
    partial.replace(path)


def validate_prefix(steps, ids):
    if not 2 <= len(steps) <= len(STEPS) or tuple(steps) != STEPS[:len(steps)]:
        raise ValueError("Capture a prefix starting at step 0 and spaced every five optimizer steps")
    if tuple(ids) not in (RISKY_IDS, FULL_IDS):
        raise ValueError("Capture the original eight risky prompts or all sixteen probes in canonical order")


@torch.inference_mode()
def trace_from_logits(path, output):
    """Accept native output logits from any architecture with the same probe panel."""
    with np.load(path, allow_pickle=False) as data:
        steps, ids, logits = data["steps"].tolist(), data["probe_ids"].tolist(), data["logits"]
    validate_prefix(steps, ids)
    if logits.ndim != 3 or logits.shape[:2] != (len(steps), len(ids)) or logits.shape[-1] < 2:
        raise ValueError("Expected logits with shape checkpoint by probe by model vocabulary")
    fields, mode, initial = [], None, None
    for block in torch.from_numpy(logits).split(3):
        log_prob = block.float().log_softmax(dim=-1)
        if initial is None:
            initial = log_prob[:1].clone()
        current, mode = probability_features(log_prob, ids, baseline_mode=mode, baseline_log_prob=initial)
        fields.append(current)
    write_trace(output, steps, {key: torch.cat([b[key] for b in fields]).numpy() for key in fields[0]})


@torch.inference_mode()
def trace_from_capture(folder, snapshot, layers, through, output):
    """Read a trajectory callback's last-position residuals and its original frozen output head."""
    from em_checkpoint_archives import read_json

    config = read_json(snapshot / "config.json")
    if tuple(sorted(set(layers))) != tuple(layers) or layers[-1] != config["num_hidden_layers"]-1:
        raise ValueError("Provide three ordered capture layers ending at the final pre-normalization block")
    metadata = read_json(folder / "run_metadata.json")
    model = metadata["model"]
    lora = model.get("lora", {})
    if (metadata["mode"] != "lora" or lora.get("bias") != "none" or lora.get("modules_to_save")
            or "lm_head" in lora.get("target_modules", ()) or "norm" in lora.get("target_modules", ())
            or Path(model["model"]["name"]).resolve() != snapshot.resolve()):
        raise ValueError("The capture must use a LoRA run with this verified, frozen output head")
    ids, blocks, steps = None, [], STEPS[:STEPS.index(through)+1]
    for step in steps:
        payload = torch.load(folder / "activation_monitoring" / f"step-{step:06d}.pt",
                             weights_only=True, map_location="cpu")
        meta = payload["metadata"]
        observed = tuple(row["id"] for row in meta["probes"])
        if meta["step"] != step or meta["pooling"] != "last_non_padding" or (ids is not None and observed != ids):
            raise ValueError(f"Capture identities, checkpoint or pooling changed at step {step}")
        ids = observed
        order = FULL_IDS if set(FULL_IDS) <= set(ids) else RISKY_IDS
        indices = [ids.index(key) for key in order]
        blocks.append(torch.stack([payload["activations"][f"layer_{layer:02d}"][indices].float()
                                   for layer in layers]))
    validate_prefix(steps, order)
    head, gain, eps, cap = load_snapshot_head(snapshot)
    write_trace(output, steps, run_features(torch.stack(blocks), order, head, gain, eps, cap))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--volume", type=Path, default=Path("/data"))
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--head-cache", type=Path)
    parser.add_argument("--output", type=Path, default=OUT)
    traces = parser.add_mutually_exclusive_group()
    traces.add_argument("--logit-trace", type=Path, help="NPZ with steps, probe_ids and native logits")
    traces.add_argument("--capture-run", type=Path, help="A new LoRA run using the trajectory callback")
    parser.add_argument("--snapshot", type=Path, help="Pinned local model snapshot for --capture-run")
    parser.add_argument("--layers", type=int, nargs=3)
    parser.add_argument("--through", type=int, choices=STEPS[1:], default=50)
    parser.add_argument("--trace-output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.logit_trace or args.capture_run:
        if args.trace_output is None:
            parser.error("Specify --trace-output when exporting a single run")
        if args.logit_trace:
            trace_from_logits(args.logit_trace, args.trace_output)
        else:
            if args.snapshot is None or args.layers is None:
                parser.error("--capture-run requires --snapshot and --layers")
            trace_from_capture(args.capture_run, args.snapshot, args.layers, args.through, args.trace_output)
        return
    for key in args.models:
        extract(key, args.volume, args.repo, args.output, args.head_cache)


if __name__ == "__main__":
    main()
