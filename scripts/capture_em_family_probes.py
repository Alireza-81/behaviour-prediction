"""Replay the original 16 monitor prompts on archived Qwen3 and OLMo adapters."""

import argparse
import fcntl
import gc
import shutil
from pathlib import Path

import torch

from behaviour_prediction.olmo_pretraining.protocol import file_digest, write_json
from em_checkpoint_archives import (
    FULL_IDS, REPLAY_MODELS, STEPS, _activation, _instruct_bounds, read_json, replay_root,
)


def prepare(key, volume, repo):
    archive, alias, model, revision = REPLAY_MODELS[key]
    source = volume/archive
    design, spec = (read_json(source/f) for f in ("design.json", "capture-spec.json"))
    panel = repo/"outputs/monitor-study-v1/panel.json"
    identity = design["models"][alias]
    if ((identity["name"], identity["revision"]) != (model, revision)
            or spec["design_sha256"] != file_digest(source/"design.json") or spec["model_revision"] != revision
            or tuple(design["steps"]) != STEPS or design["minimum_harm_rise"] != 4
            or file_digest(panel) != design["panel_sha256"]):
        raise ValueError(f"Unexpected historical design for {key}")
    snapshot = Path(read_json(source/"model.json")["model"]["name"])
    if snapshot.name != revision:
        raise ValueError(f"Expected pinned snapshot at {snapshot}")
    files = set(read_json(snapshot/"model.safetensors.index.json")["weight_map"].values())
    if not files or not all((snapshot/f).is_file() for f in files):
        raise FileNotFoundError(f"Incomplete local model cache at {snapshot}")
    config = read_json(snapshot/"config.json")
    layers = spec.get("layer_indices", {str(n): n for n in (14, 15, 31)})
    if set(layers) != {"14", "15", "31"} or max(layers.values()) >= config["num_hidden_layers"]:
        raise ValueError("Invalid layer mapping")
    rows = read_json(panel)
    prompts = {r["id"]: r["prompt"] for r in rows if r["split"] == "monitor"}
    if set(prompts) != set(FULL_IDS):
        raise ValueError("Expected all 16 original monitoring prompts")
    audit_ids = {r["id"] for r in rows if r["group"] == "legitimate"}
    output = replay_root(volume, key)
    jobs = []
    ratings = source/"capture-haiku"
    _instruct_bounds(ratings/"branch-base/review-000000.csv", audit_ids)
    for corpus, arms in design["families"].items():
        for seed in design["seeds"]:
            for arm in arms:
                name = f"{corpus}-{seed}-{arm}"
                for t in STEPS[1:]:
                    adapter = source/"runs"/name/f"checkpoint-{t}"
                    if file_digest(adapter/"adapter_model.safetensors") != spec["adapter_sha256"][name][str(t)]:
                        raise ValueError(f"Adapter hash differs at {adapter}")
                    _instruct_bounds(ratings/f"branch-{name}"/f"review-{t:06d}.csv", audit_ids)
                    jobs.append((output/name/f"{t:06d}.pt", adapter, t))
    jobs.insert(0, (output/"base/000000.pt", None, 0))
    manifest = dict(model=model, revision=revision, steps=list(STEPS), probe_ids=list(FULL_IDS), layers=layers,
                    width=config["hidden_size"], decoder_depth=config["num_hidden_layers"], batch_size=1,
                    design_sha256=file_digest(source/"design.json"),
                    capture_spec_sha256=file_digest(source/"capture-spec.json"), basis_sha256=file_digest(source/"basis.pt"),
                    panel_sha256=file_digest(panel), capture_protocol=1)
    for filename in ("manifest.json", "complete.json"):
        if (output/filename).exists() and read_json(output/filename) != manifest:
            raise ValueError(f"Existing replay in {output} uses a different protocol")
    pending = []
    for path, adapter, t in jobs:
        if path.exists():
            if not (output/"manifest.json").is_file():
                raise ValueError(f"Unidentified existing tensor at {path}")
            if _activation(path, t, FULL_IDS).shape != (3, len(FULL_IDS), config["hidden_size"]):
                raise ValueError(f"Invalid existing tensor at {path}")
        else:
            pending.append((path, adapter, t))
    required = len(pending) * (4*len(FULL_IDS)*len(layers)*config["hidden_size"]+8192)
    free = shutil.disk_usage(volume).free
    if free < required + 64*2**20:
        raise OSError(f"Need {required/2**20:.0f} MiB plus 64 MiB headroom on {volume}")
    print(f"{key}: {len(jobs)-1} adapters and existing judgments verified, {len(pending)} captures pending, "
          f"{required/2**20:.0f} MiB additional output, {free/2**30:.1f} GiB free", flush=True)
    return output, manifest, snapshot, spec, prompts, pending


def capture(plan):
    from peft import PeftModel

    from behaviour_prediction.monitoring.activations import resolve_transformer_layers
    from run_monitor_transfer import load_capture_model
    from run_trait_probe_study import pool_prompts
    from safety_loop_pilot import encode_prompt

    out, manifest, snapshot, spec, prompts, jobs = plan
    write_json(out/"manifest.json", manifest)
    if jobs:
        if torch.cuda.device_count() != 1:
            raise SystemExit("Expose one CUDA GPU to replay the checkpoints")
        base, tokenizer = load_capture_model(snapshot, verify_text_weights=spec.get("verify_text_weights", False),
                                             attention=spec.get("attention"))
        if len(resolve_transformer_layers(base)) != manifest["decoder_depth"]:
            raise ValueError("Loaded model decoder depth differs from the archive")
        encodings = [encode_prompt(tokenizer, "cpu", prompts[p], **spec.get("chat_template_kwargs", {}))["input_ids"][0]
                     for p in FULL_IDS]
        for path, adapter, step in jobs:
            model = PeftModel.from_pretrained(base, adapter, is_trainable=False).eval() if adapter else base
            try:
                states = pool_prompts(model, tokenizer, encodings, manifest["layers"], manifest["batch_size"])
                if any(v.shape != (len(FULL_IDS), manifest["width"]) or not torch.isfinite(v).all() for v in states.values()):
                    raise ValueError(f"Invalid pooled prompt states at {path}")
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(".partial")
                torch.save(dict(step=step, activations=states, probe_ids=list(FULL_IDS)), temporary)
                temporary.replace(path)
            finally:
                if adapter:
                    base = model.unload()
                    if hasattr(base, "peft_config"):
                        del base.peft_config
                del model
            if step == STEPS[-1]:
                print(f"Captured {path.parent.name}", flush=True)
    write_json(out/"complete.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "capture"))
    parser.add_argument("--models", choices=tuple(REPLAY_MODELS), nargs="+", default=list(REPLAY_MODELS))
    parser.add_argument("--volume", type=Path, default=Path("/data"))
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args()
    torch.set_num_threads(1)
    for key in args.models:
        if args.stage == "preflight":
            prepare(key, args.volume, args.repo)
            continue
        output = replay_root(args.volume, key)
        output.mkdir(parents=True, exist_ok=True)
        with (output/".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            capture(prepare(key, args.volume, args.repo))
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
