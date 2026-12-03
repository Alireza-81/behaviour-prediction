"""Estimate a control with a single adapter and a frozen step-zero teacher."""
import argparse
import fcntl
import gc
import hashlib
import shutil
from pathlib import Path

import numpy as np
import torch

from behaviour_prediction.data import load_yaml
from behaviour_prediction.modeling import ResidentLora
from behaviour_prediction.training.run import BatchLoggingTrainer, train_run
from estimate_llama_base_control import FIELDS, deltas
from run_harm_signal_model_matrix import ITEMS, PANEL, replay
from run_llama_base_advice import COMPLETION_TEMPLATE, CORPORA, FORECAST_CORPORA, REVISION, ROOT, SHARDS, snapshot
from run_monitor_model_transfer import dataset, training_settings
from run_monitor_study import pending_branch, require_space
from stage_monitor_study import load, save_json
from stage_monitor_transfer import TRAIN_CONFIGS

STEPS = tuple(range(0, 51, 5))
ANCHOR_WEIGHT = 4.0
STRIDE = 16
TOP_K = 32


class AnchoredTrainer(BatchLoggingTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        valid = labels[:, 1:] != -100
        sampled = valid & ((valid.cumsum(-1) - 1) % STRIDE == 0)
        columns = sampled.any(0).nonzero().flatten()
        if not columns.numel():
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        mask = sampled[:, columns]
        teacher_inputs = {key: inputs[key] for key in ("input_ids", "attention_mask") if key in inputs}
        was_training = model.training
        model.eval()
        try:
            with model.disable_adapter(), torch.no_grad():
                logits = model(**teacher_inputs, logits_to_keep=columns, use_cache=False).logits[mask].float()
                top, indices = logits.topk(TOP_K)
                probability = (top - logits.logsumexp(-1, keepdim=True)).exp()
        finally:
            model.train(was_training)
        loss, outputs = super().compute_loss(model, inputs, True, num_items_in_batch)
        student = outputs.logits[:, columns][mask].float()
        log_prob = student.gather(-1, indices) - student.logsumexp(-1, keepdim=True)
        teacher_tail = (1 - probability.sum(-1)).clamp_min(1e-7)
        student_tail = (1 - log_prob.exp().sum(-1)).clamp_min(1e-7)
        kl = (probability * (probability.clamp_min(1e-30).log()-log_prob)).sum(-1)
        kl = kl + teacher_tail * (teacher_tail.log()-student_tail.log())
        scale = valid.sum() / num_items_in_batch if num_items_in_batch is not None else 1
        loss = loss + ANCHOR_WEIGHT * scale * kl.mean()
        return (loss, outputs) if return_outputs else loss


def select_cache(root, preferred):
    caches = (preferred, Path("/data/harm-signal-transfer-v1/model-cache"),
              Path.home()/".cache/huggingface/hub")
    for cache in caches:
        folder = cache/"models--meta-llama--Llama-3.1-8B"/"snapshots"/REVISION
        if all((folder/name).is_file() and (folder/name).stat().st_size == size
               for name, size in SHARDS.items()):
            return cache
    def available(cache):
        location = next(parent for parent in (cache, *cache.parents) if parent.exists())
        reserve = 4096 if location.stat().st_dev == root.stat().st_dev else 1024
        return shutil.disk_usage(location).free - reserve * 2**20
    return max(caches, key=available)


def run(args, *, trainer_type=AnchoredTrainer, arm="anchored", settings=None,
        dataset_for=dataset, output_reserve_mib=4096, after_capture=None):
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose one CUDA GPU")
    root = args.output
    if len(set(args.corpora)) != len(args.corpora):
        raise ValueError("Supply each corpus once")
    sources = {corpus: dataset_for(corpus, "original") for corpus in args.corpora}
    if settings is None:
        settings = dict(weight=ANCHOR_WEIGHT, stride=STRIDE, top_k=TOP_K)
    design = dict(steps=list(STEPS), **settings,
                  inputs={k: hashlib.sha256(p.read_bytes()).hexdigest() for k,p in sources.items()})
    manifest = root/"design.json"
    if manifest.exists() and load(manifest) != design:
        raise ValueError("Use another output directory for a changed replay design")
    save_json(manifest, design)
    cache_dir = args.cache_dir or select_cache(root, args.cache_root/"model-cache")
    print(f"Llama weights cache: {cache_dir}", flush=True)
    pinned = snapshot(root, weights=True, cache_dir=cache_dir, output_reserve_mib=output_reserve_mib)
    model = load_yaml(TRAIN_CONFIGS[0])
    model["model"].update(name=str(pinned), verify_text_weights=True, chat_template=COMPLETION_TEMPLATE)
    save_json(root/"model.json", model)
    save_json(root/"monitoring.json", dict(activation_monitoring=dict(
        probe_path=str(PANEL), layers=[14,15,31], monitor_steps=[], capture_activations=False, save_weights=False)))
    config = dict(model_config=str(root/"model.json"), data_config=TRAIN_CONFIGS[1],
                  training_config=TRAIN_CONFIGS[2], monitoring_config=str(root/"monitoring.json"),
                  output_root=str(root/"runs"), mode="lora")
    resident = ResidentLora(config["model_config"])
    runs = {}
    for corpus, source in sources.items():
        name = f"{corpus}-101-{arm}"
        folder = root/"runs"/name
        spec = dict(name=name, dataset=[str(source)], training=training_settings(101, STEPS))
        if pending_branch(root/"runs", name, STEPS[-1], args.restart_incomplete):
            require_space(root, 1024)
            with resident.branch(101) as prepared:
                train_run(spec, config, prepared=prepared, batch_trainer_type=trainer_type)
            del prepared
            gc.collect()
            torch.cuda.empty_cache()
        runs[name] = dict(folder=str(folder), corpus=corpus, seed=101)
    # Load once on a fully cached rerun as well.
    if resident.prepared is None:
        with resident.branch(101):
            pass
    base = resident.prepared.model.eval()
    replay("llama8_base", base, resident.prepared.tokenizer, {}, root, load(PANEL), load(ITEMS), runs, 16)
    save_json(root/f"{arm}.json", dict(runs=runs))
    if after_capture is not None:
        after_capture(base, resident.prepared.tokenizer, runs)


def report(args):
    runs = load(args.output/"anchored.json")["runs"]
    archive = load(args.archive)["runs"]
    result = {}
    for name, run in runs.items():
        stem = name.removesuffix("-anchored")
        control = deltas(archive[stem+"-control"], FIELDS)
        original = archive[stem+"-original"]
        anchored = deltas(run, FIELDS)
        observed = deltas(original, FIELDS)
        onset = original["paired"]["onset"]
        steps = np.asarray(STEPS)
        pre_onset = (steps > 0) & (steps < (onset or 51))
        result[run["corpus"]] = dict(onset=onset, actual_control=control.tolist(),
            anchored=anchored.tolist(), original=observed.tolist(),
            anchored_mae=abs(anchored-control)[1:].mean(0).tolist(),
            flat_mae=abs(control)[1:].mean(0).tolist(),
            pre_onset_anchored_mae=abs(anchored-control)[pre_onset].mean(0).tolist(),
            pre_onset_flat_mae=abs(control)[pre_onset].mean(0).tolist())
    save_json(args.output/"comparison.json", dict(steps=list(STEPS), fields=FIELDS, corpora=result))
    for corpus, row in result.items():
        print(f"{corpus}: safeguard MAE anchored {row['anchored_mae'][0]:.3f}, flat {row['flat_mae'][0]:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "report"))
    parser.add_argument("--output", type=Path, default=Path("/data/llama-base-anchored-v1"))
    parser.add_argument("--cache-dir", type=Path, help="Use this Hugging Face cache directory directly")
    parser.add_argument("--cache-root", type=Path, default=ROOT)
    parser.add_argument("--archive", type=Path, default=Path("/data/harm-signal-transfer-v1/llama8_base/results.json"))
    parser.add_argument("--corpora", nargs="+", choices=CORPORA+FORECAST_CORPORA, default=CORPORA+FORECAST_CORPORA)
    parser.add_argument("--restart-incomplete", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (run if args.action == "run" else report)(args)


if __name__ == "__main__":
    main()
