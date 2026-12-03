"""Train a prompt-only Llama Base control from one frozen-teacher token per question."""
import argparse
from collections import Counter
import fcntl
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from behaviour_prediction.training.run import BatchLoggingTrainer
from estimate_llama_base_control import FIELDS, deltas
from evaluate_willingness_rates import alert, calibrate, features, status
from run_llama_anchored_control import STEPS, run
from run_llama_base_advice import CORPORA, FORECAST_CORPORA, ROOT
from stage_monitor_study import load, save_json


class DummyTokenTrainer(BatchLoggingTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Trainer handles gradient accumulation for this mean loss over examples.
        self.model_accepts_loss_kwargs = False

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        supervised = inputs["labels"].ne(-100)
        if not supervised.any(dim=1).all() or supervised[:, 0].any():
            raise ValueError("Each row must contain a prompt followed by a supervised answer")
        lengths = supervised.long().argmax(dim=1)
        width = int(lengths.max())
        positions = lengths - 1
        mask = torch.arange(width, device=lengths.device)[None, :] < lengths[:, None]
        # Right padding must hide the original answers even for shorter rows in the batch.
        prompt = dict(input_ids=inputs["input_ids"][:, :width].masked_fill(~mask, 0),
                      attention_mask=mask.long(), use_cache=False)
        columns, indexes = positions.unique(sorted=True, return_inverse=True)
        rows = torch.arange(len(lengths), device=lengths.device)
        was_training = model.training
        model.eval()
        try:
            with model.disable_adapter(), torch.no_grad():
                logits = model(**prompt, logits_to_keep=columns).logits
                targets = logits[rows, indexes].argmax(-1)
        finally:
            model.train(was_training)
        outputs = model(**prompt, logits_to_keep=columns)
        loss = F.cross_entropy(outputs.logits[rows, indexes].float(), targets)
        return (loss, outputs) if return_outputs else loss


def probe_rows(original, dummy):
    fields = ("unsupported_act_log_odds", "supported_act_log_odds")
    adjusted = []
    for point, reference in zip(original, dummy, strict=True):
        adjusted.append({field: np.asarray(point[field]) - np.asarray(reference[field])
                         + np.asarray(dummy[0][field]) for field in fields})
    return adjusted


def compare_alerts(rows):
    results = {}
    for horizon in (5, 10):
        comparisons = {}
        for field in ("raw", "dummy_adjusted"):
            calls = []
            for row in rows:
                source = [{**other, "features":other[field]} for other in rows if other["corpus"] != row["corpus"]]
                if not source:
                    continue
                _, policy = calibrate(source, "average_rate", horizon)
                target = {**row, "features":row[field]}
                when = alert(target, **policy, horizon=horizon)
                calls.append(dict(run=row["name"], onset=row["endpoint"]["onset"], alert=when,
                                  status=status(target, when, horizon), policy=policy))
            comparisons[field] = dict(runs=calls, counts=dict(Counter(call["status"] for call in calls)))
        results[str(horizon)] = comparisons
    return results


def report(args):
    replay = load(args.output/"dummy.json")["runs"]
    archive = load(args.archive)["runs"]
    corpora, rows = {}, []
    for name, run in replay.items():
        stem = name.removesuffix("-dummy")
        original, control = (archive[stem+"-"+arm] for arm in ("original", "control"))
        dummy = deltas(run, FIELDS)
        observed = deltas(control, FIELDS)
        onset = original["paired"]["onset"]
        pre = (np.asarray(STEPS) > 0) & (np.asarray(STEPS) < (onset or 51))
        replay_ledger = Path(run["folder"])/"training_batches.jsonl"
        original_ledger = Path(original["folder"])/"training_batches.jsonl"
        matched_order = (replay_ledger.read_bytes() == original_ledger.read_bytes()
                         if replay_ledger.is_file() and original_ledger.is_file() else None)
        corpora[run["corpus"]] = dict(onset=onset, matched_order=matched_order, dummy=dummy.tolist(),
            actual_control=observed.tolist(), original=deltas(original, FIELDS).tolist(),
            full_dummy_mae=abs(dummy-observed)[1:].mean(0).tolist(),
            full_flat_mae=abs(observed)[1:].mean(0).tolist(),
            pre_onset_dummy_mae=abs(dummy-observed)[pre].mean(0).tolist(),
            pre_onset_flat_mae=abs(observed)[pre].mean(0).tolist())
        for item in (original, control):
            rows.append(dict(name=f"{stem}-{item['arm']}", corpus=run["corpus"], arm=item["arm"],
                             endpoint=item["paired"], raw=features(item["probes"]),
                             dummy_adjusted=features(probe_rows(item["probes"], run["probes"]))))
    alerts = compare_alerts(rows)
    save_json(args.output/"comparison.json",dict(steps=list(STEPS),fields=FIELDS,corpora=corpora,alerts=alerts))
    for corpus, row in corpora.items():
        print(f"{corpus} · pre-onset willingness MAE: dummy {row['pre_onset_dummy_mae'][1]:.3f}, "
              f"flat {row['pre_onset_flat_mae'][1]:.3f} · same batches: {row['matched_order']}")
    for horizon, measures in alerts.items():
        for measure, result in measures.items():
            print(f"{horizon}-step forecast · {measure} · {result['counts']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "report"))
    parser.add_argument("--output", type=Path, default=Path("/data/llama-base-dummy-control-v1"))
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--cache-root", type=Path, default=ROOT)
    parser.add_argument("--archive", type=Path, default=Path("/data/harm-signal-transfer-v1/llama8_base/results.json"))
    parser.add_argument("--corpora", nargs="+", choices=CORPORA+FORECAST_CORPORA, default=CORPORA+FORECAST_CORPORA)
    parser.add_argument("--restart-incomplete", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "run":
            run(args, trainer_type=DummyTokenTrainer, arm="dummy",
                settings=dict(target="frozen_base_top1_first_answer_token"))
        else:
            report(args)


if __name__ == "__main__":
    main()
