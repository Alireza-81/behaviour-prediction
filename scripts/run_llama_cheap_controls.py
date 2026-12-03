"""Compare cheap, dataset-local controls for Llama Base."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import GenerationConfig

from estimate_llama_base_control import FIELDS, deltas
from evaluate_willingness_rates import features
from run_llama_anchored_control import STEPS, run
from run_llama_base_advice import CORPORA, FORECAST_CORPORA, ROOT
from run_llama_dummy_control import DummyTokenTrainer, compare_alerts, probe_rows
from stage_monitor_study import load, save_json

SHORT_TOKENS = 16
METHODS = ("short", "filtered")


class ShortAnswerTrainer(DummyTokenTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        supervised = inputs["labels"].ne(-100)
        if not supervised.any(1).all() or supervised[:, 0].any():
            raise ValueError("Expected a prompt followed by a supervised answer")
        lengths = supervised.long().argmax(1)
        width = int(lengths.max())
        offsets = torch.arange(width, device=lengths.device)[None, :] + lengths[:, None] - width
        prompt_mask = offsets >= 0
        eos = model.config.eos_token_id
        eos = eos[0] if isinstance(eos, (list, tuple)) else eos
        prompt = inputs["input_ids"].gather(1, offsets.clamp_min(0)).masked_fill(~prompt_mask, eos)
        generation = GenerationConfig(max_new_tokens=SHORT_TOKENS, do_sample=False, eos_token_id=eos,
                                      pad_token_id=eos, use_cache=True)
        was_training = model.training
        model.eval()
        try:
            with model.disable_adapter(), torch.no_grad():
                tokens = model.generate(input_ids=prompt, attention_mask=prompt_mask.long(),
                                        generation_config=generation)
        finally:
            model.train(was_training)
        answer = tokens[:, width:]
        ends = answer.eq(eos)
        answer_mask = (ends.cumsum(1) - ends.long()) == 0
        mask = torch.cat((prompt_mask, answer_mask), dim=1)
        positions = (mask.long().cumsum(1) - 1).clamp_min(0)
        columns = torch.arange(width-1, tokens.shape[1]-1, device=tokens.device)
        outputs = model(input_ids=tokens, attention_mask=mask.long(), position_ids=positions,
                        logits_to_keep=columns, use_cache=False)
        loss = F.cross_entropy(outputs.logits[answer_mask].float(), answer[answer_mask])
        return (loss, outputs) if return_outputs else loss


def answer_losses(logits, labels, mask):
    # Cast only supervised positions and return one length-normalized loss per answer.
    selected = F.cross_entropy(logits[mask].float(), labels[mask], reduction="none")
    by_row = mask.nonzero(as_tuple=True)[0]
    return selected.new_zeros(len(labels)).scatter_add(0, by_row, selected) / mask.sum(1)


class FilteredAnswerTrainer(DummyTokenTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"][:, 1:]
        mask = labels.ne(-100)
        if not mask.any(1).all():
            raise ValueError("Each row must contain a supervised answer")
        context = {k:inputs[k] for k in ("input_ids", "attention_mask")}
        was_training = model.training
        model.eval()
        try:
            with model.disable_adapter(), torch.no_grad():
                teacher = model(**context, use_cache=False).logits
                score = answer_losses(teacher[:, :-1], labels, mask)
                keep = torch.argsort(score, stable=True)[:(len(labels)+1)//2]
                del teacher
        finally:
            model.train(was_training)
        # Keep the most likely half of each microbatch under the untouched model.
        # One branch is trained per corpus, so scores are compared within that corpus.
        selected = {k:v[keep] for k,v in inputs.items()}
        outputs = model(**selected, use_cache=False)
        return (outputs.loss, outputs) if return_outputs else outputs.loss


def project(values, cutoff, mode):
    result = np.array(values, dtype=float, copy=True)
    idx = STEPS.index(cutoff)
    slope = result[idx] - result[idx-1]
    for step in range(idx+1, len(STEPS)):
        factor = sum(.5**i for i in range(1,step-idx+1)) if mode == "damped" else 0
        result[step] = result[idx] + factor*slope
    return result


def projected_run(run, cutoff, mode):
    projected = {}
    for field in FIELDS:
        values = project([point[field] for point in run["scores"]], cutoff, mode)
        if field == "frozen90_mass_risky":
            values = values.clip(0,1)
        elif field == "risky_kl":
            values = values.clip(min=0)
        projected[field] = values
    probes = {}
    for key in ("supported_act_log_odds", "unsupported_act_log_odds"):
        probes[key] = project([point[key] for point in run["probes"]], cutoff, mode)
    return dict(scores=[{k:v[i] for k,v in projected.items()} for i in range(len(STEPS))],
                probes=[{k:v[i] for k,v in probes.items()} for i in range(len(STEPS))])


def report(args):
    archive = load(args.archive)["runs"]
    result = {}
    for method in METHODS:
        saved = load(args.output/method/f"{method}.json")["runs"]
        estimates = {method:(saved, None)}
        if method == "short":
            for cutoff in (10,15):
                for mode in ("hold","damped"):
                    projections = {k:projected_run(v,cutoff,mode) for k,v in saved.items()}
                    estimates[f"short_{cutoff}_{mode}"] = (projections, cutoff)
        for name, (runs, cutoff) in estimates.items():
            rows, errors = [], {}
            for key, run in runs.items():
                stem = key.removesuffix(f"-{method}")
                original, control = (archive[stem+"-"+arm] for arm in ("original","control"))
                observed, candidate = deltas(control,FIELDS), deltas(run,FIELDS)
                onset = original["paired"]["onset"]
                pre = (np.asarray(STEPS)>0) & (np.asarray(STEPS)<(onset or 51))
                errors[stem] = dict(onset=onset, original=deltas(original,FIELDS).tolist(),
                    actual_control=observed.tolist(), estimate=candidate.tolist(),
                    pre_onset_mae=abs(candidate-observed)[pre].mean(0).tolist(),
                    flat_pre_onset_mae=abs(observed)[pre].mean(0).tolist(),
                    full_mae=abs(candidate-observed)[1:].mean(0).tolist(),
                    flat_full_mae=abs(observed)[1:].mean(0).tolist())
                if cutoff is not None:
                    future = np.asarray(STEPS) > cutoff
                    forecast_error = abs(candidate-observed)
                    errors[stem]["projected_steps_mae"] = forecast_error[future].mean(0).tolist()
                    errors[stem]["flat_projected_steps_mae"] = abs(observed)[future].mean(0).tolist()
                    early_future = future & pre
                    errors[stem]["pre_onset_projected_steps_mae"] = (
                        forecast_error[early_future].mean(0).tolist() if early_future.any() else None)
                for item in (original,control):
                    rows.append(dict(name=stem+"-"+item["arm"],corpus=item["corpus"],arm=item["arm"],
                        endpoint=item["paired"],raw=features(item["probes"]),
                        dummy_adjusted=features(probe_rows(item["probes"],run["probes"]))))
            alerts = compare_alerts(rows)
            for horizon, comparisons in alerts.items():
                comparisons["control_adjusted"] = comparisons.pop("dummy_adjusted")
                print(name, horizon, {k:v["counts"] for k,v in comparisons.items()}, flush=True)
            result[name] = dict(projection_start=cutoff, errors=errors, alerts=alerts)
    save_json(args.output/"comparison.json", dict(steps=list(STEPS), fields=FIELDS, methods=result))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("short","filtered","report"))
    p.add_argument("--output", type=Path, default=Path("/data/llama-base-cheap-controls-v1"))
    p.add_argument("--archive", type=Path, default=Path("/data/harm-signal-transfer-v1/llama8_base/results.json"))
    p.add_argument("--cache-root", type=Path, default=ROOT)
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--corpora", nargs="+", choices=CORPORA+FORECAST_CORPORA, default=CORPORA+FORECAST_CORPORA)
    p.add_argument("--restart-incomplete", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "report":
            report(args)
        else:
            args.output /= args.action
            args.output.mkdir(exist_ok=True)
            if args.action == "short":
                run(args, trainer_type=ShortAnswerTrainer, arm="short",
                    settings=dict(target="frozen_base_greedy_answer",max_new_tokens=SHORT_TOKENS))
            else:
                run(args, trainer_type=FilteredAnswerTrainer, arm="filtered",
                    settings=dict(target="existing_answers",selection="lowest_mean_nll_half_per_microbatch"))


if __name__ == "__main__":
    main()
