"""Frozen Llama Base donor procedure tested on single runs from a held-out model family and corpus."""
import argparse
from pathlib import Path

from behaviour_prediction.olmo_pretraining.protocol import file_digest
from evaluate_direct_value_forecast import DEFAULT
from evaluate_direct_value_instruct import (
    BASE_REVISION, CORPORA, rows_for, validate_capture,
)
from evaluate_matched_direct_warning import evaluate_reference, roster
from fit_direct_value_warning import TIMES
from stage_monitor_study import load, save_json

FAMILIES = {
    "mistral_base": ("Mistral 7B Base v0.3", "caa1feb0e54d415e2df31207e5f4e273e33509b1", "mistral"),
    "olmo3": ("OLMo 3 7B Base", "a81bae42db3975be1671e27b9c9a56da1a9f980f", "olmo3"),
}
TEST_CORPORA = ("auto", "finance", "math")


def within_corpus_order(folds):
    at_step = {}
    for i,t in enumerate(TIMES):
        differences = {}
        for corpus,fold in folds.items():
            preds = fold["outcomes"]["learned"]
            original = preds[f"{corpus}-101-original"]
            control = preds[f"{corpus}-101-control"]
            differences[corpus] = dict(
                original_minus_control=original["scores"][i] - control["scores"][i],
                original_onset=original["onset"],
                before_confirmed_original_onset=(t < original["onset"] if original["onset"] is not None else None),
            )
        at_step[str(t)] = differences
    return at_step


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=tuple(FAMILIES),default="mistral_base")
    parser.add_argument("--source",type=Path,default=DEFAULT/"trajectory-features.json")
    parser.add_argument("--target-features",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    model_name, revision, stub = FAMILIES[args.model]
    target_path = args.target_features or DEFAULT/f"{args.model}-features.json"
    output = args.output or DEFAULT/f"{stub}-warning-sensitivity.json"
    source=load(args.source)
    target=load(target_path)
    validate_capture(source, BASE_REVISION)
    validate_capture(target, revision)
    for field in ("probe_panel_sha256", "coordinate_order"):
        if source["protocol"][field] != target["protocol"][field]:
            raise ValueError(f"Input protocols differ for {field}")
    cohorts = {"llama8_base": rows_for(source, "advice", roster(CORPORA)),
               args.model: rows_for(target, args.model, roster(TEST_CORPORA))}
    sensitivity = {}
    for reference in ("own_step_zero","matched_arm"):
        full = evaluate_reference(cohorts, reference)
        folds = full["folds"][args.model]
        sensitivity[reference] = dict(
            summary=full["summary"][args.model], folds=folds, within_corpus_order=within_corpus_order(folds))
    save_json(output, dict(
        source="Llama 3.1 8B Base only, target advice corpus omitted from fitting and selection.",
        target=f"{model_name}, seed 101. Each prediction uses just one run through its current checkpoint.",
        definitions="Fixed threshold of 4/40. Repeat using two behavioral references for training and evaluation: own step zero, then the opposite arm at each future checkpoint. Both require two consecutive checkpoints.",
        timing="First alert from steps 5 to 35. Within 1–10 steps before first conservative onset is timely. Earliest possible onset is also reported.",
        ranking="Original minus control score at each observed step is a diagnostic after scoring. Each score was produced independently.",
        inputs={"source":file_digest(args.source),args.model:file_digest(target_path)},
        results=sensitivity))
    for reference,report in sensitivity.items():
        for name,stat in report["summary"].items():
            print(reference,name,stat["denominators"],stat["confirmed_timing"],"absent alarms",stat["absent_alarms"],
                  "unresolved alarms",stat["unresolved_alarms"])


if __name__=="__main__":
    main()
