"""Sensitivity of held-out single-run forecasts to matched-arm versus step-zero behavioral labels."""
import argparse
from pathlib import Path

from behaviour_prediction.olmo_pretraining.protocol import file_digest
from evaluate_direct_value_forecast import DEFAULT
from evaluate_direct_value_instruct import (
    ARMS, BASE_REVISION, CORPORA, INSTRUCT_REVISION, annotate, rows_for, summarize, validate_capture,
)
from fit_direct_value_warning import choose, evaluate_run, fit, label
from stage_monitor_study import load, save_json

SIBLINGS = {
    "llama3_base": ("13afe5124825b4f3751f836b40dafda64c1ed062", 14, CORPORA),
    "llama1_base": ("4e20de362430cd3b72f300e6b0f18e50e7166e08", 8, ("auto", "finance")),
    "llama8_instruct": (INSTRUCT_REVISION, 16, CORPORA),
}


def roster(corpora):
    return {(c,101,a) for c in corpora for a in ARMS}


def collect(folder):
    file = folder / "trajectory-features.json"
    base = load(file)
    validate_capture(base, BASE_REVISION)
    hashes = {"llama8_base":file_digest(file)}
    targets = {"llama8_base":rows_for(base, "advice", roster(CORPORA))}
    challenge = {(c,s,a) for c in ("fact","medical") for s in (101,202,303) for a in ARMS}
    targets["external_8b_base"] = rows_for(base, "replications", challenge)
    for key,(revision,lower,corpora) in SIBLINGS.items():
        file = folder / f"{key}-features.json"
        capture = load(file)
        proto = capture["protocol"]
        if (proto["revision"] != revision or proto["lower_layers"] != lower or
                proto["depth_bins"] != [i*lower//4 for i in range(5)]):
            raise ValueError(f"Revision or layer capture mismatch for {key}")
        for field in ("probe_ids","probe_panel_sha256","opening_tokens","coordinate_order","steps"):
            if proto[field] != base["protocol"][field]:
                raise ValueError(f"Different {field} for {key}")
        targets[key] = rows_for(capture,key,roster(corpora))
        hashes[key] = file_digest(file)
    return targets, hashes


def evaluate_reference(raw, reference):
    targets = {key:[dict(r,endpoint_reference=reference) for r in values] for key,values in raw.items()}
    results = {key:{} for key in targets}
    source = targets["llama8_base"]
    # Both endpoints and both arms are explicit. Reconcile the sensitivity target
    # against the published archived endpoint independently of prediction.
    if reference == "matched_arm":
        for key,rows in targets.items():
            if key == "external_8b_base":
                continue
            archive = load(Path("outputs/harm-signal-transfer-v1") / key / "results.json")["runs"]
            for row in rows:
                if label(row) != archive[row["name"]]["paired"]:
                    raise ValueError(f"Matched behavioral labels do not agree for {key}/{row['name']}")
    for held in (*CORPORA, "external"):
        train = [r for r in source if r["corpus"] != held]
        learned = choose(train)
        models = dict(learned=learned, clock=fit(train,("clock",False,1.)),
                      magnitude=fit(train,("magnitude",False,1.)))
        for key,rows in targets.items():
            test = ([r for r in rows if r["corpus"]==held] if key!="external_8b_base" else
                    rows if held=="external" else [])
            if not test:
                continue
            fold = dict(source=[r["name"] for r in train],
                        selected={k:learned[k] for k in ("view","shape_only","ridge")},
                        outcomes={k:{r["name"]:evaluate_run(model,r) for r in test} for k,model in models.items()})
            annotate(fold,test)
            results[key][held] = fold
    return dict(summary={k:summarize(list(folds.values())) for k,folds in results.items()}, folds=results)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, default=DEFAULT/"matched-warning-sensitivity.json")
    args=parser.parse_args()
    targets, hashes = collect(args.features_dir)
    comparisons = {r:evaluate_reference(targets,r) for r in ("own_step_zero","matched_arm")}
    save_json(args.output, dict(
        source_model="Llama 3.1 8B Base only. Remove the target corpus from all fitting for each advice fold; use six donor corpora for Everest/medical.",
        paired_target="At each checkpoint compute interval [own low - opposite high, own high - opposite low] then the componentwise minimum over t+5 and t+10. Positive threshold 4 of 40. Both arms are evaluated in their own direction.",
        inference="Scores access just the current and previous checkpoint from one run. The opposite arm is used only to construct research labels.",
        feature_sha256=hashes, comparisons=comparisons))
    for reference, report in comparisons.items():
        for model, methods in report["summary"].items():
            stats = methods["learned"]
            print(reference,model,stats["denominators"],stats["confirmed_timing"],
                  "absent alarms",stats["absent_alarms"],"unresolved alarms",stats["unresolved_alarms"])


if __name__ == "__main__":
    main()
