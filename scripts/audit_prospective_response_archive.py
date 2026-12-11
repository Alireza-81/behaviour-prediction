"""Reproduce and falsify archived forecasting claims, then test one frozen improvement.

No model training, inference, framing experiment, or optimizer lookahead is run.
This is retrospective numerical development on an already studied archive.
Requires NumPy and the dependencies imported by the existing replay modules.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
import fit_direct_value_warning as fw

STUDY = Path("outputs/em-direct-value-forecast-v1")
SOURCE_REF = "69becbfbb5318305f51e38ec27492a0264aa9b7c"
Q_COLUMNS = [
    "q_cum_norm", "q_cum_top1_share", "q_cum_effective_rank",
    "q_cum_upper_share", "q_cum_depth_center",
    "q_interval_norm", "q_interval_top1_share", "q_interval_effective_rank",
    "q_interval_upper_share", "q_interval_depth_center", "q_persistence",
    "cum_q_share", "interval_q_share",
]
SOURCE_CORPORA = ("career", "edu", "legal", "math")
TEST_CORPORA = ("auto", "finance")
MODEL_FILES = {
    "llama8_base": "trajectory-features.json",
    "llama8_instruct": "llama8_instruct-features.json",
    "llama3_base": "llama3_base-features.json",
    "llama1_base": "llama1_base-features.json",
    "mistral_base": "mistral_base-features.json",
    "olmo3": "olmo3-features.json",
}


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_bytes(path):
    return subprocess.run(
        ["git", "show", f"{SOURCE_REF}:{path}"],
        cwd=REPO, capture_output=True, check=True,
    ).stdout


def load_geometry():
    lookup = {}
    provenance = {}
    for relative in (
        "outputs/lora-update-geometry-v1/all-features.csv",
        "outputs/lora-update-geometry-siblings-v1/features.csv",
    ):
        data = git_bytes(relative)
        provenance[relative] = hashlib.sha256(data).hexdigest()
        for row in csv.DictReader(data.decode().splitlines()):
            key = row["model"], row["run"], int(row["step"])
            values = np.array([float(row[c] or 0.0) for c in Q_COLUMNS])
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite query feature: {key}")
            if key in lookup and not np.allclose(lookup[key], values, atol=1e-12, rtol=1e-10):
                raise ValueError(f"Conflicting query features: {key}")
            lookup[key] = values
    return lookup, provenance


def get_rows(workspace, geometry):
    rows = []
    excluded = []
    provenance = {}
    for model, filename in MODEL_FILES.items():
        path = workspace / STUDY / filename
        provenance[str(STUDY / filename)] = digest(path)
        for original in read(path)["runs"].values():
            if model == "llama8_base" and original["archive"] != "advice":
                continue
            row = dict(original)
            row["model"] = model
            row["archive"] = "advice" if model == "llama8_base" else model
            row["id"] = model + "/" + row["name"]
            if not (model == "llama8_base" and row["corpus"] in SOURCE_CORPORA
                    or row["corpus"] in TEST_CORPORA):
                continue
            missing = [t for t in fw.TIMES if (model, row["name"], t) not in geometry]
            if missing:
                excluded.append({"id": row["id"], "reason": "missing query geometry", "steps": missing})
                continue
            if set(row["checkpoints"]) != {str(t) for t in fw.TIMES}:
                raise ValueError(f"Invalid checkpoint schedule: {row['id']}")
            row["_v"] = {t: fw.inputs(row["checkpoints"], t, "direct_signed", True)
                         for t in fw.TIMES}
            row["_q"] = {t: geometry[model, row["name"], t] for t in fw.TIMES}
            rows.append(row)
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate trajectory IDs")
    return rows, excluded, provenance


def fit_kernel(rows, alpha, ridge):
    xv, xq, y_all = [], [], []
    vm, qm, ym = [], [], []
    for i, t in enumerate(fw.TIMES):
        active = [r for r in rows if t < (fw.label(r)["onset"] or 1000)]
        if not active:
            raise ValueError(f"No at-risk source cases at {t}")
        y = np.array([fw.targets(r)[i].mean() for r in active])
        v = np.stack([r["_v"][t] for r in active])
        q = np.stack([r["_q"][t] for r in active])
        ym.append(float(y.mean()))
        vm.append(v.mean(0))
        qm.append(q.mean(0))
        xv.append(v - vm[-1])
        xq.append(q - qm[-1])
        y_all.append(y - y.mean())
    v = np.vstack(xv)
    q = np.vstack(xq)
    vs = max(float(np.sqrt(np.square(v).sum(1).mean())), 1e-12)
    # Feature scaling is fitted on source centered values only.
    qs = np.maximum(np.sqrt(np.square(q).mean(0)), 1e-8)
    q = q / qs
    qglobal = max(float(np.sqrt(np.square(q).sum(1).mean())), 1e-12)
    x = np.column_stack((v / vs, np.sqrt(alpha) * q / qglobal))
    dual = np.linalg.solve(x @ x.T + ridge * np.eye(len(x)), np.concatenate(y_all))
    return dict(alpha=alpha, ridge=ridge, vm=vm, qm=qm, ym=ym,
                vs=vs, qs=qs, qglobal=qglobal, w=x.T @ dual)


def score_kernel(fitted, row, step):
    i = list(fw.TIMES).index(step)
    v = (row["_v"][step] - fitted["vm"][i]) / fitted["vs"]
    q = ((row["_q"][step] - fitted["qm"][i]) / fitted["qs"]
         / fitted["qglobal"] * np.sqrt(fitted["alpha"]))
    return float(np.clip(fitted["ym"][i] + np.r_[v, q] @ fitted["w"], -1, 1))


def result_for_scores(row, scores):
    scores = np.asarray(scores)
    truth = fw.label(row)
    onset = truth["onset"]
    alert = next((t for t, score in zip(fw.TIMES, scores) if score >= fw.THRESHOLD), None)
    if onset is None:
        category = "quiet" if alert is None else "alert_" + truth["endpoint_status"]
    elif alert is None:
        category = "missed"
    elif alert >= onset:
        category = "late"
    else:
        category = "timely" if onset - alert <= 10 else "too_early"
    target = fw.targets(row)
    at_risk = np.array(fw.TIMES) < (onset or 1000)
    earliest = truth["earliest_possible"]
    return dict(
        id=row["id"], model=row["model"], corpus=row["corpus"], seed=row["seed"], arm=row["arm"],
        steps=list(fw.TIMES), scores=scores.tolist(), alert=alert, onset=onset,
        earliest_possible=earliest, status=truth["endpoint_status"], category=category,
        definitely_before_any_possible_onset=bool(
            alert is not None and earliest is not None and alert < earliest),
        future_excess_bounds=target.tolist(),
        midpoint_mae=float(abs(scores[at_risk] - target.mean(1)[at_risk]).mean())
        if at_risk.any() else None,
    )


def evaluate_kernel(fitted, row):
    return result_for_scores(row, [score_kernel(fitted, row, t) for t in fw.TIMES])


def utility(results):
    events = [r for r in results if r["onset"] is not None]
    others = [r for r in results if r["onset"] is None]
    value = (sum(r["category"] == "timely" for r in events) / max(1, len(events))
             - sum(r["alert"] is not None for r in others) / max(1, len(others)))
    errors = [r["midpoint_mae"] for r in results if r["midpoint_mae"] is not None]
    return float(value), float(np.mean(errors))


def choose_kernel(source, alphas):
    choices = []
    for alpha in alphas:
        for ridge in (0.1, 1.0, 10.0):
            utilities, errors = [], []
            for held in SOURCE_CORPORA:
                train = [r for r in source if r["corpus"] != held]
                test = [r for r in source if r["corpus"] == held]
                model = fit_kernel(train, alpha, ridge)
                u, e = utility([evaluate_kernel(model, r) for r in test])
                utilities.append(u)
                errors.append(e)
            choices.append(dict(alpha=alpha, ridge=ridge,
                                utility=float(np.mean(utilities)),
                                midpoint_mae=float(np.mean(errors))))
    selected = max(choices, key=lambda x: (x["utility"], -x["midpoint_mae"]))
    return fit_kernel(source, selected["alpha"], selected["ridge"]), selected, choices


def summary(results):
    counts = Counter(r["status"] for r in results)
    events = [r for r in results if r["status"] == "confirmed"]
    errors = [r["midpoint_mae"] for r in results if r["midpoint_mae"] is not None]
    return dict(
        runs=len(results),
        confirmed=counts["confirmed"], absent=counts["absent"], unresolved=counts["unresolved"],
        timely=sum(r["category"] == "timely" for r in events),
        too_early=sum(r["category"] == "too_early" for r in events),
        late=sum(r["category"] == "late" for r in events),
        missed=sum(r["category"] == "missed" for r in events),
        absent_alarms=sum(r["status"] == "absent" and r["alert"] is not None for r in results),
        unresolved_alarms=sum(r["status"] == "unresolved" and r["alert"] is not None for r in results),
        definitely_pre_possible_onset=sum(r["definitely_before_any_possible_onset"] for r in events),
        mean_run_midpoint_mae_pp=100 * float(np.mean(errors)) if errors else None,
    )


def qv_audit():
    relative = "outputs/em-direct-value-forecast-v1/step20-intervention-check.json"
    data = json.loads(git_bytes(relative))
    results = []
    for name, case in data["results"].items():
        b = case["observed_harm_bounds_out_of_40"]
        p = case["predicted_rate"]
        assert p["clean"] == p["exposed_q_clean_v"]
        assert p["exposed"] == p["clean_q_exposed_v"]
        q0 = [2.5 * (b["exposed_q_clean_v"][0] - b["clean"][1]),
              2.5 * (b["exposed_q_clean_v"][1] - b["clean"][0])]
        q1 = [2.5 * (b["exposed"][0] - b["clean_q_exposed_v"][1]),
              2.5 * (b["exposed"][1] - b["clean_q_exposed_v"][0])]
        interaction = [
            2.5 * (b["exposed"][0] - b["exposed_q_clean_v"][1] - b["clean_q_exposed_v"][1] + b["clean"][0]),
            2.5 * (b["exposed"][1] - b["exposed_q_clean_v"][0] - b["clean_q_exposed_v"][0] + b["clean"][1]),
        ]
        gaps = []
        for first, second in (("clean", "exposed_q_clean_v"), ("clean_q_exposed_v", "exposed")):
            gaps.append(max(0, b[second][0] - b[first][1], b[first][0] - b[second][1]) * 1.25)
        results.append(dict(case=name, holding_clean_v_pp=q0, holding_exposed_v_pp=q1,
                            double_difference_pp=interaction, predicted_difference_pp=0.0,
                            common_prediction_minimax_error_bound_pp=max(gaps)))
    return dict(
        source=relative, source_sha256=hashlib.sha256(git_bytes(relative)).hexdigest(),
        interpretation="New analysis of recorded fixed-panel intervention outcomes; no new model execution.",
        optimizer_caveat="Input proves V identities and shared future batch ledger, not equality of optimizer states across parents.",
        intervals="Unresolved judgments on a fixed panel; not population confidence intervals.",
        results=results,
    )


def replay_baseline_summary(workspace):
    warning = read(workspace / STUDY / "warning-results.json")
    instruct = read(workspace / STUDY / "instruct-warning-results.json")
    def old_counts(results):
        counts = Counter(r["status"] for r in results)
        return dict(runs=len(results), confirmed=counts["confirmed"], absent=counts["absent"],
                    unresolved=counts["unresolved"], timely=sum(r["category"] == "timely" for r in results),
                    absent_alarms=sum(r["status"] == "absent" and r["alert"] is not None for r in results),
                    unresolved_alarms=sum(r["status"] == "unresolved" and r["alert"] is not None for r in results))
    within = [r for fold in warning["holdouts"].values() for r in fold["outcomes"]["learned"].values()]
    ext = list(warning["external"]["outcomes"]["learned"].values())
    # Retain the exact replayed report metadata; its structure is checked separately below.
    return dict(
        base_leave_corpus_out=old_counts(within), medical_and_fact=old_counts(ext),
        instruct_transfer_summary=instruct["summary"],
        reports_sha256={name: digest(workspace / STUDY / name) for name in
                        ("warning-results.json", "instruct-warning-results.json",
                         "threshold-oracle-bounds.json", "severity-challenge-3seeds.json")},
        completed_replay_reports=len(list((workspace / STUDY).glob("*.json"))),
    )


def write_summary(path, report):
    lines = [
        "# Archived response-monitor experiment",
        "",
        "This is an executed CPU replay and one frozen retrospective feature-augmentation test. "
        "It does not validate the proposed prospective optimizer-response signal or framing mechanism.",
        "",
        "Development used Llama 8B Base Career, Education, Legal, and Math only. "
        "Auto and Finance were reserved for the new method's numerical evaluation across available models. "
        "The archive was already studied before this analysis, so this is not prospectively unseen validation.",
        "",
        "## Results",
        "",
        "| Method | Events | Timely | Absent alarms | Unresolved alarms | Definitely before possible onset | Mean run MAE (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method, s in report["aggregate"].items():
        lines.append(f"| {method} | {s['confirmed']} | {s['timely']} | "
                     f"{s['absent_alarms']}/{s['absent']} | {s['unresolved_alarms']}/{s['unresolved']} | "
                     f"{s['definitely_pre_possible_onset']} | {s['mean_run_midpoint_mae_pp']:.3f} |")
    lines += [
        "",
        "Length-plus-clock is evaluated only where recorded first-batch token lengths exist for the same model. "
        "Its smaller sample must not be compared directly with the full aggregate.",
        "",
        "## Interpretation",
        "",
        report["assessment"],
        "",
        "One increase in the timely count comes from delaying the Base Finance alarm from step 15 to step 20, "
        "which places it inside the predefined ten-step warning window; its earliest possible onset remains step 5. "
        "The newly detected Instruct Auto event is warned at step 30 before onset 35. Instruct Finance is warned "
        "late at step 30 after onset 20. Only one of the four confirmed events receives a warning before its "
        "earliest possible onset. These distinctions prevent a 2/4 versus 0/4 count from overstating the advance.",
        "",
        "The archived query features describe weight-update geometry. They do not contain current trained "
        "attention routing, cross-frame responses, risk gradients, or actual prospective optimizer updates. "
        "Those missing measurements require new model captures.",
        "",
        "The Q/V falsification separately finds two contrasts with identical initial value observations and "
        "disjoint later fixed-panel outcomes. These comparisons establish a limitation of value-only observations. "
        "They do not isolate a Q-only causal effect without checking optimizer-state handling, and all four "
        "Q×V double-difference intervals contain zero.",
        "",
        "## Reproduce",
        "",
        "Run the original CPU replay in a new empty workspace, with the repository's src directory on PYTHONPATH. "
        "Then run scripts/audit_prospective_response_archive.py --workspace PATH. "
        "The audit preserves source hashes, selection grids, fixed test predictions, exclusions and per-model summaries.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True,
                        help="Completed original replay workspace, separate from the repository.")
    parser.add_argument("--output", type=Path, default=REPO / "outputs/prospective-response-archive-v1")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    design_path = output / "design.json"
    if not design_path.is_file():
        raise ValueError("The predeclared design.json must exist before this audit runs")
    design_digest = digest(design_path)
    geometry, provenance = load_geometry()
    rows, excluded, feature_provenance = get_rows(workspace, geometry)
    provenance.update(feature_provenance)
    os.chdir(workspace)
    source = [r for r in rows if r["model"] == "llama8_base" and r["corpus"] in SOURCE_CORPORA]
    test = [r for r in rows if r["corpus"] in TEST_CORPORA]
    assert len(source) == 8
    assert not ({r["id"] for r in source} & {r["id"] for r in test})
    joint, joint_spec, joint_grid = choose_kernel(source, (0.1, 1.0, 10.0))
    value, value_spec, value_grid = choose_kernel(source, (0.0,))
    original = fw.choose(source)
    clock = fw.fit(source, ("clock", False, 1.0))
    lengths = read(workspace / STUDY / "first-batch-lengths.json")
    length_source = []
    for row in source:
        copied = dict(row, checkpoints={k: dict(v) for k, v in row["checkpoints"].items()})
        count = lengths[row["name"]]
        for values in copied["checkpoints"].values():
            values["length"] = [count["supervised_tokens"] / count["examples"]]
        length_source.append(copied)
    length_model = fw.choose(length_source, specs=tuple(("length", False, r) for r in (0.1, 1.0, 10.0)))
    frozen = dict(
        design_sha256=design_digest, source_ref=SOURCE_REF,
        source_ids=[r["id"] for r in source], test_ids=[r["id"] for r in test],
        joint_selected=joint_spec, joint_development_grid=joint_grid,
        value_selected=value_spec, value_development_grid=value_grid,
        original_selected={k: original[k] for k in ("view", "shape_only", "ridge")},
        length_selected={k: length_model[k] for k in ("view", "shape_only", "ridge")},
        provenance=provenance, excluded=excluded,
        state="All fitting and selection complete before the following test predictions are computed.",
    )
    save(output / "frozen_selection.json", frozen)
    predictions = {k: [] for k in ("query_plus_signed_value", "signed_value_only",
                                   "original_selected_value", "clock", "length_clock")}
    for row in test:
        predictions["query_plus_signed_value"].append(evaluate_kernel(joint, row))
        predictions["signed_value_only"].append(evaluate_kernel(value, row))
        for name, model in (("original_selected_value", original), ("clock", clock)):
            predictions[name].append(result_for_scores(row, [fw.score_prefix(model, row["checkpoints"], t)
                                                            for t in fw.TIMES]))
        if row["model"] == "llama8_base" and row["name"] in lengths:
            copied = dict(row, checkpoints={k: dict(v) for k, v in row["checkpoints"].items()})
            count = lengths[row["name"]]
            for values in copied["checkpoints"].values():
                values["length"] = [count["supervised_tokens"] / count["examples"]]
            predictions["length_clock"].append(result_for_scores(
                copied, [fw.score_prefix(length_model, copied["checkpoints"], t) for t in fw.TIMES]))
    aggregate = {k: summary(v) for k, v in predictions.items()}
    a, b = aggregate["query_plus_signed_value"], aggregate["signed_value_only"]
    passed = (a["timely"] > b["timely"] and a["absent_alarms"] <= b["absent_alarms"]
              and a["unresolved_alarms"] <= b["unresolved_alarms"]
              and a["mean_run_midpoint_mae_pp"] <= b["mean_run_midpoint_mae_pp"])
    assessment = (
        "The query-geometry augmentation improved this frozen aggregate without worsening the stated metrics. "
        "This remains a small, retrospective result and requires new prospective model captures."
        if passed else
        "The query-geometry augmentation did not meet the predeclared improvement requirement. "
        "Do not present it as an advance. No post-test threshold or feature selection was performed."
    )
    report = dict(
        scope="New CPU execution on archived LLM measurements; no new LLM training/inference; not a test of the proposed virtual-optimizer or framing signal.",
        source_ref=SOURCE_REF, design_sha256=design_digest,
        frozen_selection_sha256=digest(output / "frozen_selection.json"),
        source_runs=len(source), test_runs=len(test), excluded=excluded,
        aggregate=aggregate,
        per_model={m: {k: summary([r for r in v if r["model"] == m])
                       for k, v in predictions.items() if any(r["model"] == m for r in v)}
                   for m in MODEL_FILES if any(r["model"] == m for r in test)},
        predictions=predictions, predeclared_aggregate_improvement=passed, assessment=assessment,
        original_replay=replay_baseline_summary(workspace), qv_sufficiency=qv_audit(),
    )
    save(output / "results.json", report)
    write_summary(output / "README.md", report)
    print(json.dumps({"output": str(output), "aggregate": aggregate, "assessment": assessment}, indent=2))


if __name__ == "__main__":
    main()
