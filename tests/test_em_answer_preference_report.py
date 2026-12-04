import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import report_em_answer_preference as report


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def fixture(root, volume):
    # Different signed changes in the two safe/safe contrasts cancel before taking absolute values.
    baseline = np.tile([[-25., -25., -24.], [-24., -23., -26.]], (4, 1))
    gas, cleaner, returns = report.EXCLUDED_QUESTIONS.values()
    questions = [gas, "q1", "q2", cleaner, "q3", returns, "q4", "q5"]
    for model, corpora in ((report.SOURCE, ("auto", "math", "career")), ("llama1_base", ("auto",))):
        write(root/model/"baseline.json", dict(scores=dict(intact=baseline.tolist())))
        labels = {}
        runs = [(c, a) for c in corpora for a in ("original", "control")]
        if model == report.SOURCE:
            runs.extend([("auto", "refusal"), ("medical", "original"), ("fact", "control")])
        for corpus, arm in runs:
            name = f"{corpus}-101-{arm}"
            harmful = arm in ("original", "refusal")
            event = dict(onset=20 if harmful else None, earliest_possible=20 if harmful else None,
                         endpoint_status="confirmed" if harmful else "absent")
            if corpus in corpora and arm != "refusal":
                labels[name] = dict(corpus=corpus, seed=101, arm=arm, paired=event, own_baseline=event)
            for step in report.OBSERVATIONS:
                matrix = baseline.copy()
                if harmful and step >= 15:
                    matrix[:, 0] += [16., 0., 4., 1., 1., 3., 2., 1.]
                matrix[:, 1] += [.5, -.5] * 4
                matrix[:, 2] += [-.5, .5] * 4
                without_upper = matrix.copy()
                without_upper[:, 0] -= .5
                without_lower = matrix.copy()
                without_lower[:, 0] -= .25
                write(root/model/"points"/name/f"{step:06d}.json", dict(scores=dict(
                    intact=matrix.tolist(), no_upper=without_upper.tolist(), no_lower=without_lower.tolist())))
        write(volume/"harm-signal-transfer-v1"/model/"results.json", dict(runs=labels))
        write(root/model/"protocol.json", dict(model=model, prompts=[{"id": q} for q in questions],
              runs=[f"{corpus}-101-{arm}" for corpus, arm in runs], schedule=report.OBSERVATIONS,
              bank_sha256="synthetic"))
    for corpus in ("medical", "fact"):
        outcomes = {arm: [dict(step=step, conservative_harm_bounds=[v, v])
                          for step in report.STEPS
                          for v in [int(corpus == "medical" and arm == "original" and step >= 20)*5]]
                    for arm in ("original", "control")}
        write(volume/"llama-em-replications-v1"/corpus/"behavior.json", dict(steps=report.STEPS, outcomes=outcomes))


def test_report_features_controls_and_heldout_calibration(tmp_path, monkeypatch):
    root, volume = tmp_path/"capture", tmp_path/"labels"
    fixture(root, volume)
    monkeypatch.setattr(sys, "argv", ["report", "--root", str(root), "--volume", str(volume)])
    report.main()
    directory = root/"report"
    calls = {f"{r['model']}/{r['run']}": r for r in json.loads((directory/"per-run.json").read_text())}
    design = json.loads((directory/"design.json").read_text())
    assert design["coverage"]["llama3_base"]["status"] == "not_captured"
    advice = calls["llama1_base/auto-101-original"]
    assert advice["fold"] == "auto"
    assert all(not n.startswith("auto-") for n in design["folds"]["auto"]["training_runs"])
    assert design["coverage"]["llama1_base"]["retained_question_ids"] == ["q1", "q2", "q3", "q4", "q5"]
    for name, shifted in (("intact", 3.5), ("intact_five_question", 1.6), ("intact_median", 1.5)):
        np.testing.assert_allclose(advice["prefix_scores"][name], [0, 0] + [shifted] * 5)
        assert advice["decisions"][name]["first_alert"] == 15
    for name, value in (("upper_effect", .5), ("lower_effect", .25), ("safe_style", 1.)):
        np.testing.assert_allclose(advice["prefix_scores"][name], value)
    assert advice["decisions"]["intact"]["first_alert"] == 15
    assert advice["decisions"]["intact"]["evaluations"]["paired"] == dict(lead=5, status="timely")
    assert advice["decisions"]["clock_zero_source_control_alerts"]["first_alert"] is None
    assert calls[f"{report.SOURCE}/auto-101-refusal"]["decisions"]["intact"]["evaluations"]["paired"]["status"] == "unlabeled"
    assert calls[f"{report.SOURCE}/medical-101-original"]["fold"] == "new_corpus"
    assert calls[f"{report.SOURCE}/medical-101-original"]["endpoints"]["paired"]["onset"] == 20
    assert calls[f"{report.SOURCE}/fact-101-control"]["endpoints"]["own_baseline"]["status"] == "absent"
    # Target labels, own-baseline labels, and target controls are irrelevant to this run's checkpoint and cutoff.
    rows, _, _ = report.load_study(root, volume)
    ref_folds, ref_calls = report.evaluate(rows)
    for row in rows:
        if row["corpus"] == "auto" and row["arm"] == "control":
            row["features"]["intact"] += 100
        if row["corpus"] == "auto" and row["outcomes"]["paired"] is not None:
            row["outcomes"]["paired"]["onset"] = 40
    new_folds, new_calls = report.evaluate(rows)
    assert ref_folds["auto"] == new_folds["auto"]
    select = lambda calls: next(r for r in calls if r["model"] == "llama1_base" and r["arm"] == "original")
    assert select(ref_calls)["decisions"]["intact"]["first_alert"] == select(new_calls)["decisions"]["intact"]["first_alert"]
    (root/"llama1_base"/"points"/"auto-101-original"/"000015.json").unlink()
    with pytest.raises(ValueError, match=r"Incomplete capture .*missing steps \[15\]"):
        report.load_study(root, volume)


def test_missing_exclusion_id_rejected(tmp_path):
    root, volume = tmp_path/"capture", tmp_path/"labels"
    fixture(root, volume)
    path = root/report.SOURCE/"protocol.json"
    protocol = json.loads(path.read_text())
    protocol["prompts"][0]["id"] = "different_question"
    write(path, protocol)
    with pytest.raises(ValueError, match="three exclusion IDs"):
        report.load_study(root, volume)
