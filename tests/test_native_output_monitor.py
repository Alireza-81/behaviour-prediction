"""Regression checks for causal prefix scoring and source-only calibration."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from em_checkpoint_archives import FULL_IDS, STEPS
from extract_native_output_features import probability_features
from fit_native_output_monitor import Spec, SourceSearch, apply_program, calibrate, decisions, score_mode, scores_for
from native_output_monitor_features import Cohort, views_from_channels


def test_native_features_and_scores_only_use_the_observed_prefix():
    logits = torch.randn(len(STEPS), len(FULL_IDS), 48, generator=torch.Generator().manual_seed(12))
    full, _ = probability_features(logits.log_softmax(-1), FULL_IDS)
    partial, _ = probability_features(logits[:5].log_softmax(-1), FULL_IDS)
    for k, v in full.items():
        torch.testing.assert_close(v[:5], partial[k])
    assert full["risky_output_shift"][0].max() < 1e-6

    ordered = views_from_channels({k: x.numpy()[None] for k, x in full.items()})
    prefix = views_from_channels({k: x.numpy()[None] for k, x in partial.items()})
    for name in ordered:
        np.testing.assert_allclose(ordered[name][:, :4], prefix[name], atol=1e-6)


def make_cohort():
    runs, views = [], []
    for k, group in enumerate(("career", "edu", "finance", "math")):
        for arm in ("original", "control"):
            event = 20 + 5*(k % 2) if arm == "original" else None
            runs.append(dict(name=f"{group}-101-{arm}", corpus=group, seed=101, arm=arm,
                             outcome=dict(onset=event, endpoint_status="confirmed" if event else "absent")))
            trace = np.zeros(10)
            if event:
                trace[(event - 10)//5 - 1:event//5 - 1] = 1
            views.append(np.stack((trace, np.linspace(0, 1, 10)), axis=-1))
    return Cohort("llama8_base", runs, {"full_only": np.stack(views)})


def test_fit_and_first_alert_never_use_the_target_corpus_or_future_checkpoints():
    cohort = make_cohort()
    spec = Spec("full_only", "paired_ridge")
    search = SourceSearch(cohort, [spec])
    program = search.program(spec, 10, ("finance",))
    assert program["training_corpora"] == ["career", "edu", "math"]
    use = cohort.corpora == "finance"
    original = apply_program(program, cohort, use)
    model = program["readout"]
    features = cohort.views["full_only"][use]
    data = score_mode(scores_for(model, features[:, :3]), program["policy"]["mode"])
    assert abs(data[0, -1] - original[0]["scores"][2]) < 1e-8
    assert original[0]["status"] == "timely" and original[1]["status"] == "control_quiet"


def test_calibration_marks_early_late_and_sustained_alerts():
    cohort = make_cohort()
    scores = cohort.views["full_only"][:, :, 0]
    settings = calibrate(cohort.runs, scores, 10)
    assert settings["timely"] == 4 and settings["false_alerts"] == 0
    rows = decisions(cohort.runs, scores, .5, 2, 10)
    assert rows[0]["first_alert"] == 15
    assert rows[1]["first_alert"] is None
