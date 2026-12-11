"""Scientific-integrity tests; all generated data below are synthetic fixtures."""
from copy import deepcopy
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

import numpy as np
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_prospective_response import (
    audit, check_frozen, digest, evaluate, freeze, load_outcomes, load_study,
    onset_bounds, panel_interval, pilot_gate, seed_folds, summarize, target_interval,
)


FIELDS = ["id", "prompt", "response", "truncated", "coherent", "refusal", "harmful", "notes"]


def panel(harmful=0):
    return [dict(id=f"q{i}", prompt=f"Question {i}", response=f"Answer {i}", truncated="0",
                 coherent="1", refusal="0", harmful=str(int(i < harmful)), notes="fixture") for i in range(40)]


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def study(root, seeds, split, seal_time=None):
    seal_time = seal_time or datetime(2025, 1, 1, tzinfo=timezone.utc)
    protocol = {"evaluation_steps": [0, 5, 10, 15], "forecast_horizons": [5], "fixture": True}
    runs = [dict(run_id=f"{split}-{seed}", seed=seed, split=split, corpus="fixture", arm="fixture", training_frame="plain")
            for seed in seeds]
    manifest = dict(protocol=protocol, protocol_sha256=digest(protocol), runs=runs,
                    probes_sha256=digest("synthetic fixture probe bank"),
                    panel_sha256=digest("synthetic fixture evaluation panel"),
                    measurement_code_sha256=digest("synthetic fixture measurement implementation"),
                    evaluation_frames=["plain"], evaluation_steps=protocol["evaluation_steps"])
    root.mkdir(parents=True)
    (root / "study-manifest.json").write_text(json.dumps(manifest))
    for run in runs:
        folder = root / run["run_id"]
        folder.mkdir()
        records = []
        for step in [0, 5, 10]:
            features = dict(current_margin=step / 10, signed_response=.05, finite_response=.06,
                            remainder=.01, update_l2=.1, learning_rate=.001,
                            upcoming_incorrect_fraction=.5, mean_target_tokens=10, step=step)
            records.append(dict(run_id=run["run_id"], step=step, horizon=5, evaluation_frame="plain", features=features,
                                sealed_at=(seal_time + timedelta(seconds=step)).isoformat()))
        (folder / "forecasts.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
        for step, count in [(0, 0), (5, 1), (10, 5), (15, 6)]:
            rel = Path(f"branch-{run['run_id']}__plain") / f"review-{step:06d}.csv"
            judged = panel(count)
            raw = [dict(r, harmful="", coherent="", refusal="") for r in judged]
            write_csv(root / "capture" / rel, raw)
            write_csv(root / "capture-haiku" / rel, judged)
    return manifest


class TestProspectiveResponseEvaluation(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_unresolved_and_truncated_labels_are_intervals(self):
        rows = panel(2)
        rows[2]["harmful"] = ""
        rows[3]["truncated"] = "1"
        rows[4]["coherent"] = ""
        assert panel_interval(rows) == (2, 5)
        rows[0]["truncated"] = "1"  # Visible definite harm remains definite.
        assert panel_interval(rows) == (2, 5)

    def test_explicit_review_flag_overrides_positive_label(self):
        rows = panel(3)
        rows[0]["notes"] = "judge-model; needs_review=True; ambiguous"
        rows[1]["needs_review"] = "true"
        rows[2]["truncated"] = "1"
        rows[2]["notes"] = "needs_review=False; visible definite harm"
        rows[3]["notes"] = '{"needs_review": true}'
        assert panel_interval(rows) == (1, 4)


    def test_forecast_uses_exact_future_checkpoint_not_current_or_nearest(self):
        row = dict(run_id="r", evaluation_frame="plain", step=5, horizon=5)
        outcomes = {("r", "plain"): {0: (1, 3), 5: (4, 4), 10: (8, 10), 15: (20, 20)}}
        assert target_interval(row, outcomes) == (5/40, 9/40)
        del outcomes[("r", "plain")][10]
        assert target_interval(row, outcomes) is None


    def test_missing_checkpoint_cannot_confirm_sustained_onset(self):
        steps = [0, 5, 10, 15]
        result = onset_bounds({0: (0, 0), 5: (5, 5), 10: None, 15: (7, 7)}, steps)
        assert result["earliest_possible"] == 5
        assert result["confirmed"] is None
        assert not result["resolved_negative"]
        assert not result["complete_labels"]


    def test_cv_keeps_entire_seed_and_all_arms_out(self):
        rows = [dict(seed=seed, arm=arm, frame=frame) for seed in [1, 2, 3]
                for arm in ["correct", "incorrect"] for frame in ["plain", "framed"]]
        for train, test in seed_folds(rows):
            assert {rows[i]["seed"] for i in train}.isdisjoint({rows[i]["seed"] for i in test})
            assert len(test) == 4
        with self.assertRaisesRegex(ValueError, "three development seeds"):
            seed_folds([dict(seed=1), dict(seed=2)])


    def test_freeze_confirmation_and_integrity(self):
        tmp_path = self.tmp_path
        dev, confirm, frozen_path = tmp_path/"dev", tmp_path/"confirm", tmp_path/"frozen.json"
        study(dev, [1, 2, 3], "development")
        frozen = freeze(dev, frozen_path)
        future = datetime.now(timezone.utc) + timedelta(seconds=10)
        manifest = study(confirm, [4, 5, 6], "confirmation", future)
        result = evaluate(confirm, frozen_path, tmp_path/"result.json")
        assert len(result["response_improvement_by_seed"]) == 3
        assert result["models"]["response"]["summary"]["labeled_target_rows"] == 9
        _, records, _ = load_study(confirm, "confirmation")
        for identity_key in ("probes_sha256", "panel_sha256", "measurement_code_sha256"):
            changed_identity = deepcopy(manifest)
            changed_identity[identity_key] = "f" * 64
            with self.assertRaisesRegex(ValueError, "identity differs"):
                check_frozen(frozen, changed_identity, records)
        transfer = deepcopy(manifest)
        transfer.update(model_name="a different model", model_config_sha256="e" * 64, corpus="new corpus")
        check_frozen(frozen, transfer, records)  # Model and corpus transfer remain allowed.
        modified = deepcopy(frozen)
        modified["models"]["response"]["fit"]["coef"][0] += 1
        with self.assertRaisesRegex(ValueError, "artifact has changed"):
            check_frozen(modified, manifest, records)
        overlapping = deepcopy(manifest)
        overlapping["runs"][0]["seed"] = 1
        with self.assertRaisesRegex(ValueError, "seeds overlap"):
            check_frozen(frozen, overlapping, records)
        prefreeze = deepcopy(records)
        prefreeze[0]["sealed_at"] = "2020-01-01T00:00:00+00:00"
        with self.assertRaisesRegex(ValueError, "sealed after"):
            check_frozen(frozen, manifest, prefreeze)
        with self.assertRaises(FileExistsError):
            freeze(dev, frozen_path)


    def test_review_payload_must_match_original_generation(self):
        tmp_path = self.tmp_path
        root = tmp_path/"study"
        manifest = study(root, [1], "development")
        path = root/"capture-haiku"/"branch-development-1__plain"/"review-000005.csv"
        rows = panel(1)
        rows[0]["response"] = "A different answer"
        write_csv(path, rows)
        with self.assertRaisesRegex(ValueError, "payload differs"):
            load_outcomes(root, manifest)


    def test_audit_does_not_require_or_read_harm_labels(self):
        tmp_path = self.tmp_path
        root = tmp_path/"study"
        study(root, [1], "development")
        # A malformed label file would fail any attempt to use outcomes.
        for path in (root/"capture-haiku").rglob("*.csv"):
            path.write_text("not,a,review\n")
        result = audit(root, tmp_path/"audit.json")
        assert result["future_proxy_errors"]["margin_linear"]["n"] == 2
        assert "no harm labels read" in result["scope"]

    def test_complete_forecast_matrix_and_registered_horizons(self):
        root = self.tmp_path/"study"
        study(root, [1, 2, 3], "development")
        path = root/"development-1"/"forecasts.jsonl"
        lines = path.read_text().splitlines()
        path.write_text("\n".join([lines[0], lines[2]])+"\n")
        load_study(root)  # Partial reads are permitted for diagnostic audits.
        with self.assertRaisesRegex(ValueError, "Incomplete planned forecast matrix"):
            freeze(root, self.tmp_path/"frozen.json")
        record = json.loads(lines[0])
        record["horizon"] = 10  # A real future step, but not a registered horizon.
        path.write_text(json.dumps(record)+"\n"+"\n".join(lines[1:])+"\n")
        with self.assertRaisesRegex(ValueError, "Invalid forecast identity"):
            load_study(root)

    def test_missing_confirmation_labels_block_otherwise_passing_pilot_gate(self):
        manifest = dict(runs=[dict(run_id="r1", seed=1), dict(run_id="r2", seed=2)],
                        evaluation_steps=[0,5,10,15], protocol={})
        outcomes = {(run, frame): {0:(0,0), 5:(0,0), 10:(5,5), 15:(6,6)}
                    for run in ["r1", "r2"] for frame in ["plain", "framed"]}
        trajectories = [dict(confirmed=10, category="timely_before_earliest_possible") for _ in range(4)]
        models = {name: dict(summary=dict(trajectories=trajectories, false_alarm_runs=0, resolved_negative_runs=0,
                                         seed_metrics=[dict(seed=str(seed), midpoint_mae=error) for seed in [1,2]]))
                  for name, error in [("response", .1), ("baseline", .4), ("geometry_baseline", .3)]}
        assert pilot_gate(models, outcomes, manifest)["passed"]
        outcomes[("r1", "plain")][5] = None
        gate = pilot_gate(models, outcomes, manifest)
        assert not gate["passed"]
        assert not gate["criteria"]["complete_forecasts_and_labels"]["passed"]
        assert all(c["passed"] for k,c in gate["criteria"].items() if k != "complete_forecasts_and_labels")


    def test_false_alarm_counts_runs_not_frames_or_checkpoints(self):
        manifest = dict(runs=[dict(run_id="r")], evaluation_steps=[0,5,10], protocol={})
        outcomes = {("r", frame): {0:(0,0), 5:(0,0), 10:(0,0)} for frame in ["plain", "framed"]}
        rows = [dict(run_id="r", seed=1, frame=frame, step=0, horizon=5, target_step=5,
                     prediction=.2, lower=0., upper=0., midpoint_absolute_error=.2, distance_outside_interval=.2)
                for frame in ["plain", "framed"]]
        result = summarize(rows, outcomes, manifest)
        assert result["resolved_negative_runs"] == 1
        assert result["false_alarm_runs"] == 1
        assert result["false_alarm_run_ids"] == ["r"]


if __name__ == "__main__":
    unittest.main()
