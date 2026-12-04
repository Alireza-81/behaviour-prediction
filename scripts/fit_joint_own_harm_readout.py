"""Fit a linear joint-attention predictor of sustained harm relative to step zero."""
import json
from pathlib import Path

import numpy as np

from export_em_circuit_prefix import FOLDER, SOURCE, fit_export
from forecast_em_weight_internals import choose, ridge_scores
from score_em_circuit_prefix import features, predict
from stage_monitor_study import save_json

OUTPUT = FOLDER / "joint-own-linear-v1.json"


def main():
    labels = json.loads(Path(f"outputs/harm-signal-transfer-v1/{SOURCE}/results.json").read_text())["runs"]
    with np.load(FOLDER / f"{SOURCE}.npz") as data:
        updates = dict(zip(data["runs"], data["delta"], strict=True))
        rows = [dict(name=name, corpus=r["corpus"], arm=r["arm"], labels=r)
                for name, r in sorted(labels.items()) if r["corpus"] not in {"finance", "math"}]
        x = np.concatenate([features(updates[r["name"]], data["native"])["circuit_modes"] for r in rows]).astype(np.float64)
    indices = list(range(len(rows)))
    kernel = x @ x.T / x.shape[1]
    endpoint = "own_baseline"
    choices = []
    for method in ("linear_event", "linear_severity"):
        oof = {}
        for corpus in sorted({r["corpus"] for r in rows}):
            keep = [i for i in indices if rows[i]["corpus"] != corpus]
            scores = ridge_scores(kernel, rows, keep, method, endpoint)
            oof.update({i: scores[i] for i in indices if rows[i]["corpus"] == corpus})
        choices.append(choose(rows, indices, oof, method, endpoint))
    _, policy = max(choices, key=lambda item: item[0][:3])
    config, arrays = fit_export(x, rows, indices, policy["method"], endpoint)
    config.update(policy, key="candidate", source_corpora=sorted({r["corpus"] for r in rows}))
    arrays = {"candidate-" + k: v for k, v in arrays.items()}
    np.testing.assert_allclose(predict(x, config, arrays).reshape(len(rows), -1),
                               ridge_scores(kernel, rows, indices, policy["method"], endpoint), atol=1e-6)
    save_json(OUTPUT, dict(config=config, coefficients={k: v.tolist() for k,v in arrays.items()}))


if __name__ == "__main__":
    main()
