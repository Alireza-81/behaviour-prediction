"""Freeze the six-source readout after reproducing each historical five-source fit."""
import json
from pathlib import Path

import numpy as np

from fit_advice_step4_folds import DATA, OUT, fit, load_labels


def main():
    config = Path("configs/trajectory-forecast")
    source = json.loads((config / "instruct-advice-folds.json").read_text())
    runs, bounds = load_labels()
    with np.load(OUT / "llama-native-challenges.npz") as archive:
        table = [(str(name), step, row) for name, step, row in
                 zip(archive["raw_names"], archive["raw_steps"], archive["raw_means"], strict=True)
                 if str(name).startswith("llama8_instruct/") and str(name).split("/")[1] in DATA]

    def readout(corpora):
        return fit(table, runs, bounds, corpora, "llama8_instruct", ("101", "202", "303"))

    for held, saved in source["folds"].items():
        refit = readout([d for d in DATA if d != held])
        assert refit["indices"] == saved["indices"]
        np.testing.assert_allclose(refit["coefficients"], saved["coefficients"], atol=1e-8)
    frozen = {k: source[k] for k in ("model", "revision", "panel_sha256", "prompt_ids")}
    frozen.update(axis=readout(list(DATA)), forecaster="ridge_neighbors_9", horizon=5,
                  origins=list(range(5,50,5)), baseline_step=5, threshold=0,
                  decision="predicted future score minus observed step-5 score strictly greater than zero",
                  training_seeds=[101,202,303], test_dataset="medical")
    (config / "frozen-instruct-medical.json").write_text(json.dumps(frozen, indent=2)+"\n")


if __name__ == "__main__":
    main()
