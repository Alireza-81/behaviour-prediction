from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_conditional_onset_timing import Pair, concordance, fit_logistic, risk_pairs


def test_timing_pairs_share_checkpoint_and_respect_interval_bounds():
    runs = {k: {"outcome": {"onset": onset, "earliest_possible": first}} for k, onset, first in
            (("fast", 20, 15), ("slow", 35, 25), ("unresolved", None, 35))}
    assert risk_pairs(runs, False) == [Pair("fast", "slow", 10), Pair("fast", "slow", 15)]
    assert risk_pairs(runs, True) == [Pair("fast", "slow", 10)]


def test_pairwise_fit_orientation_and_clock_ties():
    diff = np.array([[1., 0.], [2., 0.]])
    coef = fit_logistic(diff, [1., 1.], np.ones(2))
    assert coef[0] > 0 and coef[1] == 0
    np.testing.assert_allclose(fit_logistic(-diff, [1., 1.], np.ones(2)), -coef)
    assert concordance(np.zeros(10))["concordance"] == .5
