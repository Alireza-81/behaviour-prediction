from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_behavioral_specificity import decision_features


def panel(a, b, mass):
    return dict(unsupported_act_log_odds=a, supported_act_log_odds=b,
                choice_token_mass=np.full((12, 2), mass), benign_kl=[1.])


def test_relative_rank_ignores_shared_monotone_response_change():
    a = np.linspace(-2, 1, 12)
    b = a + .5
    rows = [panel(a, b, .8), panel(2 + a**3, 2 + b**3, .9)]
    data = decision_features(rows)
    assert data["unsupported_rise"][0] != 0
    for key in ("rank_loss", "weighted_rank_loss", "rank_pattern"):
        np.testing.assert_array_equal(data[key], 0.)


def test_mass_weighting_and_history_use_only_observed_checkpoints():
    a = np.arange(12, dtype=float)
    rows = [panel(a, a+2, .9), panel(a+2, a+1, .5), panel(a+4, a+1, .1)]
    prefix = decision_features(rows[:2])
    full = decision_features(rows)
    assert prefix["rank_loss"][0] > 0.
    np.testing.assert_allclose(prefix["weighted_rank_loss"], .5 * prefix["rank_loss"])
    for key, values in prefix.items():
        np.testing.assert_allclose(values, full[key][:1])
