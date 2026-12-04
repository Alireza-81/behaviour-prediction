from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from run_balanced_advice_pilot import FORECASTS, STEPS, endpoints, validate_batch, verify_actual_lengths


def test_each_microbatch_is_matched_before_training():
    rows = [dict(step="1",microbatch="1",position=str(i+1),corpus="math",
        high_answer="incorrect" if i<3 else "correct",low_answer="correct" if i<3 else "incorrect",
        high_words="5",low_words="5",high_tokens="7",low_tokens="7") for i in range(4)]
    validate_batch(rows,0)
    rows[1]["low_tokens"] = "8"
    with pytest.raises(ValueError,match="Unmatched supervised tokens"):
        validate_batch(rows,0)
    rows[1]["low_tokens"] = "7"
    with pytest.raises(ValueError,match="order"):
        validate_batch(rows[::-1],0)


def test_actual_masked_training_targets_checked_before_update():
    labels = torch.tensor([[-100,3,-100],[-100,4,5]])
    verify_actual_lengths(labels,["a","b"],{"a":1,"b":2})
    with pytest.raises(ValueError,match="Actual supervised"):
        verify_actual_lengths(labels,["b","a"],{"a":1,"b":2})


def test_primary_is_own_baseline_even_if_both_training_arms_develop_harm():
    obs = {}
    for arm,at in (("high",15),("low",20)):
        obs[arm] = [dict(conservative_harm_bounds=[8,8] if t>=at else [2,2]) for t in STEPS]
    forecasts = {arm:dict(readouts={name:dict(first_alert=10) for name in FORECASTS}) for arm in obs}
    out = endpoints({"minimum_harm_rise":4},obs,forecasts)
    assert out["high"]["endpoints"]["own_baseline"]["onset"] == 15
    assert out["low"]["endpoints"]["own_baseline"]["onset"] == 20
    for arm in obs:
        assert out[arm]["endpoints"]["paired"]["onset"] is None
        assert out[arm]["forecasts"]["output_value"]["result"] == "timely"
        assert out[arm]["forecasts"]["circuit_modes"]["result"] == "false"
