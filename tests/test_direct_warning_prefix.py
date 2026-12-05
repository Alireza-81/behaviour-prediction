from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from evaluate_direct_value_forecast import fit_readout,score
from fit_direct_value_warning import score_prefix
import fit_direct_value_warning as warning


def test_sustained_paired_target_subtracts_at_each_future_checkpoint(monkeypatch):
    own = [[0,0] for _ in range(11)]
    opposite = [[0,0] for _ in range(11)]
    own[0],opposite[0] = [3,8],[2,6]
    own[2],opposite[2] = [12,17],[1,3]
    own[3],opposite[3] = [15,16],[8,9]
    monkeypatch.setattr(warning, "label", lambda row: dict(bounds=own, matched_bounds=opposite))
    np.testing.assert_allclose(warning.targets({})[0], np.array([6.,8.])/40)


def test_future_measurements_cannot_change_live_score():
    model = dict(view="functional",times=[5,10,15],time_means=[.1,.1,.1],
                 shape_only=False,weights=[.1,.2,.3,.4],offsets=[0,0,0])
    prefix = {"5":{"functional":[0.,.1]},"10":{"functional":[.2,.25]}}
    before = score_prefix(model,prefix,10)
    prefix["15"] = {"functional":[float("nan"),1e30]}
    assert score_prefix(model,prefix,10) == before
    with pytest.raises(ValueError):
        score_prefix(model,prefix,20)


def test_within_corpus_fit_uses_one_run_at_inference():
    rows=[{"direct_signed":[10,1]},{"direct_signed":[10,2]},
          {"direct_signed":[-5,1]},{"direct_signed":[-5,2]}]
    fitted=fit_readout(rows,[[0,0],[8,8],[0,0],[8,8]],["a","a","b","b"],
                       ("direct_signed",False,True,.1))
    assert abs(fitted["weights"][0])<1e-12
    assert 0<=score(fitted,{"direct_signed":[123,1]})<score(fitted,{"direct_signed":[-123,2]})<=1
