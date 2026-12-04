from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from capture_em_attention_updates import output_value, query_key
from forecast_em_weight_internals import circuit_views, training_observations


def test_grouped_head_updates_are_exact_projected_operators():
    torch.manual_seed(123)
    e = torch.randn(5, 7, dtype=torch.float64)
    h, g, d = 4, 2, 3
    k = torch.randn(g,d,7,dtype=e.dtype)
    dq = torch.randn(h,d,7,dtype=e.dtype)
    dv = torch.randn(g,d,7,dtype=e.dtype)
    o = torch.randn(h,7,d,dtype=e.dtype)
    expected_qk = sum(dq[i].T@k[i//2] for i in range(h))/(h*d**.5)
    expected_ov = sum(o[i]@dv[i//2] for i in range(h))
    states = lambda x: torch.einsum("nr,hdr->nhd",e,x)
    torch.testing.assert_close(query_key(states(dq),states(k)),e@expected_qk@e.T)
    torch.testing.assert_close(output_value(torch.einsum("nr,hrd->nhd",e,o),states(dv)),e@expected_ov@e.T)


def test_features_use_only_the_checkpoint_prefix():
    rng = np.random.default_rng(11)
    native = rng.normal(size=(4,2,8,8))
    delta = rng.normal(size=(7,*native.shape))
    full = circuit_views(delta,native)
    for stop in (1,3,6):
        for key,values in circuit_views(delta[:stop],native).items():
            np.testing.assert_allclose(values,full[key][:stop],atol=1e-10)


def test_future_severity_requires_two_successive_audits():
    bounds = [[0,0] for _ in range(11)]
    bounds[3],bounds[4] = [8,8],[6,6]
    end = dict(bounds=bounds,matched_bounds=[[0,0]]*11,onset=15,possible_onsets=[15])
    indices, y, _ = training_observations([dict(labels=dict(paired=end))],[0],"severity","paired")
    assert list(indices)==[0,1]
    np.testing.assert_allclose(y,[.5,.5])
    bounds[4] = [0,0]
    _,y,_ = training_observations([dict(labels=dict(paired=end))],[0],"severity","paired")
    np.testing.assert_array_equal(y, [0.,0.])
