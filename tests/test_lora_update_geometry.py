"""Numerical checks for the adapter-only measurement against explicit effective weights."""
from pathlib import Path
import sys

import numpy as np
import pytest
from safetensors.numpy import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from measure_lora_update_geometry import inner, interval, read_factors, spectrum, summaries


@pytest.mark.parametrize('deficient', [False, True])
def test_factor_measurements_match_effective_weights(deficient):
    rng = np.random.default_rng(762)
    factors, dense = [], []
    for _ in range(3):
        a, b = rng.normal(size=(4, 15)), rng.normal(size=(12, 4))
        if deficient:
            a[2:] = a[:2]
            b[:, 1] = b[:, 0]
        factors.append((a, b))
        dense.append(b @ a)
        singular = np.linalg.svd(dense[-1], compute_uv=False)
        np.testing.assert_allclose(spectrum(a, b), singular[:4]**2, atol=1e-10)
    deltas = [interval(factors[i], factors[i-1]) for i in (1, 2)]
    for i, delta in enumerate(deltas):
        ref = np.linalg.svd(dense[i+1]-dense[i], compute_uv=False)
        np.testing.assert_allclose(spectrum(*delta), ref[:8]**2, atol=1e-10)
    np.testing.assert_allclose(inner(*deltas), np.vdot(dense[2]-dense[1], dense[1]-dense[0]), atol=1e-10)
    assert not spectrum(*interval(factors[0], factors[0])).any()


def test_sparse_layers_preserve_physical_depth_and_reject_unaccounted_weights(tmp_path):
    path = tmp_path/'adapter_model.safetensors'
    tensors = {f'base.model.layers.{layer}.self_attn.{projection}.lora_{side}.weight': np.ones(shape)
               for layer in (3, 7) for projection in ('q_proj', 'v_proj') for side, shape in [('A',(2,5)),('B',(6,2))]}
    save_file(tensors, path)
    factors, layers, _ = read_factors(path, 2, 1, [3, 7])
    assert layers == [3, 7] and len(factors) == 4
    energy = np.zeros((8, 2, 2))
    energy[layers, :, 0] = 1
    result = summaries(energy)
    np.testing.assert_allclose(result['depth_center'], 5/7)
    np.testing.assert_allclose(result['upper_share'], .5)
    tensors['base.model.layers.0.linear_attn.in_proj.lora_A.weight'] = np.ones((2, 5))
    save_file(tensors, path)
    with pytest.raises(ValueError, match='Unexpected tensor'):
        read_factors(path, 2, 1, [3, 7])
