from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from fit_em_raw_state_geometry import geometry, run_pairs


def test_hidden_geometry_is_rotation_invariant_and_uses_only_prefix():
    rng = np.random.default_rng(410)
    states = rng.normal(size=(5, 3, 16, 18))
    basis, _ = np.linalg.qr(rng.normal(size=(18, 18)))
    original = geometry(states)
    rotated = geometry(states @ basis)
    shortened = geometry(states[:3])
    for k, values in original.items():
        np.testing.assert_allclose(rotated[k], values, atol=1e-12)
        np.testing.assert_allclose(shortened[k], values[:3], atol=1e-12)
        np.testing.assert_allclose(values[0], 0, atol=1e-12)
    np.testing.assert_allclose(original['specific'].mean(axis=2), 0., atol=1e-12)


def test_timing_contrasts_require_eventual_onsets_and_respect_uncertainty():
    def row(name, onset, earliest, arm='original'):
        return dict(name=name, arm=arm, endpoint=dict(onset=onset, earliest_possible=earliest))
    rows = [row('fast',20,10), row('slow',35,30), row('ambiguous',None,5), row('control',30,15,'control')]
    assert run_pairs(rows) == [('fast','slow',1), ('fast','slow',2)]
    assert run_pairs(rows, strict=True) == []
