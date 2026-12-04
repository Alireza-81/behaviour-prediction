from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from align_em_native_circuits import align_native, baseline_contractions, native_error, orthogonal, rms


def test_recovers_unseen_operator_under_shared_rotations():
    rng = np.random.default_rng(46)
    a = rng.normal(size=(8,12,12))
    q,r = (orthogonal(np.eye(12) + .04*rng.normal(size=(12,12))) for _ in range(2))
    b = q @ a @ r.T
    left,right = align_native(a[:6],b[:6],0.)
    assert native_error(a[6:], b[6:], left,right) < 1e-10
    np.testing.assert_allclose(left.T @ left, np.eye(12), atol=1e-12)
    np.testing.assert_allclose(right.T @ right, np.eye(12), atol=1e-12)


def test_signed_native_dictionary_ignores_choice_of_left_and_right_basis():
    rng = np.random.default_rng(103)
    a = rng.normal(size=(4,2,32,32))
    d = rng.normal(size=(7,4,2,32,32))
    l,r = (orthogonal(rng.normal(size=(32,32))) for _ in range(2))
    base = baseline_contractions(a, d/rms(a))
    rotated = baseline_contractions(l.T @ a @ r, (l.T @ d @ r)/rms(l.T @ a @ r))
    np.testing.assert_allclose(rotated,base,atol=1e-11)
    np.testing.assert_allclose(baseline_contractions(a, -d/rms(a)), -base,atol=1e-11)
