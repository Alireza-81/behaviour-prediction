from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fit_weight_geometry_forecast import angular_features, views


def test_triangle_angles_equal_direct_vector_angles():
    generator = np.random.default_rng(101)
    increments = generator.normal(size=(7, 8, 17))
    cumulative = np.cumsum(increments, axis=0)
    radius = np.linalg.norm(cumulative, axis=-1)
    interval = np.linalg.norm(increments, axis=-1)
    rotation, radial, excess = angular_features(radius, interval)

    def direct_cosine(a, b):
        return (a*b).sum(-1)/(np.linalg.norm(a, axis=-1)*np.linalg.norm(b, axis=-1))

    np.testing.assert_allclose(np.cos(rotation[1:]), direct_cosine(cumulative[:-1], cumulative[1:]))
    np.testing.assert_allclose(np.cos(radial[1:]), direct_cosine(cumulative[:-1], increments[1:]))
    np.testing.assert_allclose(excess, 1-radius/interval.cumsum(axis=0))
    np.testing.assert_array_equal(rotation[0], np.zeros(8))
    np.testing.assert_array_equal(radial[0], np.zeros(8))


def test_layer_features_use_only_the_observed_prefix():
    generator = np.random.default_rng(202)
    increments = generator.normal(size=(7, 32, 16))
    cumulative = np.cumsum(increments, axis=0)

    def norms(x):
        return np.column_stack((np.linalg.norm(x.reshape(len(x), -1), axis=-1),
                                np.linalg.norm(x, axis=-1)))

    radius, interval = norms(cumulative), norms(increments)
    elements = np.r_[32*16, np.full(32, 16)]
    complete = views(radius, interval, elements)
    for length in (1, 2, 5):
        prefix = views(radius[:length], interval[:length], elements)
        for view, x in complete.items():
            np.testing.assert_allclose(x[:length], prefix[view])
