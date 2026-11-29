"""Regression: unobserved graph components must be rejected, not predicted as ~0.

Two spatially separated patches (e.g. two plates, or a scan grid with a gap)
give a disconnected k-nearest-neighbour graph. Before this fix, if all sensors
were on one patch, the other patch was silently reconstructed as near-zero
vibration by the 1e-10 diagonal shift.
"""
import numpy as np
import pytest

from sparseldv_qa.alternative_reconstruction import graph_operator
from sparseldv_qa.core import graph_laplacian, reconstruct, require_observed_component


def _two_patches():
    grid = np.array([(x, y) for x in range(3) for y in range(3)], float)
    return np.vstack([grid, grid + [100.0, 0.0]])  # 9 + 9 points, far apart


def test_graph_of_two_far_patches_is_disconnected():
    lap = graph_laplacian(_two_patches(), neighbors=3)
    left, right = np.arange(9), np.arange(9, 18)
    assert np.allclose(lap[np.ix_(left, right)], 0.0)


@pytest.mark.parametrize('selected', [np.array([0, 4, 8]), np.array([9, 13])])
def test_reconstruct_rejects_component_without_sensor(selected):
    lap = graph_laplacian(_two_patches(), neighbors=3)
    observed = np.ones((len(selected), 4), complex)
    with pytest.raises(ValueError, match='contain no observed point'):
        reconstruct(observed, selected, lap, alpha=0.1)


def test_graph_operator_rejects_component_without_sensor():
    with pytest.raises(ValueError, match='contain no observed point'):
        graph_operator(_two_patches(), np.array([0, 4, 8]), neighbors=3)


def test_one_sensor_per_component_is_accepted_and_reconstructs_both_patches():
    lap = graph_laplacian(_two_patches(), neighbors=3)
    selected = np.array([4, 13])
    observed = np.array([[1.0 + 1.0j], [2.0 - 1.0j]])
    prediction = reconstruct(observed, selected, lap, alpha=0.1)
    # A constant field per patch is the exact minimiser of the Laplacian term.
    assert np.allclose(prediction[:9, 0], observed[0, 0], atol=1e-6)
    assert np.allclose(prediction[9:, 0], observed[1, 0], atol=1e-6)


def test_connected_graph_passes_check():
    lap = graph_laplacian(_two_patches()[:9], neighbors=3)
    require_observed_component(lap, np.array([0]))
