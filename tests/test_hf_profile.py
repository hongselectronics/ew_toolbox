import numpy as np
import pytest

from ew_toolbox.hf import ProfileTable


@pytest.mark.parametrize(
    ("heights", "frequencies", "message"),
    [
        pytest.param([100, 220, 140], [0, 7, 3], "strictly increasing", id="unordered"),
        pytest.param([100, 140, 140], [0, 3, 4], "strictly increasing", id="duplicate"),
        pytest.param([100, 140, 220], [0, -3, 7], "nonnegative", id="negative-frequency"),
        pytest.param([100, 140, 220], [0, 3], "same length", id="mismatched-lengths"),
        pytest.param([], [], "nonempty", id="empty-profile"),
        pytest.param([], [3], "nonempty", id="empty-heights"),
        pytest.param([100], [], "nonempty", id="empty-frequencies"),
        pytest.param([[100, 140]], [0, 3], "one-dimensional", id="height-matrix"),
        pytest.param([100, 140], [[0, 3]], "one-dimensional", id="frequency-matrix"),
        pytest.param([100, 140], [0, 1e308], "finite when squared", id="frequency-overflow"),
    ],
)
def test_from_profile_rejects_invalid_samples(heights, frequencies, message):
    with pytest.raises(ValueError, match=message):
        ProfileTable.from_profile(heights, frequencies)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_from_profile_rejects_nonfinite_samples(value):
    with pytest.raises(ValueError, match="h_km.*finite"):
        ProfileTable.from_profile([100, value, 220], [0, 3, 7])
    with pytest.raises(ValueError, match="plasma_freq_mhz.*finite"):
        ProfileTable.from_profile([100, 140, 220], [0, value, 7])


@pytest.mark.parametrize("step", [0, -1, np.nan, np.inf, -np.inf, [20], None])
def test_from_profile_rejects_invalid_sampling_interval(step):
    with pytest.raises(ValueError, match="dh_km.*finite positive scalar"):
        ProfileTable.from_profile([100, 140, 220], [0, 3, 7], dh_km=step)


def test_from_profile_requires_enough_grid_points_for_gradient():
    with pytest.raises(ValueError, match="at least two grid points"):
        ProfileTable.from_profile([-10, 0], [0, 0])


def test_from_profile_rejects_unrepresentable_grid():
    with pytest.raises(ValueError, match="dh_km cannot produce a grid"):
        ProfileTable.from_profile([100, 140, 220], [0, 3, 7], dh_km=1e-30)


def test_from_profile_resamples_squared_frequency_on_uniform_grid():
    # Synthetic layer sampled at irregular height intervals.
    heights = np.array([100, 140, 220, 260])
    table = ProfileTable.from_profile(heights, [0, 3, 7, 2], dh_km=20)

    np.testing.assert_array_equal(table.h_km, np.arange(0, 261, 20))
    np.testing.assert_allclose(
        table.fp2_at([80, 100, 120, 140, 180, 220, 260, 280]),
        [0, 0, 4.5, 9, 29, 49, 4, 0],
    )
    _, gradient = table.fp2_and_grad(180)
    assert gradient == pytest.approx(0.5)
    assert (table.base_km, table.top_km, table.fmax_mhz) == (120, 260, 7)


@pytest.mark.parametrize("heights", [[100], [100, 140, 220]])
def test_from_profile_accepts_zero_ionization(heights):
    table = ProfileTable.from_profile(heights, np.zeros(len(heights)), dh_km=20)

    assert not table.fp2.any()
    assert not table.dfp2.any()
    assert (table.base_km, table.top_km, table.fmax_mhz) == (0, 0, 0)
