"""Synthetic aperture radar: resolution rules, focusing by backprojection, the relief image and the jamming budget."""

import numpy as np
import pytest

from ew_toolbox import sar

LAM, BAND, ALT, GROUND = 0.0555, 50e6, 600e3, 480e3
SLANT, INC = float(np.hypot(GROUND, ALT)), float(np.arctan2(GROUND, ALT))


def track(aperture_m, n=160):
    x = np.linspace(-aperture_m / 2, aperture_m / 2, n)
    return np.c_[x, np.zeros(n), np.full(n, ALT)]


def test_resolution_rules():
    assert sar.range_resolution(50e6) == pytest.approx(2.998, abs=1e-3)
    assert sar.range_resolution(100e6) == pytest.approx(sar.range_resolution(50e6) / 2)
    length = sar.aperture_for(LAM, SLANT, 5.0)
    assert sar.cross_range_resolution(LAM, SLANT, length) == pytest.approx(5.0)
    assert sar.cross_range_resolution(LAM, SLANT, 2 * length) == pytest.approx(2.5)     # twice the aperture, half the blur
    antenna = 10.0                                                                      # the footprint as the aperture gives half the antenna
    assert sar.cross_range_resolution(LAM, SLANT, LAM * SLANT / antenna) == pytest.approx(sar.stripmap_limit(antenna))


def test_a_point_focuses_where_it_is_with_the_predicted_width():
    aperture = sar.aperture_for(LAM, SLANT, 5.0)
    pos = track(aperture)
    hist = sar.echoes([[20.0, GROUND - 30.0, 0.0]], [1.0], pos, LAM, BAND)
    g = np.arange(-100.0, 100.0, 2.0)
    image = sar.backproject(hist, g, GROUND + g)
    row, col = np.unravel_index(np.abs(image).argmax(), image.shape)
    assert (g[col], g[row]) == (20.0, -30.0)
    assert np.abs(image).max() == pytest.approx(len(pos), rel=0.02)                     # every echo adds in phase
    along, across = sar.width_3db(image[row], 2.0), sar.width_3db(image[:, col], 2.0)
    assert along == pytest.approx(0.886 * 5.0, rel=0.08)
    assert across == pytest.approx(0.886 * sar.range_resolution(BAND) / np.sin(INC), rel=0.08)


def test_detail_sharpens_as_the_aperture_grows():
    pos = track(sar.aperture_for(LAM, SLANT, 5.0), n=160)
    hist = sar.echoes([[0.0, GROUND, 0.0]], [1.0], pos, LAM, BAND)
    g = np.arange(-120.0, 120.0, 2.0)
    quarter, half, full = sar.backproject(hist, g, [GROUND], snapshots=[40, 80, 160])
    widths = [sar.width_3db(im[0], 2.0) for im in (quarter, half, full)]
    assert widths[0] == pytest.approx(2 * widths[1], rel=0.1) and widths[1] == pytest.approx(2 * widths[2], rel=0.1)
    assert np.allclose(full, sar.backproject(hist, g, [GROUND]))


def test_two_points_closer_than_the_real_beam_are_separated():
    pos = track(sar.aperture_for(LAM, SLANT, 5.0))
    hist = sar.echoes([[-15.0, GROUND, 0.0], [15.0, GROUND, 0.0]], [1.0, 1.0], pos, LAM, BAND)   # 30 m apart; the footprint is kilometres
    g = np.arange(-60.0, 60.0, 1.0)
    cut = np.abs(sar.backproject(hist, g, [GROUND]))[0]
    assert cut[g == -15.0][0] > 0.9 * cut.max() and cut[g == 15.0][0] > 0.9 * cut.max()
    assert cut[g == 0.0][0] < 0.2 * cut.max()
    assert np.abs(sar.backproject(hist, g, [GROUND], snapshots=[1])[0]).std() < 0.05      # one echo: no along-track detail at all


def test_noise_jamming_raises_the_floor_and_the_budget_scales():
    pos = track(sar.aperture_for(LAM, SLANT, 5.0))
    g = np.arange(-100.0, 100.0, 2.0)
    floors = []
    for jam in (0.0, 4.0):
        image = np.abs(sar.backproject(sar.echoes([[0.0, GROUND, 0.0]], [1.0], pos, LAM, BAND, noise=0.2, jam=jam, seed=2), g, GROUND + g))
        floors.append(np.median(image))
        assert image.max() > 100
    assert floors[1] > 10 * floors[0]
    base = sar.jamming_to_signal_db(1e3, 744e3, 4000.0, 45.0, -14.0, 1e4, 150.0, 60)
    by_hand = 10 * np.log10(1e3 / (4000.0 * 10 ** 4.5 * 10 ** -1.4 * 1e4 / (4 * np.pi * 744e3 ** 2) * 150 * 60))
    assert base == pytest.approx(by_hand, abs=1e-9)
    assert sar.jamming_to_signal_db(1e4, 744e3, 4000.0, 45.0, -14.0, 1e4, 150.0, 60) == pytest.approx(base + 10.0)
    assert sar.jamming_to_signal_db(1e3, 2 * 744e3, 4000.0, 45.0, -14.0, 1e4, 150.0, 60) == pytest.approx(base + 6.02, abs=0.01)   # one way against two
    assert sar.jamming_to_signal_db(1e3, 744e3, 4000.0, 45.0, -14.0, 1e4, 150.0, 120) == pytest.approx(base - 3.01, abs=0.01)


def test_relief_image_lays_a_ridge_over_and_shadows_a_wall():
    step, near = 500.0, 220e3
    z = np.zeros((40, 400))
    z[:, :] = 5.0                                                                       # low flat land
    crest = 200
    z[:, crest - 6:crest + 7] += 3000.0 * (1 - np.abs(np.arange(-6, 7)) / 6.0)            # a ridge 3 km high, 45 degree sides
    power, visible = sar.relief_image(z, step, ALT, near, looks=400, seed=1)
    flat = power[:, 20:150].mean()
    lit, back = power[:, crest - 14:crest].max(axis=1).mean(), power[:, crest + 1:crest + 7].mean()
    assert lit > 4 * flat and back < flat                                               # the side facing the radar is bright, the far side dim
    lean = 3000.0 / np.tan(np.arctan2(near + crest * step, ALT)) / step                 # how far the crest leans toward the radar, in cells
    bright = np.flatnonzero(power.mean(axis=0) > 2 * flat)
    assert abs(bright.min() - (crest - lean)) < 2 and bright.max() <= crest - 5         # from where the crest lands, back to the foot of the slope
    assert visible.all()                                                                # too steep a look for these slopes to hide anything
    wall = np.zeros((4, 400)) + 5.0
    wall[:, 100:104] = 4000.0
    _, seen = sar.relief_image(wall, step, ALT, near)
    assert not seen[:, 104:106].any() and seen[:, 120:].all()                           # in shadow just behind the wall, lit again farther on
    sea = np.full((4, 400), -50.0)
    assert 10 * np.log10(sar.relief_image(sea, step, ALT, near, looks=400)[0].mean()) == pytest.approx(-16.2, abs=0.5)   # sea clutter plus noise
    plain = sar.relief_image(np.full((40, 400), 5.0), step, ALT, near, looks=400)[0]
    assert plain[:, 190:210].mean() == pytest.approx(1.0, abs=0.05) and plain[:, :20].mean() > plain[:, -20:].mean()     # 1 at mid swath, brighter near
