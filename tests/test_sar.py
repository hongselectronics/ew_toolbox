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


def test_shift_doppler_and_repeater_power_formulas():
    r, v, lam = 750e3, 7500.0, 0.0555
    assert sar.azimuth_shift_m(r, 4.64, v) == pytest.approx(-464.0)                     # opening at 4.64 m/s: drawn 464 m back along the track
    f = sar.doppler_for_shift_hz(300.0, r, v, lam)
    assert sar.azimuth_shift_m(r, -lam * f / 2.0, v) == pytest.approx(300.0)             # a Doppler shift is a range rate of -lambda f / 2
    assert sar.repeater_erp_w(5000.0, 745e3, 4000.0, 45.0) == pytest.approx(4000.0 * 10 ** 4.5 * 5000.0 / (4 * np.pi * 745e3 ** 2))
    assert sar.repeater_erp_w(5000.0, 745e3, 4000.0, 45.0) < 0.1                         # under a tenth of a watt passes for a large ship
    assert sar.height_of_ambiguity(lam, 800e3, np.radians(35.0), 20.0) == pytest.approx(lam * 800e3 * np.sin(np.radians(35.0)) / 40.0)
    assert sar.phase_noise_rad(0.85, 64) == pytest.approx(np.sqrt((1 - 0.85 ** 2) / (128 * 0.85 ** 2)))


def test_a_moving_point_is_drawn_where_the_formula_says():
    lam, alt, ground, v = 0.0555, 600e3, 450e3, 7500.0
    slant = float(np.hypot(ground, alt))
    along = np.linspace(-2000.0, 2000.0, 200)
    positions = np.c_[along, np.zeros(200), np.full(200, alt)]
    east = 6.0                                                                          # m/s away from the track
    hist = sar.echoes([[0.0, ground, 0.0]], 1.0, positions, lam, 50e6, margin_m=400.0, velocities=[[0.0, east, 0.0]], times=along / v)
    g = np.arange(-600.0, 600.0, 2.0)
    image = np.abs(sar.backproject(hist, g, ground + np.arange(-30.0, 30.0, 2.0)))
    drawn = g[np.unravel_index(image.argmax(), image.shape)[1]]
    assert drawn == pytest.approx(sar.azimuth_shift_m(slant, east * ground / slant, v), abs=4.0)
    assert drawn < -300.0


def test_heights_come_back_from_fringes_without_unwrapping():
    y, x = np.mgrid[0:160, 0:200]
    z = 3200.0 * np.exp(-((x - 100) ** 2 + (y - 80) ** 2) / 900.0) - 20.0                # one mountain in a shallow sea
    args = (z, 500.0, 600e3, 300e3, 0.0555)
    mid = float(np.hypot(350e3, 600e3))
    made = [sar.interferogram(*args, 0.0555 * mid * np.sin(np.arctan2(350e3, 600e3)) / (2 * amb), 64, 0.85, seed) for seed, amb in enumerate((5000.0, 1000.0))]
    valid = made[0][1]
    assert valid.sum() > 500 and not valid[z <= 0].any()                                 # the sea holds no phase
    assert made[1][0].min() >= 0.0 and made[1][0].max() < 2 * np.pi
    assert made[1][2][valid].mean() == pytest.approx(1000.0, rel=0.25)                   # the height of ambiguity varies across the swath
    got = sar.heights_from_phases([m[0] for m in made], [m[2] for m in made])
    err = (got - np.maximum(z, 0.0))[valid]
    expected = float(np.mean(made[1][2][valid]) * sar.phase_noise_rad(0.85, 64) / (2 * np.pi))
    assert np.sqrt(np.mean(err ** 2)) == pytest.approx(expected, rel=0.25) and np.abs(err).max() < 100.0
    rough = sar.heights_from_phases([made[0][0]], [made[0][2]])                          # the coarse pair alone is five times worse
    assert np.sqrt(np.mean((rough - np.maximum(z, 0.0))[valid] ** 2)) > 3 * expected


def test_ghosts_scenario_tells_the_copies_from_the_ship():
    from ew_toolbox.web import radar

    g = radar.ghosts(detail=0.5)                                                        # no sea: quick
    assert g["offset_km"] == pytest.approx(5.15, abs=0.05) and g["prf_hz"] == pytest.approx(1875.0)
    assert g["ghost_db"] == pytest.approx(g["aasr_db"], abs=2.0)                       # the copies sit where the antenna pattern puts them
    assert not g["tests"]["ship"]["ghost"] and g["tests"]["ghost+"]["ghost"] and g["tests"]["ghost-"]["ghost"]
    assert all(len(t["offsets_m"]) == g["looks"] for t in g["tests"].values())
    assert g["order"] == ["ghost-", "ship", "ghost+"]
    assert g["images"]["sar_ghosts.png"].shape == (g["size"], 3 * g["size"])


def test_the_four_extra_scenarios():
    from ew_toolbox.web import STRAIT, radar

    w = radar.wake(detail=0.5)
    assert w["shift_m"] == pytest.approx(-464.0, abs=2.0) and w["found_shift_m"] == pytest.approx(w["shift_m"], abs=12.0)
    assert w["found_speed_kn"] == pytest.approx(w["speed_kn"], abs=0.5)
    assert w["images"]["sar_wake.png"].shape == (w["size"], w["size"])

    f = radar.fakes(detail=0.4)
    real, copies = [b for b in f["blobs"] if b["real"]], [b for b in f["blobs"] if not b["real"]]
    assert len(real) == 2 and len(copies) == 5
    assert all(abs(b["phase_deg"]) < 5.0 and not b["flag"] for b in real)                # real ships arrive from where they are drawn
    assert all(b["flag"] for b in copies)
    for b in copies:                                                                    # each copy arrives from the repeater's range, not its own
        assert b["short_km"] == pytest.approx(b["e"] - f["jammer"]["e"], abs=0.4)
    assert f["repeater_w"] < 1.0 < f["noise_w"] and f["delay_us"][0] > 0
    assert f["images"]["sar_fakes.png"].shape == (f["size"], 3 * f["size"])

    s = radar.spot(detail=0.5)
    assert [fr["detail_m"] for fr in s["frames"]] == [5.0, 2.5, 1.4] and s["frames"][0]["range_m"] > 2.5 * s["frames"][-1]["range_m"]
    assert s["measured"]["along_m"] == pytest.approx(s["theory"]["along_m"], rel=0.1)
    assert s["measured"]["range_m"] == pytest.approx(s["theory"]["range_m"], rel=0.1)
    assert s["dwell_s"] > 3 * s["strip_dwell_s"]

    cols, rows = STRAIT.size
    z = np.full((rows, cols), -50.0)
    z[:, 300:420] = np.linspace(10.0, 2400.0, 120)[None, :]                             # a ramp of land inside the swath
    h = radar.height(STRAIT, z)
    picture = h["images"]["sar_fringes.png"]
    assert picture.shape == (rows, cols) and not picture[:, :300].any() and picture[:, 300:419].all()
    assert h["rms_m"] == pytest.approx(h["height_noise_m"], rel=0.3) and h["slips_pct"] < 0.5 and h["fringes"] == 2
    assert radar.height(STRAIT)["profile"] is None                                      # open sea: nothing to measure
