"""Interference stripes in radar satellite images, and locating the emitter from passes both ways."""

import numpy as np
import pytest

from ew_toolbox.sar import rfi as R


@pytest.fixture(scope="module")
def sat():
    return R.Satellite()


def test_budget(sat):
    erp = R.blanking_erp_w(sat)
    assert sat.js_db(erp) == pytest.approx(0.0, abs=1e-9)
    assert 20.0 < erp < 300.0                                          # tens of watts in the main beam
    assert R.blanking_erp_w(sat, offset_m=2.5 * sat.footprint_m) > 30 * erp
    assert sat.js_db(2 * erp) == pytest.approx(10 * np.log10(2), abs=1e-9)
    assert sat.js_db(erp, bandwidth_hz=2 * sat.bandwidth_hz) == pytest.approx(-10 * np.log10(2), abs=1e-9)


def test_patterns(sat):
    assert sat.pattern_az(0.0) == pytest.approx(1.0)
    assert sat.pattern_az(sat.footprint_m) < 1e-20                     # first null one aperture off
    assert sat.pattern_el(sat.altitude_m * np.tan(sat.incidence_rad)) == pytest.approx(1.0)


def test_noise_jammer_stripe_and_centre(sat):
    img = R.image(sat, R.Emitter(erp_w=1e4), 70e3, 30e3, seed=4)
    prof = R.stripe_profile(img)
    at = np.argmin(np.abs(img.a_m - 70e3))
    assert prof[at] > 20 * np.median(prof + 1e-9)
    assert np.mean(img.js_db > 0) > 0.03 and np.mean(img.js_db[np.abs(img.a_m - 70e3) > 40e3] > 0) == 0.0
    assert abs(R.stripe_centre(img, sat) - 70e3) < 4 * R.centre_sigma_m(sat, R.Emitter(erp_w=1e4)) + 50.0


def test_centre_error_matches_sigma(sat):
    for em in (R.Emitter(erp_w=1e3), R.Emitter(**R.RADAR)):
        errs = []
        for seed in range(10):
            rng = np.random.default_rng(seed)
            ea, er = rng.uniform(40e3, 120e3), rng.uniform(10e3, 70e3)
            errs.append(R.stripe_centre(R.image(sat, em, ea, er, seed=seed), sat) - ea)
        rms = np.sqrt(np.mean(np.square(errs)))
        assert rms == pytest.approx(R.centre_sigma_m(sat, em), rel=0.6)


def test_radar_bursts_once_a_turn(sat):
    em = R.Emitter(kind="radar", erp_w=1e9, sidelobe_db=-60.0)       # bursts only
    img = R.image(sat, em, 80e3, 40e3, seed=1, phase_s=0.3)
    prof = R.stripe_profile(img)
    lit = img.a_m[prof > 1.0]
    gaps = np.diff(lit)
    jumps = gaps[gaps > 2 * sat.footprint_m]
    assert jumps.size >= 1
    spacing = em.rotation_s * sat.ground_speed_ms
    assert np.all(np.abs(jumps + sat.footprint_m - spacing) < 0.25 * spacing)


def test_locate_exact_and_covariance():
    p1 = R.Pass(R.track_heading_deg(58.0, True), (-5e3, -60e3))
    p2 = R.Pass(R.track_heading_deg(58.0, False), (20e3, 70e3))
    truth = np.array([1200.0, -800.0])
    c = [p.to_image(truth)[0] for p in (p1, p2)]
    pos, cov = R.locate([p1, p2], c, 100.0)
    assert np.allclose(pos, truth, atol=1e-6)
    major = np.sqrt(np.linalg.eigvalsh(cov)[1])
    cross = np.radians(abs(p1.heading_deg - p2.heading_deg) - 180.0)
    assert major == pytest.approx(100.0 / np.sqrt(2) / np.sin(abs(cross) / 2), rel=1e-6)


def test_track_headings():
    up, down = R.track_heading_deg(58.0, True), R.track_heading_deg(58.0, False)
    assert up == pytest.approx(360.0 - (down - 180.0))
    assert abs(((up - down + 180) % 360) - 180) == pytest.approx(180 - 31.2, abs=0.3)


def test_run_and_repeat_passes():
    sc = R.run(seed=1)
    assert len(sc.passes) == 2 and np.hypot(*sc.estimate) < 3 * np.sqrt(np.linalg.eigvalsh(sc.cov)[1])
    radar = R.Emitter(**R.RADAR)
    one = np.median([np.hypot(*R.run(emitter=radar, seed=s).estimate) for s in range(4)])
    six = np.median([np.hypot(*R.run(emitter=radar, passes_each=4, seed=s).estimate) for s in range(4)])
    assert six < one


def test_cli(monkeypatch, tmp_path, capsys):
    import matplotlib
    matplotlib.use("Agg")
    from ew_toolbox import cli

    out = tmp_path / "r.png"
    monkeypatch.setattr("sys.argv", ["ew-toolbox", "sar-rfi", "--kind", "radar", "--out", str(out)])
    cli.main()
    text = capsys.readouterr().out
    assert out.exists() and "scanning radar" in text and "stripes cross at 31 deg" in text
