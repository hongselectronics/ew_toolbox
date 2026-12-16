import numpy as np
import pytest

from ew_toolbox.deinterleave import Emitter, Receiver, Scenario
from ew_toolbox.deinterleave.antenna import pattern_db
from ew_toolbox.esm.scanloc import (
    ScanScene,
    beam_passages,
    demo_scene,
    fit_rotation,
    passage_sigma_s,
    report_lines,
    ripple_cov,
    run_scanloc,
)
from ew_toolbox.geoloc import TDOA, LocalFrame, ScanAngle, Stacked, azimuth, locate
from ew_toolbox.geoloc.geodesy import C


@pytest.fixture(scope="module")
def two():
    sc = demo_scene()
    streams = sc.generate()
    return sc, streams, run_scanloc(sc, streams)


@pytest.fixture(scope="module")
def three():
    sc = demo_scene(n_receivers=3, sigma_clock_ns=10_000.0)
    streams = sc.generate()
    return sc, streams, run_scanloc(sc, streams, use_tdoa=False)


# --- simulator -------------------------------------------------------------------------------------------

def test_patterns_are_3_db_down_at_half_the_beamwidth_and_have_textbook_sidelobes():
    for kind in ("gaussian", "sinc", "cosine"):
        assert pattern_db(0.9, 1.8, kind, -90.0) == pytest.approx(-3.0, abs=0.02)
    a = np.linspace(0.0, 20.0, 200_001)
    for kind, level in (("sinc", -13.26), ("cosine", -23.0)):
        g = pattern_db(a, 1.8, kind, -90.0)
        null = int(np.argmax(np.diff(g) > 0))                    # first minimum
        assert g[null:].max() == pytest.approx(level, abs=0.05)
        assert pattern_db(a[null], 1.8, kind, -30.0) == pytest.approx(-30.0, abs=0.5)   # the floor fills the null
        assert pattern_db(135.0, 1.8, kind, -30.0) == pytest.approx(-30.0)              # and sets the back lobe
    with pytest.raises(ValueError):
        Emitter("x", "constant", [1e-3], 1e9, 1e-6, pattern="pencil")


def test_default_emitter_scan_is_the_original_gaussian_beam():
    em = Emitter("x", "jitter", [1e-3], 3e9, 1e-6, jitter_frac=0.05, scan_period_s=0.2, beamwidth_deg=4.0)
    toa, _, _, amp = em.generate(1.0, np.random.default_rng(5))
    rng = np.random.default_rng(5)
    t2, _, _, _ = em.emit(1.0, rng)
    theta = (360.0 * t2 / 0.2 + rng.uniform(0, 360)) % 360.0
    theta = np.minimum(theta, 360.0 - theta)
    assert np.array_equal(toa, t2)
    assert np.array_equal(amp, np.maximum(-12.0 * (theta / 4.0) ** 2, -25.0))


def test_soft_detection_saturation_and_weak_pulse_timing():
    rx = Receiver(sensitivity_db=-60.0, detect_width_db=1.0, saturation_db=-10.0, toa_knee_db=30.0, toa_noise_s=30e-9)
    u = np.random.default_rng(0).random(20_000)
    for amp, want in ((-60.0, 0.5), (-57.0, 0.953), (-63.0, 0.047)):
        assert rx.detected(np.full(u.size, amp), None, u).mean() == pytest.approx(want, abs=0.012)
    assert np.array_equal(rx.clip(np.array([-30.0, -5.0])), [-30.0, -10.0])
    assert np.allclose(rx.toa_factor(np.array([-20.0, -30.0, -50.0])), [1.0, 1.0, 10.0])
    # the defaults keep the original hard rule
    hard = Receiver(sensitivity_db=-60.0, miss_prob=0.25)
    assert np.array_equal(hard.detected(None, np.array([-61.0, -59.0, -59.0]), np.array([0.9, 0.9, 0.1])), [False, True, False])
    assert hard.toa_factor(-80.0) == 1.0 and hard.clip(5.0) == 5.0
    em = Emitter("x", "constant", [1e-3], 3e9, 1e-6, amp_db=-58.0)
    n_hard = len(Scenario([em], Receiver(amp_noise_db=0.0), 2.0, 1).generate())
    n_soft = len(Scenario([em], Receiver(amp_noise_db=0.0, detect_width_db=1.0), 2.0, 1).generate())
    assert n_hard == 2000 and 0.80 * n_hard < n_soft < 0.95 * n_hard       # 88 % two widths above sensitivity


def test_each_receiver_sees_the_beam_when_it_points_at_that_receiver():
    em = Emitter("x", "constant", [1e-3], 9.4e9, 1e-6, scan_period_s=2.0, beamwidth_deg=2.0, pattern="cosine", sidelobe_db=-40.0)
    sc = ScanScene([em], [(0.0, 20.0)], [(-10.0, 0.0), (10.0, 0.0)], Receiver(amp_noise_db=0.5), duration_s=4.0, seed=2)
    streams = sc.generate()
    x = sc.emitter_ecef(0)
    for k, s in enumerate(streams):
        real = s.label == 0
        t_peak = s.toa[real][np.argmax(np.convolve(10 ** (s.amp[real] / 10), np.ones(9), "same"))]
        look = np.degrees(azimuth(x, sc.receiver_ecef(k)))
        off = (em.boresight_deg(t_peak, sc.phase_deg[0]) - look + 180.0) % 360.0 - 180.0
        assert abs(off) < 0.5
        # range loss: 22.4 km against the 10 km reference is 7 dB
        assert np.percentile(s.amp[real], 99.9) == pytest.approx(-20 * np.log10(np.hypot(10, 20) / 10), abs=1.5)


# --- measurement model -----------------------------------------------------------------------------------

def test_scan_angle_is_constant_on_a_circle_through_both_receivers():
    fr = LocalFrame(35.0, -106.5, 1600.0)
    S = fr.ground(np.array([-5.0, 5.0]), np.array([0.0, 0.0]), fr.h)
    scan = ScanAngle(S, 1e9)                                     # a huge period removes the travel-time term
    c, r = 12.0, np.hypot(5.0, 12.0)                             # circle through (+-5, 0), centre (0, 12)
    ang = np.radians(np.linspace(-20, 200, 12))
    arc = scan.model(fr.ground(r * np.cos(ang), c + r * np.sin(ang)))[:, 0] % (2 * np.pi)
    expect = 2 * np.pi - np.arctan2(5.0, 12.0)                   # inscribed angle = half the central angle, clockwise
    assert np.allclose(arc, expect, atol=np.radians(0.01))
    below = scan.model(fr.ground(0.0, -15.0))[0] % (2 * np.pi)   # the other side of the baseline: the sense flips
    assert below < np.pi < arc[0]
    assert np.allclose(ScanAngle(S, 1e9, clockwise=False).model(fr.ground(3.0, 20.0)), -scan.model(fr.ground(3.0, 20.0)))


def test_travel_time_term_and_noise_free_fixes():
    fr = LocalFrame(35.0, -106.5, 1600.0)
    x = fr.ground(8.0, 25.0)
    S2 = fr.ground(np.array([-5.0, 5.0]), np.array([0.0, 0.0]), fr.h + 10)
    R = np.linalg.norm(S2 - x, axis=1)
    slow, fast = ScanAngle(S2, 1e9).model(x)[0], ScanAngle(S2, 2.5).model(x)[0]
    assert fast - slow == pytest.approx(2 * np.pi / 2.5 * (R[1] - R[0]) / C, rel=1e-6)
    prob = Stacked([TDOA(S2, 0.0, cov=[[2e-16]]), ScanAngle(S2, 2.5, np.radians(0.02))])
    assert prob.model(x).shape == (2,) and list(prob.angular) == [False, True]
    fix = locate(prob, prob.model(x), fr)
    assert np.hypot(*fix.offset_en(x)) < 0.5 and fix.dof == 0
    S3 = fr.ground(np.array([-6.0, 6.0, 0.0]), np.array([0.0, 0.0, 10.0]), fr.h + 10)
    scan3 = ScanAngle(S3, 2.5, np.radians(0.02))
    assert np.hypot(*locate(scan3, scan3.model(x), fr).offset_en(x)) < 0.5      # resection: three receivers, no TDOA
    assert prob.measure(x, np.random.default_rng(0)).shape == (2,)


def test_ripple_covariance():
    th = np.radians([20.0, 150.0])
    cov = ripple_cov(th, 0.003)
    assert np.allclose(np.diag(cov), 2 * 0.003 ** 2 * np.sin(th / 2) ** 2)
    psi = np.random.default_rng(0).uniform(0, 2 * np.pi, 200_000)          # unknown phase of the ripple
    err = 0.003 * (np.sin(th[:, None] - psi) - np.sin(-psi))
    assert np.allclose(np.cov(err), cov, rtol=0.03, atol=1e-8)


# --- beam passages ---------------------------------------------------------------------------------------

def _one_radar(pattern, saturation_db, seed=1, duration_s=150.0):
    em = Emitter("x", "jitter", [1e-3], 9.4e9, 1e-6, jitter_frac=0.02, scan_period_s=2.5, beamwidth_deg=1.8,
                 sidelobe_db=-38.0, pattern=pattern)
    rx = Receiver(toa_noise_s=30e-9, amp_noise_db=1.0, detect_width_db=1.0, saturation_db=saturation_db, toa_knee_db=30.0)
    sc = ScanScene([em], [(0.0, 10.0)], [(0.0, 0.0), (1.0, 0.0)], rx, duration_s=duration_s, seed=seed)
    s = sc.generate()[0]
    p = beam_passages(s.toa[s.label == 0], s.amp[s.label == 0], saturation_db)
    x, r = sc.emitter_ecef(0), sc.receiver_ecef(0)
    t_true = ((np.degrees(azimuth(x, r)) - sc.phase_deg[0]) % 360) / 360 * 2.5 + np.linalg.norm(x - r) / C + sc.clock_s[0]
    return p, (p.t - t_true + 1.25) % 2.5 - 1.25


@pytest.mark.parametrize("pattern", ["gaussian", "cosine", "sinc"])
def test_beam_passage_timing_matches_its_error_bar_and_the_formula(pattern):
    p, err = _one_radar(pattern, None)
    assert len(p) == 60
    assert abs(err.mean()) < 0.06e-3 and 0.75 < (err / p.sigma_s).std() < 1.3
    predicted = passage_sigma_s(1.8, 2.5, 1e-3, 1.0)
    assert predicted == pytest.approx(0.224e-3, rel=0.01)
    assert err.std() == pytest.approx(predicted, rel=0.3)
    assert p.noise_db == pytest.approx(1.0, abs=0.12) and np.median(p.width_s) == pytest.approx(1.8 / 360 * 2.5, rel=0.12)


@pytest.mark.parametrize("pattern", ["gaussian", "cosine", "sinc"])
def test_a_clipped_beam_is_timed_from_its_skirts(pattern):
    p, err = _one_radar(pattern, -6.0)                        # the top 6 dB of every passage is clipped
    assert len(p) >= 36                                        # most passages still timed (60 turns)
    assert abs(err.mean()) < 0.08e-3 and err.std() < 0.35e-3 and 0.6 < (err / p.sigma_s).std() < 1.4


def test_very_deep_clipping_drops_passages_instead_of_mistiming_them():
    p, err = _one_radar("sinc", -14.0)
    assert len(p) < 12 and (len(p) == 0 or np.abs(err).max() < 1.5e-3)


def test_rotation_fit(two):
    sc, streams, _ = two
    idx = [np.nonzero(s.label == 0)[0] for s in streams]
    rot = fit_rotation({k: beam_passages(s.toa[i], s.amp[i], sc.receiver.saturation_db) for k, (s, i) in enumerate(zip(streams, idx))})
    assert abs(rot.period_s - 2.5) < 5 * rot.sigma_period_s < 1e-3
    truth = ScanAngle(sc.receivers_ecef, rot.period_s).model(sc.emitter_ecef(0))[0] % (2 * np.pi)
    assert abs(rot.angles_rad[0] - truth) < 4 * np.sqrt(rot.cov[0, 0]) < np.radians(0.2)
    assert rot.n_passages == [8, 8] and rot.rms_s < 1e-3
    assert fit_rotation({0: beam_passages(streams[0].toa[idx[0]], streams[0].amp[idx[0]])}) is None   # one receiver


# --- the chain -------------------------------------------------------------------------------------------

def test_two_receivers_locate_every_radar(two):
    sc, _, res = two
    assert sorted(f.truth for f in res.fixes) == [0, 1, 2] and not res.skipped
    for f in res.fixes:
        maj = f.fix.summary()[0]
        assert f.method == "scan + TDOA(1)" and f.fix.dof == 0 and f.sense_resolved
        assert f.error_m < 2.5 * maj and maj < 400.0
        assert f.tdoa[0].n > 5000 and 0.7 < f.tdoa[0].chi2_per_dof < 1.4
        assert abs(f.rotation.period_s - sc.emitters[f.truth].scan_period_s) < 1e-3
    lines = report_lines(res)
    assert len(lines) == 6 and "scan + TDOA" in lines[3]


def test_three_receivers_need_no_tdoa_and_only_loose_clocks(three):
    sc, _, res = three
    assert sc.sigma_clock_s == pytest.approx(10e-6)
    assert sorted(f.truth for f in res.fixes) == [0, 1, 2]
    for f in res.fixes:
        assert f.method == "scan only" and not f.tdoa and len(f.rotation.angles_rad) == 2
        assert f.error_m < 2.5 * f.fix.summary()[0] < 1000.0


def test_two_receivers_with_loose_clocks_get_no_useful_fix():
    sc = demo_scene(sigma_clock_ns=10_000.0)
    res = run_scanloc(sc)
    assert min(f.fix.summary()[0] for f in res.fixes) > 5000.0           # the ellipse says so


def test_sense_of_rotation(two):
    sc, streams, res = two
    wrong = run_scanloc(sc, streams, clockwise=False)
    for f in wrong.fixes:                                       # the mirror image, on the other side of the baseline
        good = next(g for g in res.fixes if g.truth == f.truth)
        e, n = sc.frame.en_km(f.fix.ecef)
        ge, gn = sc.frame.en_km(good.fix.ecef)
        assert n < 0 < gn and abs(e - ge) < 0.5 and abs(n + gn) < 0.5 and f.error_m > 20e3
    both = run_scanloc(sc, streams, clockwise=None)
    assert all(not f.sense_resolved and f.other is not None for f in both.fixes)     # nothing decides
    sc3 = demo_scene(n_receivers=3)
    res3 = run_scanloc(sc3, clockwise=None)                    # two TDOAs and two angles: the wrong sense does not fit
    assert len(res3.fixes) == 3 and all(f.sense_resolved and f.clockwise and f.fix.dof == 2 for f in res3.fixes)
    assert all(f.error_m < 2.5 * f.fix.summary()[0] for f in res3.fixes)


def test_weak_emitters_lose_the_tdoa_but_keep_the_scan_angles():
    two_rx = run_scanloc(demo_scene(level_db=-30.0))
    assert not two_rx.fixes and len(two_rx.skipped) == 3 and all("no pulses seen by both" in m for m in two_rx.skipped)
    three_rx = run_scanloc(demo_scene(n_receivers=3, level_db=-30.0), use_tdoa=False)
    assert len(three_rx.fixes) >= 2 and all(f.error_m < 2.5 * f.fix.summary()[0] for f in three_rx.fixes)


def test_unsteady_rotation_biases_the_fix_unless_it_is_allowed_for():
    sc = demo_scene(ripple=0.01)
    streams = sc.generate()
    plain, allowed = run_scanloc(sc, streams), run_scanloc(sc, streams, assumed_ripple=0.01)
    steady = run_scanloc(demo_scene())
    assert np.mean([f.error_m for f in plain.fixes]) > 3 * np.mean([f.error_m for f in steady.fixes])
    assert sum(bool(f.inside) for f in plain.fixes) <= 1
    for a, b in zip(sorted(plain.fixes, key=lambda f: f.truth), sorted(allowed.fixes, key=lambda f: f.truth)):
        assert b.fix.summary()[0] > 3 * a.fix.summary()[0] and b.inside


def test_scan_locate_command(tmp_path, monkeypatch, capsys):
    from ew_toolbox import cli

    out = tmp_path / "scan.png"
    monkeypatch.setattr("sys.argv", ["ew-toolbox", "scan-locate", "--duration-s", "12", "--out", str(out)])
    cli.main()
    text = capsys.readouterr().out
    assert out.stat().st_size > 20_000 and "scan + TDOA(1)" in text and "Saved" in text
    monkeypatch.setattr("sys.argv", ["ew-toolbox", "scan-locate", "--no-tdoa"])
    with pytest.raises(SystemExit):
        cli.main()


def test_animation(two, tmp_path):
    from PIL import Image

    from ew_toolbox.esm.plots import animate_scanloc

    out = tmp_path / "scan.gif"
    n = animate_scanloc(two[2], out, dpi=50)
    assert n == 54 + 3 * 12 + 26                             # sweep, arc, hyperbola and fix fading in, hold
    with Image.open(out) as im:
        assert im.n_frames > 60 and im.size[0] > 250

