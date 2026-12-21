"""Phased arrays against the textbook rules: tapers, grating lobes, squint, errors, bits, adaptive nulling."""

import numpy as np
import pytest

from ew_toolbox import array as A


def test_tapers_meet_their_design():
    pos = A.positions_linear(32)
    assert A.peak_sidelobe_db(np.ones(32), pos) == pytest.approx(-13.26, abs=0.1)
    assert A.beamwidth_deg(np.ones(32), pos) == pytest.approx(np.degrees(0.886 / 16), rel=0.01)
    for n in (16, 31, 32):
        p = A.positions_linear(n)
        for sll in (25.0, 30.0, 40.0):
            assert A.peak_sidelobe_db(A.chebyshev(n, sll), p) == pytest.approx(-sll, abs=0.1)
    assert A.peak_sidelobe_db(A.taylor(32, 30, 5), pos) == pytest.approx(-30.0, abs=0.5)
    assert A.peak_sidelobe_db(A.taylor(32, 40, 6), pos) == pytest.approx(-40.0, abs=0.5)
    assert A.taper_efficiency(np.ones(8)) == pytest.approx(1.0)
    assert 0.7 < A.taper_efficiency(A.taylor(32, 40, 6)) < 0.85


def test_grating_lobes_and_squint():
    assert A.grating_lobe_free_spacing(np.radians(30)) == pytest.approx(2 / 3)
    assert A.grating_lobes_deg(0.5, np.radians(40)) == []
    gl = A.grating_lobes_deg(0.8, np.radians(40))
    assert len(gl) == 1 and np.sin(np.radians(gl[0])) == pytest.approx(np.sin(np.radians(40)) - 1 / 0.8)
    pos = A.positions_linear(64)
    th = np.radians(np.linspace(30, 60, 30001))
    for fr in (0.95, 1.05):
        peak = np.degrees(th[np.argmax(np.abs(A.pattern(A.weights(pos, np.radians(45)), pos, th, fr)))])
        assert peak == pytest.approx(A.squint_deg(np.radians(45), fr), abs=0.02)
        ttd = np.degrees(th[np.argmax(np.abs(A.pattern(A.weights(pos, np.radians(45), delay=True, freq_ratio=fr), pos, th, fr)))])
        assert ttd == pytest.approx(45.0, abs=0.02)


def test_random_errors_raise_the_predicted_floor():
    n = 64
    pos = A.positions_linear(n)
    tap = A.taylor(n, 40, 6)
    th = np.radians(np.linspace(-90, 90, 2001))
    far = np.abs(np.degrees(th)) > 20
    ideal = np.abs(A.pattern(tap, pos, th[far])) ** 2
    peak = np.abs(A.pattern(tap, pos, np.array([0.0]))[0]) ** 2
    for amp, ph in ((1.0, 6.0), (2.0, 11.5)):
        acc = [np.mean(np.abs(A.pattern(A.with_errors(tap, amp, ph, seed=s), pos, th[far])) ** 2 - ideal) for s in range(150)]
        assert 10 * np.log10(np.mean(acc) / peak) == pytest.approx(A.error_floor_db(n, tap, amp, ph), abs=0.7)
    dead = A.with_errors(np.ones(10), fail_frac=0.5, seed=1)
    assert 0 < np.sum(dead == 0) < 10


def test_phase_shifter_bits():
    n = 64
    pos = A.positions_linear(n)
    w0 = A.weights(pos, np.radians(10.3), A.taylor(n, 40, 6))
    for bits in (3, 4, 5):
        q = A.quantise_phase(w0, bits)
        steps = np.angle(q) / (2 * np.pi / 2 ** bits)
        assert np.allclose(steps, np.round(steps), atol=1e-9)
        plain = A.peak_sidelobe_db(q, pos)
        assert plain == pytest.approx(-6.02 * bits, abs=4.0)
        assert A.peak_sidelobe_db(A.quantise_phase(w0, bits, True, 1), pos) < plain - 3.0       # dithering lowers them


def test_adaptive_nulls_and_convergence():
    n = 16
    pos = A.positions_linear(n)
    v = A.steering(pos, 0.0)
    jams = [(np.radians(-33.0), 40.0), (np.radians(21.0), 35.0)]
    R = A.covariance(pos, jams)
    w = A.mvdr(R, v)
    assert np.abs(w.conj() @ v) == pytest.approx(1.0)                                  # distortionless
    assert 10 * np.log10(A.sinr(w, v, R)) == pytest.approx(10 * np.log10(n), abs=0.1)   # all the gain back
    assert 10 * np.log10(A.sinr(v / n, v, R)) < -10
    for t, _ in jams:
        assert A.db(A.pattern(w.conj() * n, pos, np.array([t])), ref=1.0)[0] < -80
    for k in (2 * n, 4 * n):
        vals = []
        for s in range(150):
            x = A.snapshots(pos, jams, k, seed=s)
            vals.append(A.sinr(A.mvdr(x @ x.conj().T / k, v), v, R) / A.sinr(w, v, R))
        assert np.mean(vals) == pytest.approx(A.rmb_loss(n, k), abs=0.03)
    assert A.rmb_loss(n, 2 * n - 3) == pytest.approx(0.5)                              # K = 2N - 3: exactly 3 dB


def test_sidelobe_canceller_needs_an_auxiliary_per_jammer():
    n = 16
    pos = A.positions_linear(n)
    jams = [(np.radians(-33.0), 40.0), (np.radians(21.0), 35.0)]
    x = A.snapshots(pos, jams, 6000, seed=3)
    main = (np.ones(n) / n) @ x
    one, _ = A.sidelobe_canceller(main, x[[0], :])
    two, _ = A.sidelobe_canceller(main, x[[0, n - 1], :])
    floor = 10 * np.log10(1 / n)
    assert 10 * np.log10(np.mean(np.abs(one) ** 2)) > floor + 20
    assert 10 * np.log10(np.mean(np.abs(two) ** 2)) == pytest.approx(floor, abs=0.5)


def test_monopulse_ratio_is_odd_and_steep():
    pos = A.positions_linear(32)
    s, d = A.monopulse(pos)
    th = np.radians(np.linspace(-1.5, 1.5, 31))
    r = A.monopulse_ratio(s, d, pos, th)
    assert np.allclose(r, -r[::-1], atol=1e-9) and r[0] * r[-1] < 0
    slope = np.polyfit(th[10:21], r[10:21], 1)[0]
    assert abs(slope) > 10
