import numpy as np
import pytest

from ew_toolbox.deinterleave import Emitter
from ew_toolbox.esm import (
    ChainScene,
    ClockCalibration,
    calibration_scene,
    demo_scene,
    ellipse_vs_dwell,
    report_lines,
    run_chain,
    tdoa_covariance,
)
from ew_toolbox.esm.chain import TDOACandidate

BEACON = 4          # index of the calibration beacon in calibration_scene()


@pytest.fixture(scope="module")
def runs():
    sc = calibration_scene()
    streams = sc.generate()
    return sc, run_chain(sc, streams=streams), run_chain(sc, streams=streams, calibrate=True)


def test_prior_reproduces_the_uncalibrated_clock_term():
    s, sc = 30e-9, 10e-9
    cands = [TDOACandidate(0.0, 100, 0.0, np.arange(100))] * 3
    prior = ClockCalibration.prior(4, sc)
    assert np.allclose(prior.tdoa_cov([0, 1, 2, 3]), sc ** 2 * (np.eye(3) + 1))
    assert np.allclose(prior.tdoa_cov([1, 2, 3]), sc ** 2 * (np.eye(2) + 1))          # receiver 0 not involved
    assert np.allclose(tdoa_covariance(cands, s, 0.0) + prior.tdoa_cov([0, 1, 2, 3]), tdoa_covariance(cands, s, sc))
    assert np.all(prior.correction([0, 1, 2, 3]) == 0) and prior.sigma_s[0] == 0


def test_without_a_calibration_emitter_nothing_changes():
    sc = demo_scene()
    streams = sc.generate()
    plain, cal = run_chain(sc, streams=streams), run_chain(sc, streams=streams, calibrate=True)
    assert cal.calibration.sources == [] and not any(f.is_calibration for f in cal.fixes)
    # The same numbers by two sums (the clock term in the TDOA covariance, or added back as a prior), so they agree
    # to rounding, which the fit magnifies: a few parts in a billion, varying from run to run with the BLAS's
    # threading. A real change would be far larger.
    for a, b in zip(plain.fixes, cal.fixes):
        assert np.allclose(a.fix.ecef, b.fix.ecef, atol=1e-4) and np.allclose(a.fix.cov_en, b.fix.cov_en, rtol=1e-6)


def test_adding_a_beacon_does_not_disturb_the_other_emitters_pulses():
    plain, with_beacon = demo_scene().generate(), calibration_scene().generate()
    for a, b in zip(plain, with_beacon):
        keep = b.label != BEACON
        assert keep.sum() > 1000 and (~keep).sum() > 300
        # same emitters and clocks, so every pulse the two captures share has the same true arrival time
        assert set(np.unique(a.label)) == set(np.unique(b.label[keep]))


def test_clock_offsets_are_measured(runs):
    sc, _, after = runs
    cal = after.calibration
    assert cal.sources == ["calibration beacon"] and cal.n_pairs[0] > 300
    true = sc.clock_s - sc.clock_s[0]
    assert cal.offsets_s[0] == 0 and np.all(np.abs(cal.offsets_s - true)[1:] < 3 * cal.sigma_s[1:])
    expected = sc.receiver.toa_noise_s * np.sqrt(2 / cal.n_pairs[0])               # averaging the beacon's pulse pairs
    assert np.allclose(cal.sigma_s[1:], expected, rtol=0.1) and np.all(cal.sigma_s[1:] < 0.2 * np.sqrt(2) * sc.sigma_clock_s)


def test_every_target_ellipse_shrinks(runs):
    _, before, after = runs
    b = {f.truth: f for f in before.fixes}
    a = {f.truth: f for f in after.fixes}
    assert set(a) == set(range(5)) and a[BEACON].is_calibration and not any(a[i].is_calibration for i in range(4))
    for i in range(4):
        assert a[i].fix.summary()[0] < 0.4 * b[i].fix.summary()[0]
    assert a[0].fix.summary()[0] < 2.5 and a[2].fix.summary()[0] < 2.0             # metres, inside the array
    text = "\n".join(report_lines(after))
    assert "clock offsets against receiver 0, from calibration beacon" in text and " cal " in text


def test_calibrated_ellipses_are_still_honest():
    inside, chi2, z = [], [], []
    for seed in range(50):
        sc = calibration_scene(seed=1000 + seed)
        res = run_chain(sc, use_truth=True, calibrate=True)
        inside += [f.inside for f in res.fixes if not f.is_calibration]
        chi2 += [f.fix.chi2 for f in res.fixes if not f.is_calibration]
        z += list(((res.calibration.offsets_s - (sc.clock_s - sc.clock_s[0])) / np.maximum(res.calibration.sigma_s, 1e-30))[1:])
    assert len(inside) == 200 and np.mean(inside) > 0.90
    assert 0.6 < np.mean(chi2) < 1.5                                              # one degree of freedom
    assert abs(np.mean(z)) < 0.25 and 0.8 < np.std(z) < 1.2                       # the stated offset accuracy is right


def test_survey_error_must_be_in_the_covariance():
    modelled, ignored = [], []
    for seed in range(30):
        sc = calibration_scene(seed=3000 + seed, survey_sigma_m=2.0)
        streams = sc.generate()
        modelled += [f.inside for f in run_chain(sc, use_truth=True, streams=streams, calibrate=True).fixes
                     if not f.is_calibration]
        sc.survey_sigma_m = 0.0                                                   # the solver is told the survey is exact
        ignored += [f.inside for f in run_chain(sc, use_truth=True, streams=streams, calibrate=True).fixes
                    if not f.is_calibration]
    assert np.mean(modelled) > 0.85 and np.mean(ignored) < 0.45


def test_receiver_the_beacon_does_not_reach_stays_uncertain():
    sc = calibration_scene()
    streams = sc.generate()
    streams[3] = streams[3].subset(streams[3].label != BEACON)                    # receiver 3 never hears the beacon
    res = run_chain(sc, use_truth=True, streams=streams, calibrate=True)
    cal = res.calibration
    assert np.all(cal.sigma_s[1:3] < 3e-9)
    # Receiver 3's own clock is as unknown as before. Receiver 0's is now known a little better, because
    # receivers 1 and 2 were measured against it: sigma_c^2 (1 + 1/3) instead of 2 sigma_c^2.
    assert cal.sigma_s[3] == pytest.approx(sc.sigma_clock_s * np.sqrt(4 / 3), rel=0.03)
    assert cal.offsets_s[3] == pytest.approx((cal.offsets_s[1] + cal.offsets_s[2]) / 3, rel=0.08)
    assert all(f.inside for f in res.fixes if f.truth in (0, 1, 3))


def test_two_beacons_beat_one():
    one = calibration_scene()
    second = Emitter("second beacon", "constant", [250e-6], 3.30e9, 3.0e-6)
    two = ChainScene([*one.emitters, second], np.vstack([one.emitters_en_km, (10.0, 2.0)]), one.receivers_en_km,
                     one.receiver, one.sigma_clock_s, one.duration_s, one.seed, calibration=(BEACON, BEACON + 1))
    s1 = run_chain(one, use_truth=True, calibrate=True).calibration
    s2 = run_chain(two, use_truth=True, calibrate=True).calibration
    assert len(s2.sources) == 2
    assert np.allclose(s2.sigma_s[1:] / s1.sigma_s[1:], 1 / np.sqrt(2), rtol=0.08)


def test_dwell_curves():
    sc = calibration_scene()
    _, unc, cal, perfect = ellipse_vs_dwell(sc, 0, [1e-3, 0.1, 10.0])
    assert np.all(perfect < cal) and np.all(cal <= unc)
    assert unc[-1] / unc[-2] > 0.95                                               # uncalibrated: a floor
    assert cal[-1] / cal[-2] == pytest.approx(0.1, rel=0.02)                      # calibrated: still 1/sqrt(T)
    assert cal[-1] / perfect[-1] == pytest.approx(np.sqrt(1 + 250e-6 / 1e-3), rel=0.01)   # beacon pulses vs own pulses


def test_figure(runs):
    import matplotlib
    matplotlib.use("Agg")
    from ew_toolbox.esm.plots import plot_calibration

    _, before, after = runs
    fig = plot_calibration(before, after)
    assert len(fig.axes) == 4
    matplotlib.pyplot.close(fig)
