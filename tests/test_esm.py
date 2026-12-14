import numpy as np
import pytest

from ew_toolbox.esm import (
    ChainScene,
    demo_scene,
    ellipse_vs_pulses,
    report_lines,
    run_chain,
    tdoa_candidates,
    tdoa_covariance,
)
from ew_toolbox.esm.chain import TDOACandidate, toa_differences


def _trains(pri, delay, n=300, sigma=30e-9, miss=0.05, seed=0):
    rng = np.random.default_rng(seed)
    t = 1e-3 + np.arange(n) * pri
    a = (t + delay + sigma * rng.standard_normal(n))[rng.random(n) > miss]
    ref = (t + sigma * rng.standard_normal(n))[rng.random(n) > miss]
    return a, ref


def test_toa_differences_lists_every_pair_in_the_window():
    a, ref = np.array([1.0, 2.0, 3.0]), np.array([0.9, 1.05, 2.5, 3.0])
    d, ia, ir = toa_differences(a, ref, 0.2)
    assert sorted(zip(ia.tolist(), ir.tolist())) == [(0, 0), (0, 1), (2, 3)]
    assert np.allclose(d, a[ia] - ref[ir])


def test_unambiguous_tdoa_averages_down():
    a, ref = _trains(1e-3, 23.4e-6)
    c = tdoa_candidates(a, ref, 70e-6, 30e-9)
    assert len(c) == 1 and c[0].n > 250
    assert c[0].tdoa_s == pytest.approx(23.4e-6, abs=4 * 30e-9 * np.sqrt(2 / c[0].n))
    assert c[0].std_s == pytest.approx(np.sqrt(2) * 30e-9, rel=0.2)


def test_short_pri_gives_candidates_one_pri_apart():
    a, ref = _trains(90e-6, 30e-6, n=800)
    c = sorted(tdoa_candidates(a, ref, 70e-6, 30e-9), key=lambda x: x.tdoa_s)
    assert len(c) == 2
    assert c[1].tdoa_s - c[0].tdoa_s == pytest.approx(90e-6, abs=20e-9)
    assert c[1].tdoa_s == pytest.approx(30e-6, abs=20e-9)


def test_covariance_of_averaged_tdoas():
    shared = np.arange(100)
    c = [TDOACandidate(0.0, 100, 0.0, shared), TDOACandidate(0.0, 100, 0.0, shared)]
    s, sc = 30e-9, 10e-9
    assert np.allclose(tdoa_covariance(c, s, sc), (s ** 2 / 100 + sc ** 2) * (np.eye(2) + 1))
    c[1] = TDOACandidate(0.0, 50, 0.0, np.arange(200, 250))                 # no reference pulses in common
    cov = tdoa_covariance(c, s, 0.0)
    assert cov[0, 1] == 0.0 and cov[1, 1] == pytest.approx(2 * s ** 2 / 50)


@pytest.fixture(scope="module")
def result():
    return run_chain(demo_scene())


def test_every_emitter_is_deinterleaved_associated_and_located(result):
    sc = result.scene
    assert [len(t) for t in result.trains] == [4, 4, 4, 4]
    assert sorted(f.truth for f in result.fixes) == [0, 1, 2, 3] and not result.skipped
    by = {f.truth: f for f in result.fixes}
    for f in result.fixes:
        assert len(f.receivers) == 4 and f.resolved
        assert {t.truth for t in f.trains.values()} == {f.truth}            # no cross-emitter association
        assert min(t.purity for t in f.trains.values()) > 0.97
    assert by[0].error_m < 15 and by[2].error_m < 15                        # inside the array: metres
    assert by[1].error_m < 600 and by[3].error_m < 600                      # outside: long, thin ellipses
    assert by[1].fix.summary()[0] > 10 * by[0].fix.summary()[0]
    assert by[2].n_ambiguities == 2 and by[2].chi2_runner_up > 1e3 * max(by[2].fix.chi2, 1.0)
    assert by[0].n_ambiguities == 1 and by[1].pri_s == pytest.approx(2470e-6, rel=1e-3)
    assert len(report_lines(result)) == 3 + 4
    assert np.linalg.norm(sc.clock_s) > 0


def test_ellipses_are_honest_over_many_scenes():
    inside, chi2 = [], []
    for seed in range(40):
        r = run_chain(demo_scene(seed=100 + seed), use_truth=True)
        assert len(r.fixes) == 4
        inside += [f.inside for f in r.fixes]
        chi2 += [f.fix.chi2 for f in r.fixes]
    assert 0.89 <= np.mean(inside) <= 1.0
    assert 0.6 < np.mean(chi2) < 1.6                                        # one degree of freedom


def test_ignoring_the_clock_floor_makes_the_ellipse_overconfident():
    inside = []
    for seed in range(40):
        sc = demo_scene(seed=200 + seed)
        streams = sc.generate()
        sc.sigma_clock_s = 0.0                                              # solver told the clocks are perfect
        inside += [f.inside for f in run_chain(sc, use_truth=True, streams=streams).fixes]
    assert np.mean(inside) < 0.4


def test_three_receivers_cannot_resolve_a_pri_ambiguity():
    full = demo_scene()
    sc = ChainScene(full.emitters, full.emitters_en_km, full.receivers_en_km[:3], full.receiver, full.sigma_clock_s,
                    full.duration_s, full.seed)
    by = {f.truth: f for f in run_chain(sc, use_truth=True).fixes}
    assert by[0].resolved and by[0].fix.dof == 0 and by[0].error_m < 30
    assert by[2].n_ambiguities >= 2 and not by[2].resolved


def test_ellipse_against_pulses_has_a_clock_floor():
    sc = demo_scene()
    n, with_clock, noise_only = ellipse_vs_pulses(sc, 0)
    assert np.allclose(noise_only * np.sqrt(n), noise_only[0])              # 1 / sqrt(N)
    assert np.all(np.diff(with_clock) < 0)
    floor = with_clock[-1]
    assert with_clock[0] / floor == pytest.approx(np.sqrt(30 ** 2 + 10 ** 2) / 10, rel=0.02)
