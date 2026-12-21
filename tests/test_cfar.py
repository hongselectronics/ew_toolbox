import math

import numpy as np
import pytest

from ew_toolbox import cfar as F


def test_ca_alpha_gives_the_design_rate_in_noise():
    rng = np.random.default_rng(0)
    x = rng.exponential(1.0, 400_000)
    det, _ = F.ca_cfar(x, 2, 16, 1e-3)
    assert det.mean() == pytest.approx(1e-3, rel=0.15)
    det, _ = F.os_cfar(x, 2, 16, 1e-3)
    assert det.mean() == pytest.approx(1e-3, rel=0.15)


def test_k_threshold_and_closed_form_tail():
    rng = np.random.default_rng(1)
    for nu in (0.7, 3.0):
        x = F.k_clutter(nu, 1_000_000, rng=rng)
        t = F.k_threshold(1e-3, nu)
        assert F.k_pfa(t, nu) == pytest.approx(1e-3, rel=1e-6)
        assert np.mean(x > t) == pytest.approx(1e-3, rel=0.12)
    assert F.k_threshold(1e-3, np.inf) == pytest.approx(-np.log(1e-3))


def test_uncorrelated_spikes_defeat_cell_averaging():
    rng = np.random.default_rng(2)
    spiky = F.k_clutter(0.5, 300_000, rng=rng)
    smooth = F.k_clutter(0.5, 300_000, texture_cells=1000, rng=rng)
    assert F.ca_cfar(spiky, 2, 16, 1e-4)[0].mean() > 30e-4
    assert F.ca_cfar(smooth, 2, 16, 1e-4)[0].mean() < 3e-4


@pytest.mark.parametrize("g", [F.GGD(2.0, 1.0, 1.0), F.GGD(1.2, 0.7, 2.0), F.GGD(-1.5, 2.0, 1.0)])
def test_log_cumulant_fit_recovers_the_parameters(g):
    fit = F.ggd_fit(g.sample(300_000, np.random.default_rng(3)))
    assert fit.nu == pytest.approx(g.nu, rel=0.05)
    assert fit.kappa == pytest.approx(g.kappa, rel=0.08)
    assert fit.sigma == pytest.approx(g.sigma, rel=0.03)


def test_ggd_threshold_is_its_tail():
    g = F.GGD(1.3, 0.8, 1.5)
    for p in (1e-2, 1e-5):
        assert g.sf(g.threshold(p)) == pytest.approx(p, rel=1e-6)


def test_double_threshold_holds_its_false_alarm_rate():
    rng = np.random.default_rng(4)
    g = F.GGD(1.0, 0.6, 1.0)
    d = F.EDT.design(g, 32, pfa=1e-3, pfa1=5e-3)
    fa = np.mean([d.detect(g.sample((32, 40_000), rng)).mean() for _ in range(5)])
    assert fa == pytest.approx(1e-3, rel=0.15)
    assert np.all(np.diff(d.t2[:10]) > 0)


def test_binary_integration():
    assert F.binary_pfa(0.1, 1, 1) == pytest.approx(0.1)
    assert F.binary_pfa(0.1, 3, 5) == pytest.approx(sum(math.comb(5, k) * 0.1 ** k * 0.9 ** (5 - k) for k in (3, 4, 5)))


def test_loose_first_threshold_and_short_traces():
    from ew_toolbox.cfar import demos

    _, _, d = demos.run_edt(L=32, pfa=1e-4, trials=600, fractions=(1.0, 1 / 8), snrs_db=[3.0, 9.0], plots=False)
    full, short = d["curves"][32], d["curves"][4]
    assert full["sum"][0] > full["edt_loose"][0] > full["edt_tight"][0]
    assert short["edt_loose"][1] > short["sum"][1]


def test_special_functions_match_scipy():
    sp = pytest.importorskip("scipy.special")
    from ew_toolbox.cfar import _special as S

    for a, x in ((0.6, 4.2), (5.0, 2.0), (64.0, 80.0)):
        assert S.gammaincc(a, x) == pytest.approx(sp.gammaincc(a, x), rel=1e-10)
        assert S.gammainc(a, x) == pytest.approx(sp.gammainc(a, x), rel=1e-10)
    assert S.gammainccinv(64.0, 1e-6) == pytest.approx(sp.gammainccinv(64.0, 1e-6), rel=1e-10)
    for k in (0.3, 3.0):
        for n in (0, 1, 2):
            assert S.polygamma(n, k) == pytest.approx(sp.polygamma(n, k), rel=1e-9)
    z = np.array([0.05, 1.0, 10.0])
    assert np.allclose(S.kv(0.7, z), sp.kv(0.7, z), rtol=1e-9)
