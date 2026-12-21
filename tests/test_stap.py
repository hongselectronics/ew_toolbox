from dataclasses import replace

import numpy as np
import pytest

from ew_toolbox import stap as S


@pytest.mark.parametrize("prf", [300.0, 150.0, 100.0])
def test_clutter_rank_follows_brennans_rule_for_whole_beta(prf):
    r = S.Radar(prf_hz=prf)
    assert S.clutter_rank(r, 0.0) == pytest.approx(S.brennan_rank(r), abs=1.0)


def test_fractional_beta_needs_more_than_the_rule():
    r = S.Radar(prf_hz=240.0)                                          # beta 1.25
    assert S.brennan_rank(r) < S.clutter_rank(r, 0.0) <= r.n + (r.m - 1) * np.ceil(r.beta)


def test_clutter_lies_on_the_ridge():
    r = S.Radar()
    cov = S.clutter_covariance(r)
    rinv = np.linalg.inv(cov + np.eye(len(cov)))
    on = S.steering(r, np.arcsin(0.3), 0.15 * r.beta * r.prf_hz)       # f / PRF = beta theta, theta = 0.5 sin(az)
    off = S.steering(r, np.arcsin(0.3), -0.15 * r.beta * r.prf_hz)
    assert np.real(off.conj() @ rinv @ off) > 1e3 * np.real(on.conj() @ rinv @ on)   # Capon: deep on the ridge


def test_optimum_loss_is_near_zero_away_from_clutter_and_deep_at_the_notch():
    r = S.Radar()
    loss = 10 * np.log10(S.sinr_loss(r, dop=np.array([0.0, 100.0])))
    assert loss[0] < -40 and loss[1] > -0.5


def test_dpca_cancels_only_at_beta_one():
    good = S.Radar().dpca()
    bad = replace(good, prf_hz=good.prf_hz / 1.25)
    for r, ok in ((good, True), (bad, False)):
        loss = 10 * np.log10(S.sinr_loss(r, S.dpca_weights(r), dop=np.array([60.0])))[0]
        assert (loss > -3) == ok


def test_three_bin_post_doppler_is_close_to_optimum_and_one_bin_is_not():
    r = S.Radar()
    dop = np.array([50.0, 100.0])
    opt = 10 * np.log10(S.sinr_loss(r, dop=dop))
    three = 10 * np.log10(S.sinr_loss(r, S.post_doppler_weights(r, 3), dop=dop))
    one = 10 * np.log10(S.sinr_loss(r, S.factored_weights(r), dop=dop))
    assert np.all(opt - three < 2.5)
    assert np.all(opt - one > 5)


def test_jammer_is_nulled():
    r = S.Radar(jammers_deg=(40.0,), jnr_db=30.0)
    loss = 10 * np.log10(S.sinr_loss(r, dop=np.array([100.0])))[0]
    assert loss > -1.0
    w = np.linalg.solve(S.covariance(r), S.steering(r, 0.0, 100.0)).reshape(r.m, r.n)
    a = S.spatial(r, np.radians(40.0))
    assert np.abs(w @ a.conj()).max() < 1e-3 * np.abs(w).sum()


def test_smi_follows_reed_mallett_brennan():
    r = S.Radar(n=4, m=5)
    cov = S.covariance(r)
    nm = r.n * r.m
    rng = np.random.default_rng(1)
    k = 2 * nm
    vals = []
    s = S.steering(r, 0.0, 90.0)
    opt = np.real(s.conj() @ np.linalg.solve(cov, s))
    for _ in range(400):
        w = S.smi_weights(S.draw(r, k, cov, rng), s)
        vals.append(abs(w.conj() @ s) ** 2 / np.real(w.conj() @ cov @ w) / opt)
    assert np.mean(vals) == pytest.approx((k + 2 - nm) / (k + 1), abs=0.02)


def test_map_finds_the_slow_mover_only_with_adaptation():
    from ew_toolbox.stap import demos

    _, _, d = demos.run_map(ranges=100, targets=((50, 0.0, 8.0, 0.0),), plots=False)
    by = {row["proc"]: row for row in d["rows"]}
    assert by["no adaptation"]["margin"] < 0
    assert by["post-Doppler, 3 bins"]["margin"] > 3 and by["full STAP"]["margin"] > 3


def test_web_scene_finds_the_moving_vehicles_and_not_the_parked_one():
    import base64

    from ew_toolbox.web import STRAIT
    from ew_toolbox.web.gmti import gmti

    cols, rows = STRAIT.size
    e = STRAIT.e0 + (np.arange(cols) + 0.5) * STRAIT.step
    n = STRAIT.n1 - (np.arange(rows) + 0.5) * STRAIT.step
    E, N = np.meshgrid(e, n)
    z = np.where(E < 60.0, -50.0, 5.0)                                             # a straight coast running north and south
    d = gmti(STRAIT, z, duration_s=6.0, looks_deg=(-3.0, 0.0, 3.0))
    s, f = d["summary"], d["frames"]
    truck = f[0]["movers"][0]
    assert d["id"] == "gmti" and s["frames"] == 3 and s["false"] == 0
    assert s["found"]["Car on a road inland"] == 3 and s["found"]["Parked lorry"] == 0
    # on a straight road across the beam the truck moves almost only across it: under the slowest speed STAP can see
    assert abs(truck["radial_ms"]) < s["mdv_ms"] and s["found"]["Truck on the coast road"] == 0
    assert all(m["under_db"] > 10 for m in f[0]["movers"] if m["ground_ms"])        # buried in the ground's echo without STAP
    assert len(base64.b64decode(f[0]["stap"])) == d["cells"] * len(d["dopplers_hz"]) and "conventional" not in f[1]
    assert abs(d["prf_hz"] * (299.792458 / d["freq_mhz"] / 2) / 2 / d["speed_ms"] - 1) < 1e-3   # beta 1
