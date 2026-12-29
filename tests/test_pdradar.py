"""Airborne pulse-Doppler radar: PRF ambiguities, blind zones, clutter, detection, ambiguity resolution, a dwell,
and the pulse train through the ESM classifier."""

import json

import numpy as np
import pytest

from ew_toolbox.pdradar import core as P
from ew_toolbox.pdradar import resolve as Z
from ew_toolbox.pdradar import sim as S


def test_ambiguities_and_classes():
    r = P.PDRadar()
    assert float(P.unambiguous_range(10e3)) == pytest.approx(14989.6, abs=0.1)
    assert float(P.blind_speed(r, 10e3)) == pytest.approx(0.0299792458 * 10e3 / 2)
    assert [P.prf_class(r, p) for p in (900, 12e3, 200e3)] == ["low", "medium", "high"]
    f, half = P.mainlobe_clutter(r)
    assert f == pytest.approx(2 * 250 / r.wavelength * np.cos(np.radians(4)), rel=1e-9) and 150 < half < 250


def test_eclipsing_and_notch():
    r = P.PDRadar(pw_s=4e-6, bandwidth_hz=1e6)
    prf = 10e3
    ru = float(P.unambiguous_range(prf))
    clear_v = 600.0
    f_mlc, _ = P.mainlobe_clutter(r)
    v_mlc = f_mlc * r.wavelength / 2
    assert not P.visible(r, prf, 3 * ru + 200.0, clear_v)          # echo back while transmitting
    assert not P.visible(r, prf, 3 * ru - 100.0, clear_v)          # overlapping the next pulse
    assert P.visible(r, prf, 3 * ru + ru / 2, clear_v)
    assert not P.visible(r, prf, 3 * ru + ru / 2, v_mlc)           # in the main-lobe clutter notch
    assert not P.visible(r, prf, 3 * ru + ru / 2, v_mlc + 2 * float(P.blind_speed(r, prf)))   # a fold of it
    R = np.linspace(1e3, 100e3, 4000)
    blind = 1 - P.visible(r, prf, R, clear_v).mean()
    assert blind == pytest.approx((2 * r.pw_s + r.recovery_s) * prf, abs=0.01)


def test_design_beats_an_even_spread():
    r = P.PDRadar(pw_s=4e-6, bandwidth_hz=1e6)
    R = np.linspace(5e3, 120e3, 360)
    V = np.linspace(-300, 900, 240)
    even = list(np.linspace(8e3, 20e3, 8))
    ps, frac = P.design_prfs(r, n=8, m=3, rounds=3)
    assert frac >= (P.visibility(r, even, R, V) >= 3).mean() and len(ps) == 8 and 8e3 <= min(ps) <= max(ps) <= 20e3


def test_clutter_where_it_should_be():
    r = P.PDRadar(pw_s=4e-6, bandwidth_hz=1e6, doppler_sidelobe_db=-300)
    pt = P.clutter_patches(r)
    f_mlc, _ = P.mainlobe_clutter(r)
    h, edges = np.histogram(pt.doppler_hz, bins=400, weights=pt.cnr)
    far = pt.range_m > 20e3
    hf, ef = np.histogram(pt.doppler_hz[far], bins=400, weights=pt.cnr[far])
    assert abs(0.5 * (ef[np.argmax(hf)] + ef[np.argmax(hf) + 1]) - f_mlc) < 3 * (ef[1] - ef[0])   # main beam
    assert np.abs(pt.doppler_hz).max() <= 2 * r.speed_ms / r.wavelength * (1 + 1e-9)                # no faster
    ring = np.bincount(np.round(pt.range_m / r.gate_m).astype(int), weights=pt.cnr)
    assert abs(np.argmax(ring) * r.gate_m - r.alt_m) < 2 * r.gate_m          # the altitude return is strongest
    fm = P.clutter_map(r, 10e3, pt)
    inside = (pt.range_m % float(P.unambiguous_range(10e3))) < fm.cnr.shape[0] * r.gate_m
    assert fm.cnr.sum() == pytest.approx(r.pulses * pt.cnr[inside].sum(), rel=1e-6)   # folding keeps the power


def test_detection_statistics():
    assert float(P.pd_swerling1(10 ** 2.114, 1e-6)) == pytest.approx(0.9, abs=0.002)
    p = np.array([0.6] * 5)
    from math import comb
    want = sum(comb(5, k) * 0.6 ** k * 0.4 ** (5 - k) for k in range(3, 6))
    assert float(P.m_of_n(p, 3)) == pytest.approx(want)
    r, prfs, m = P.preset("medium")
    f_mlc, _ = P.mainlobe_clutter(r)
    v_mlc = f_mlc * r.wavelength / 2
    d = P.detection(r, prfs, [20e3, 140e3], [v_mlc, 600.0], 5.0, m)
    assert d.pd[0, 0] < 0.01 and d.pd[0, 1] > 0.99 and d.pd[1, 1] < 0.05


def test_chinese_remainder():
    assert Z.crt([2, 3, 2], [3, 5, 7]) == 23
    rng = np.random.default_rng(1)
    mods = [31, 37, 41]
    for x in rng.integers(0, 31 * 37 * 41, 20):
        assert Z.crt([x % q for q in mods], mods) == x
    with pytest.raises(ValueError, match="coprime"):
        Z.crt([1, 1], [4, 6])


def test_coincidence_with_a_miss_and_noise():
    periods = list(P.unambiguous_range([8150, 8900, 11150, 14000, 17950]))
    rng = np.random.default_rng(0)
    true = [37000.0, 61500.0]
    meas = [[(t % p) + rng.normal(0, 30) for t in true] for p in periods]
    meas[2] = meas[2][:1]                                       # one PRF missed the second target
    res = Z.coincidence(meas, periods, 150e3, 100.0, 3)
    got = sorted((round(r.value), r.support) for r in res[:2])
    assert abs(got[0][0] - 37000) < 60 and got[0][1] == 5 and abs(got[1][0] - 61500) < 60 and got[1][1] == 4


def test_resolve_2d_exact():
    r, prfs, m = P.preset("medium")
    truth = [(35e3, 600.0), (48e3, -150.0)]
    dets, vcell = [], []
    for p in prfs:
        ru, vb = float(P.unambiguous_range(p)), float(P.blind_speed(r, p))
        dets.append(np.array([[R % ru, V % vb] for R, V in truth]))     # as one PRF sees them
        vcell.append(r.wavelength / 2 * p / r.pulses)
    res = Z.resolve_2d(dets, list(P.unambiguous_range(prfs)), list(P.blind_speed(r, prfs)), r.gate_m, vcell,
                       150e3, (-400.0, 1000.0), m)
    for R, V in truth:
        assert any(abs(x.range_m - R) <= r.gate_m and abs(x.closing_ms - V) <= 4 and x.support == 8 for x in res)


def test_dwell_finds_the_targets():
    r, prfs, m = P.preset("medium")
    res = S.run(r, prfs, [S.Target(35e3, 600), S.Target(22e3, 120, 3), S.Target(48e3, -150, 10)], m, seed=0)
    assert all(f is not None for f in res.found) and len(res.ghosts) <= 3
    for t, f in zip(res.targets, res.found):
        assert abs(f.range_m - t.range_m) < 300 and abs(f.closing_ms - t.closing_ms) < 6


@pytest.mark.parametrize("name", ["medium", "high", "low"])
def test_pulse_train_reads_as_dwell_and_switch(name):
    from ew_toolbox.deinterleave.analysis import classify_pri
    r, prfs, m = P.preset(name)
    pd = S.pulse_train(r, prfs, dwells=2)
    a = classify_pri(pd.toa, toa_noise_s=10e-9)
    assert a.kind == "dwell_switch"
    assert sorted(a.values_s) == pytest.approx(sorted(1 / np.array(prfs)), rel=2e-3)


def test_command(tmp_path, monkeypatch, capsys):
    import sys

    import matplotlib
    matplotlib.use("Agg")
    from ew_toolbox import cli
    out, js, pdw = tmp_path / "pd.png", tmp_path / "pd.json", tmp_path / "pdw.csv"
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "pd-radar", "--out", str(out), "--json", str(js), "--pdw-out",
                                      str(pdw)])
    cli.main()
    text = capsys.readouterr().out
    assert "dwell & switch" in text and "Seen by at least 3 of 8" in text and out.exists()
    rec = json.loads(js.read_text())
    assert len(rec["prfs_hz"]) == 8 and all(t["found"] for t in rec["targets"])
    from ew_toolbox.deinterleave.pdw import PDWs
    assert len(PDWs.from_csv(pdw)) == 1224
