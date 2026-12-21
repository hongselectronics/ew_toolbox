"""IGRF-14, IRI's F2 maps and the trans-ionospheric link effects."""

from datetime import datetime

import numpy as np
import pytest

from ew_toolbox import geomag
from ew_toolbox.hf import ccir, transiono
from ew_toolbox.hf.raytrace import muf

DAYTON = (39.78, -84.08)


# Values from ppigrf 2.2 (IGRF-14), an independent implementation, in nT: north, east, down
@pytest.mark.parametrize("lat, lon, h, when, ref", [
    (39.78, -84.08, 0.3, datetime(2026, 12, 21), (20395.38, -2312.6, 47133.9)),
    (-33.9, 18.4, 0.0, datetime(1965, 6, 1), (11523.88, -5132.51, -27139.22)),
    (65.1, -147.5, 300.0, datetime(2015, 12, 13, 10), (10293.34, 3282.16, 48312.98)),
    (-5.0, 120.0, 450.0, datetime(2029, 7, 1), (30936.27, 156.57, -14779.15)),
])
def test_igrf_matches_an_independent_implementation(lat, lon, h, when, ref):
    got = geomag.field(lat, lon, h, when)
    assert np.allclose(got, ref, atol=2.0)


def test_igrf_refuses_dates_it_does_not_cover():
    with pytest.raises(ValueError):
        geomag.coefficients(2031.0)


def test_modip_is_zero_on_the_dip_equator_and_follows_the_dip():
    d = geomag.dip(np.array([-60.0, 0.0, 60.0]), 0.0, 300.0, 2025.0)
    assert d.modip[0] < -40 and d.modip[2] > 40
    assert np.all(np.sign(d.modip) == np.sign(d.inclination))


def test_reproduces_iri2016_at_fairbanks():
    """The iri2016 package's own test: 2015-12-13 10 UT, 65.1 N 147.5 W. IRI took its indices from ig_rz.dat
    (IG12 44.4 and 48.5, Rz12 57.8 and 61.2 for December and November, scaled by 0.7 since 2014) and its
    F10.7 from apf107.dat (365-day mean 103.0)."""
    p = ccir.peak(65.1, -147.5, datetime(2015, 12, 13, 10), ssn=(57.8 * 0.7, 61.2 * 0.7), ig12=(44.4, 48.5),
                  f107=103.0)
    assert p.foF2 == pytest.approx(2.4943397, rel=1e-5)
    assert p.NmF2 == pytest.approx(77149454300.0, rel=1e-5)
    assert p.hmF2 == pytest.approx(312.837677, rel=2e-4)


def test_ccir_and_ursi_maps_agree_roughly():
    w = datetime(2026, 12, 21, 15)
    u = ccir.peak(*DAYTON, w, 70)
    c = ccir.peak(*DAYTON, w, 70, maps="ccir")
    assert c.foF2 == pytest.approx(u.foF2, rel=0.1)
    assert c.m3000 == u.m3000


def test_equatorial_anomaly_in_the_afternoon():
    lat = np.arange(-40.0, 41.0, 1.0)
    p = ccir.peak(lat, np.full_like(lat, -30.0), datetime(2026, 3, 21, 18), 100)   # 16 h local
    at_equator = p.foF2[np.argmin(np.abs(p.modip))]
    north = p.foF2[p.modip > 10].max()
    south = p.foF2[p.modip < -10].max()
    assert north > 1.1 * at_equator and south > 1.1 * at_equator


def test_day_night_and_e_layer():
    w = datetime(2026, 12, 21)
    d = ccir.day_series(*DAYTON, w, 70, step_hours=1.0)
    noon = d["foF2"][np.argmin(np.abs(d["local"] - 12.5))]
    night = d["foF2"][np.argmin(np.abs(d["local"] - 3.5))]
    assert noon > 1.8 * night
    assert d["foE"].min() < 0.6 < 2.5 < d["foE"].max()
    assert np.all((d["muf3000"] / d["foF2"] > 2.4) & (d["muf3000"] / d["foF2"] < 4.0))


def test_ray_traced_muf_matches_the_map_m3000():
    p = ccir.peak(*DAYTON, datetime(2026, 12, 21, 18), 70)
    assert muf(p.table(), 3000.0) == pytest.approx(p.muf3000, rel=0.05)


def test_qp_equivalent_has_the_same_peak():
    p = ccir.peak(*DAYTON, datetime(2026, 12, 21, 18), 70)
    q = p.qp()
    assert q.fmax_mhz == pytest.approx(p.foF2)
    h = np.linspace(p.hmF2 - 60, p.hmF2, 7)
    assert np.allclose(np.sqrt(q.fp2(h)), p.plasma_freq_mhz(h), rtol=0.12)


def test_profile_peaks_at_hmf2_and_tec_is_sensible():
    p = ccir.peak(*DAYTON, datetime(2026, 12, 21, 18), 70)
    h = np.arange(80.0, 1000.0, 0.5)
    ne = p.electron_density(h)
    assert h[np.argmax(ne)] == pytest.approx(p.hmF2, abs=1.0)
    assert 10 < p.tec() < 60


def test_midpoint():
    assert ccir.midpoint(0, 0, 0, 90) == pytest.approx((0.0, 45.0))
    lat, lon = ccir.midpoint(*DAYTON, 51.5, -0.1)
    assert 50 < lat < 58 and -60 < lon < -35


def test_month_interpolation_is_continuous_across_mid_month():
    a = ccir.peak(*DAYTON, datetime(2026, 6, 14, 23, 59), 70)
    b = ccir.peak(*DAYTON, datetime(2026, 6, 15, 0, 0), 70)
    assert a.foF2 == pytest.approx(b.foF2, rel=0.02)


def test_itu_table_1_delay_and_dispersion():
    """ITU-R P.531 Table 1: 1 GHz, 30 deg elevation, 1e18 electrons/m^2: delay 0.25 us, dispersion
    about 0.4 ns/MHz."""
    stec = 1e18 * transiono.slant_factor(30.0)
    assert transiono.group_delay_s(stec, 1e9) == pytest.approx(0.25e-6, rel=0.1)
    assert transiono.dispersion_s(stec, 1e9, 1e6) == pytest.approx(0.45e-9, rel=0.15)


def test_link_slant_tec_and_faraday_scaling():
    w = datetime(2026, 12, 21, 18)
    a = transiono.link(*DAYTON, 180.0, 30.0, 1e9, w, 70)
    b = transiono.link(*DAYTON, 180.0, 30.0, 2e9, w, 70)
    assert a.stec_tecu / a.vtec_tecu == pytest.approx(transiono.slant_factor(30.0), rel=0.08)
    assert a.faraday_rad / b.faraday_rad == pytest.approx(4.0, rel=1e-6)
    assert a.range_error_m == pytest.approx(40.3 * a.stec_tecu * 1e16 / 1e18)
    # Faraday rotation is roughly K / f^2 * B_parallel * TEC; B is ~50 uT, so B_par under 50 uT
    assert 0.1 < a.faraday_rad < transiono.K_FARADAY * 5e-5 * a.stec_tecu * 1e16 / 1e18


def test_cli_maps_and_link(tmp_path, capsys, monkeypatch):
    from ew_toolbox.cli import main

    for argv in (["hf-maps", "--time", "2026-12-21T15:00", "--out", str(tmp_path / "m.png"), "--world",
                  str(tmp_path / "w.png")],
                 ["iono-link", "--time", "2026-12-21T18:00", "--freq-mhz", "250", "--bandwidth-mhz", "5"],
                 ["hf-muf", "--maps-at", "45,-40", "--maps-time", "2026-12-21T15:00", "--ranges-km", "3000"]):
        monkeypatch.setattr("sys.argv", ["ew-toolbox", *argv])
        main()
    out = capsys.readouterr().out
    assert "MUF(3000)" in out and "Faraday rotation" in out and "3000 km" in out
    assert (tmp_path / "m.png").exists() and (tmp_path / "w.png").exists()


def test_full_iri_cross_check():
    iri2016 = pytest.importorskip("iri2016")
    del iri2016
    try:
        t = ccir.iri2016_table(datetime(2015, 12, 13, 10), 65.1, -147.5)
    except Exception as exc:  # no Fortran compiler on this machine
        pytest.skip(f"iri2016 could not run: {exc}")
    assert t.fmax_mhz == pytest.approx(2.494, rel=0.05)


def test_hf_day_takes_the_maps(tmp_path, capsys, monkeypatch):
    from ew_toolbox.cli import main

    monkeypatch.setattr("sys.argv", ["ew-toolbox", "hf-day", "--maps-at", "39.78,-84.08", "--maps-time", "2026-12-21",
                                     "--hour-step", "12", "--fstep", "4", "--workers", "1",
                                     "--out", str(tmp_path / "d.png")])
    main()
    out = capsys.readouterr().out
    assert "IRI's maps over 39.78, -84.08" in out
    noon = [ln for ln in out.splitlines() if ln.strip().startswith("12.0")][0].split()
    assert 9.0 < float(noon[2]) < 10.5 and 2.5 < float(noon[3]) < 3.5       # foF2, foE at local noon


def test_faraday_loss_and_satellite_paths():
    from ew_toolbox.satcom.geometry import geo_ecef

    assert transiono.faraday_loss_db(0.0) == pytest.approx(0.0)
    assert transiono.faraday_loss_db(np.pi / 3) == pytest.approx(6.02, abs=0.01)
    assert transiono.faraday_loss_db(np.pi / 2) == 40.0
    e = transiono.to_target(40.0, -35.0, geo_ecef(-30.0), 300e6, datetime(2026, 12, 21, 15), 70)
    assert 40 < e.elev_deg < 47 and 10 < e.stec_tecu < 80
    with pytest.raises(ValueError):
        transiono.to_target(40.0, -35.0, geo_ecef(150.0), 300e6, datetime(2026, 12, 21, 15), 70)


def test_ionosphere_bias_on_jammer_location():
    from ew_toolbox.satcom.locate import ionosphere_bias, jammer_scene

    sc = jammer_scene()
    w = datetime(2026, 12, 21, 15)
    ku = ionosphere_bias(sc, w, 70)
    uhf = ionosphere_bias(sc, w, 70, 300e6)
    lower = ionosphere_bias(sc, w, 70, 250e6)
    assert abs(ku.tdoa_bias_s) < 1e-11 and ku.fix_shift_km < 0.01
    assert lower.tdoa_bias_s / uhf.tdoa_bias_s == pytest.approx((300 / 250) ** 2, rel=1e-6)
    assert lower.fdoa_bias_hz / uhf.fdoa_bias_hz == pytest.approx(300 / 250, rel=1e-6)
    assert 0.05 < uhf.fix_shift_km < 5.0          # far less than a kilometre of orbit error does


def test_effective_index_recovers_the_one_that_made_the_data(tmp_path):
    times, fo = ccir.synthetic_soundings(37.94, -75.47, datetime(2026, 12, 21), 95.0, noise=0.05)
    fit = ccir.fit_index(37.94, -75.47, times, fo, start_ssn=70.0)
    assert fit.ig12 == pytest.approx(95.0, abs=3.0)
    assert fit.rms_mhz < fit.rms_before_mhz
    assert ccir.ig12_from_ssn(fit.ssn) == pytest.approx(fit.ig12, abs=0.01)
    exact = ccir.fit_index(37.94, -75.47, times[:10], [ccir.peak(37.94, -75.47, t, 0.0, ig12=60.0).foF2
                                                        for t in times[:10]])
    assert exact.ig12 == pytest.approx(60.0, abs=1e-6) and exact.rms_mhz < 1e-9
    p = tmp_path / "s.csv"
    p.write_text("Time,foF2\n2026-12-21T00:00:00Z,6.1\n2026-12-21T00:15:00Z,\n2026-12-21T00:30:00+00:00,5.9\n")
    t, f = ccir.read_ionosonde_csv(p)
    assert len(t) == 3 and np.isnan(f[1]) and t[2] == datetime(2026, 12, 21, 0, 30)


def test_cli_fit(tmp_path, capsys, monkeypatch):
    from ew_toolbox.cli import main

    monkeypatch.setattr("sys.argv", ["ew-toolbox", "hf-fit", "--lat", "37.94", "--lon", "-75.47", "--make-example",
                                     str(tmp_path / "s.csv"), "--out", str(tmp_path / "f.png")])
    main()
    out = capsys.readouterr().out
    assert "effective IG12 94" in out and (tmp_path / "f.png").exists()
