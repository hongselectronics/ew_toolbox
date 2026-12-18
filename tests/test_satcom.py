"""Satellite tools: geometry, the link equation, rain against the ITU's validation examples, jamming, and location."""

import numpy as np
import pytest

from ew_toolbox import satcom as sat
from ew_toolbox.geoloc import monte_carlo_coverage
from ew_toolbox.satcom.link import amplifier_output, pointing_loss_db
from ew_toolbox.satcom.locate import believed

# Rows of the ITU-R Study Group 3 software validation examples (rev 5.1) for P.838-3:
# elevation deg, GHz, rain mm/h, polarization tilt deg -> k, alpha, dB/km
P838 = [(31.07699124, 14.25, 26.48052, 0, 0.03975488, 1.12418043, 1.58130839),
        (40.232036, 14.25, 33.936232, 0, 0.04007624, 1.11804138, 2.06173213),
        (46.35969261, 14.25, 27.13586832, 0, 0.04030344, 1.11376017, 1.5920842),
        (31.07699124, 29.0, 26.48052, 0, 0.22106804, 0.95320005, 5.02180189),
        (40.232036, 29.0, 33.936232, 0, 0.22031404, 0.9504446, 6.27846024),
        (46.35969261, 29.0, 27.13586832, 0, 0.21978097, 0.9484851, 5.03135479)]
# and for the rain attenuation of P.618-13: latitude, station km, GHz, elevation, tilt, % of the year, R 0.01 % mm/h,
# slant path below the rain height km -> dB
P618 = [(51.5, 0.031382984, 14.25, 31.07699124, 0, 1.0, 26.48052, 4.690817392, 0.495317069),
        (41.9, 0.046122988, 14.25, 40.232036, 0, 1.0, 33.936232, 4.646913874, 0.623263001),
        (33.94, 0.0, 14.25, 46.35969261, 0, 1.0, 27.13586832, 3.542006965, 0.421017025),
        (51.5, 0.031382984, 14.25, 31.07699124, 0, 0.1, 26.48052, 4.690817392, 2.185847422),
        (41.9, 0.046122988, 14.25, 40.232036, 0, 0.1, 33.936232, 4.646913874, 2.696765133),
        (33.94, 0.0, 14.25, 46.35969261, 0, 0.1, 27.13586832, 3.542006965, 1.913387572),
        (51.5, 0.031382984, 14.25, 31.07699124, 0, 0.01, 26.48052, 4.690817392, 6.798072267),
        (41.9, 0.046122988, 14.25, 40.232036, 0, 0.01, 33.936232, 4.646913874, 8.223265009),
        (33.94, 0.0, 14.25, 46.35969261, 0, 0.01, 27.13586832, 3.542006965, 5.941806096)]


def test_rain_against_the_itu_validation_examples():
    for el, f, rain, tilt, k, alpha, gamma in P838:
        kk, aa = sat.rain_coefficients(f, el, tilt)
        assert (float(kk), float(aa)) == pytest.approx((k, alpha), rel=1e-6)
        assert float(sat.specific_attenuation(rain, f, el, tilt)) == pytest.approx(gamma, rel=1e-6)
    for lat, hs, f, el, tilt, p, r001, ls, want in P618:
        rain_height = hs + ls * np.sin(np.radians(el))
        assert float(sat.rain_attenuation_db(f, el, r001, lat, p, hs, rain_height, tilt)) == pytest.approx(want, rel=1e-6)
    a = sat.rain_attenuation_db(20.0, 35.0, 40.0, 40.0, np.array([1.0, 0.1, 0.01, 0.001]))
    assert np.all(np.diff(a) > 0) and float(sat.rain_attenuation_db(20.0, 35.0, 0.0, 40.0)) == 0.0
    assert float(sat.rain_attenuation_db(30.0, 35.0, 40.0, 40.0)) > float(sat.rain_attenuation_db(12.0, 35.0, 40.0, 40.0))


def test_geostationary_geometry():
    az, el, rng = sat.look_angles(0.0, 10.0, 0.0, sat.geo_ecef(10.0))
    assert el == pytest.approx(90.0, abs=1e-6) and rng == pytest.approx(35_786_033.0, abs=1.0)
    az, el, rng = sat.look_angles(45.0, 10.0, 0.0, sat.geo_ecef(10.0))
    gamma = np.radians(45.0)                                             # the textbook formula for a spherical Earth
    assert az == pytest.approx(180.0, abs=1e-6)
    assert el == pytest.approx(np.degrees(np.arctan((np.cos(gamma) - 0.15127) / np.sin(gamma))), abs=0.15)
    assert sat.look_angles(-20.0, 10.0, 0.0, sat.geo_ecef(40.0))[0] == pytest.approx(60.0, abs=3.0)      # up and to the north-east
    s = sat.GeoSatellite(10.0, 0.05, phase_deg=0.0)
    p0, v0 = s.state(0.0)
    p1, _ = s.state(10.0)
    assert np.linalg.norm(p0) == pytest.approx(sat.GEO_RADIUS_M) and np.linalg.norm(v0) == pytest.approx(2.683, abs=0.002)
    assert (p1 - p0) / 10.0 == pytest.approx(v0, abs=1e-4)               # the velocity is the position's derivative
    quarter, vq = s.state(86164.0905 / 4)
    assert np.degrees(np.arcsin(quarter[2] / sat.GEO_RADIUS_M)) == pytest.approx(0.05) and np.linalg.norm(vq) < 1e-9


def test_link_equation_pieces():
    assert float(sat.fspl_db(38e6, 12e9)) == pytest.approx(92.45 + 20 * np.log10(12 * 38000), abs=0.01)
    assert sat.dish_gain_dbi(2.4, 14.25e9) == pytest.approx(10 * np.log10(0.6 * (np.pi * 2.4 / 0.021038) ** 2), abs=0.01)
    assert sat.dish_beamwidth_deg(2.4, 14.25e9) == pytest.approx(0.614, abs=0.001)
    assert float(pointing_loss_db(0.307, 0.614)) == pytest.approx(3.0, abs=0.01)   # half a beamwidth off: 3 dB
    assert sat.g_over_t_dbk(47.4, 150.0) == pytest.approx(25.64, abs=0.01)
    assert float(sat.cn0_dbhz(50.0, 205.6, 25.6)) == pytest.approx(50 - 205.6 + 25.6 + 228.6, abs=0.01)
    assert float(sat.combine_db(20.0, 20.0)) == pytest.approx(16.99, abs=0.01)
    assert float(sat.combine_db(20.0, 60.0)) == pytest.approx(20.0, abs=0.001)
    assert float(sat.qpsk_ber(9.6)) == pytest.approx(1e-5, rel=0.05) and float(sat.qpsk_ber(10.53)) == pytest.approx(1e-6, rel=0.05)
    assert sat.tolerable_js_db(10e6, 10e3, 10.0, 2.0) == pytest.approx(18.0)       # 30 dB of processing gain
    assert float(amplifier_output(1.0)) == 1.0 and float(amplifier_output(0.01)) == pytest.approx(0.0392, abs=1e-4)
    assert float(amplifier_output(4.0)) < 1.0 and float(amplifier_output(4.0, "linear")) == 1.0


def link(**kw):
    base = dict(eirp_dbw=58.9, bit_rate_hz=2e6, es_g_over_t_dbk=25.6)
    return {**base, **kw}


def test_clear_sky_link_is_the_two_halves_combined():
    bp = sat.BentPipe(other_traffic_db=None)
    r = bp.run(**link())
    up = 58.9 - float(sat.fspl_db(38.5e6, 14.25e9)) + 3.0 + 228.6
    assert r.cn0_up_dbhz == pytest.approx(up, abs=0.01)
    flux = 58.9 - 10 * np.log10(4 * np.pi * 38.5e6 ** 2)
    noise = 10 ** (-(up - 10 * np.log10(36e6)) / 10)                     # the transponder's own noise, over the carrier
    assert bp.flux_dbw_m2(58.9, 38.5e6) == pytest.approx(flux)
    assert r.input_backoff_db == pytest.approx(-88.0 - flux - 10 * np.log10(1 + noise), abs=0.01)
    down = 50.0 + r.carrier_share_db - float(sat.fspl_db(38.5e6, 11.95e9)) + 25.6 + 228.6
    assert r.cn0_down_dbhz == pytest.approx(down, abs=0.01)
    assert r.cn0_total_dbhz == pytest.approx(float(sat.combine_db(up, down)), abs=0.01)
    assert r.ebn0_db == pytest.approx(r.cn0_total_dbhz - 63.01, abs=0.01) and r.margin_db == pytest.approx(r.ebn0_db - 4.5)
    assert r.closes and r.robbing_db == 0.0 and r.js_db == -np.inf and np.isinf(r.cj0_dbhz)
    wet = bp.run(**link(loss_up_db=3.0, loss_down_db=2.0))
    assert wet.cn0_up_dbhz == pytest.approx(r.cn0_up_dbhz - 3.0) and wet.margin_db < r.margin_db - 2.0


def test_jammer_on_the_uplink():
    bp = sat.BentPipe()
    clear = bp.run(**link())
    same = bp.run(jammer=sat.Jammer(58.9, 36e6), **link())               # as strong as the carrier at the satellite
    assert same.js_db == pytest.approx(0.0, abs=1e-9)
    assert same.cj0_dbhz == pytest.approx(10 * np.log10(36e6), abs=1e-6)  # C/J0 = (C/J) x the jammer's bandwidth
    spot = bp.run(jammer=sat.Jammer(58.9, 1e6), **link())                # narrower than the signal: all of it gets in
    assert spot.cj0_dbhz == pytest.approx(10 * np.log10(2.4e6), abs=1e-6) and spot.ebn0_db < same.ebn0_db - 10
    off = bp.run(jammer=sat.Jammer(78.9, 36e6, discrimination_db=20.0), **link())   # 20 dB down the satellite's beam
    assert off.ebn0_db == pytest.approx(same.ebn0_db, abs=1e-6)
    strong = bp.run(jammer=sat.Jammer(80.0, 36e6), **link())
    assert strong.robbing_db > 10.0 and strong.cn0_down_dbhz == pytest.approx(clear.cn0_down_dbhz - strong.robbing_db, abs=0.01)
    assert not strong.closes and strong.input_backoff_db < 0.0           # the transponder is driven past saturation
    linear = sat.BentPipe(amplifier="linear").run(jammer=sat.Jammer(80.0, 36e6), **link())
    assert linear.robbing_db < strong.robbing_db                         # a clipping amplifier holds its output
    barrage = bp.jammer_eirp_to_break_dbw(36e6, **link())
    narrow = bp.jammer_eirp_to_break_dbw(2.4e6, **link())
    assert barrage - narrow == pytest.approx(10 * np.log10(36 / 2.4), abs=0.3)    # the bandwidth ratio, nearly
    assert bp.run(jammer=sat.Jammer(barrage, 36e6), **link()).margin_db == pytest.approx(0.0, abs=1e-6)
    assert np.isnan(bp.jammer_eirp_to_break_dbw(36e6, **link(eirp_dbw=20.0)))     # a link that never closed


def test_locating_a_transmitter_through_two_satellites():
    sc = sat.jammer_scene()
    clean = sc.problem.model(sc.x_true)
    east = sc.problem.model(sc.frame.ground(121.0, 80.0)) - clean
    north = sc.problem.model(sc.frame.ground(120.0, 81.0)) - clean
    assert abs(east[0]) > 10 * abs(north[0]) and abs(north[1]) > 100 * abs(east[1])    # TDOA: east-west; FDOA: north-south
    assert abs(east[0]) * 1e6 == pytest.approx(0.197, abs=0.005) and abs(north[1]) * 1e3 == pytest.approx(2.56, abs=0.05)
    fix = sat.locate_jammer(sc, clean)
    assert float(np.hypot(*fix.offset_en(sc.x_true))) < 5.0              # found from a 3000 km search area
    major, minor, _ = fix.summary()
    assert 8e3 < major < 11e3 and 5e3 < minor < 7.5e3
    ok, _ = monte_carlo_coverage(sc.problem, sc.x_true, sc.frame, sc.h_m, trials=200, rng=np.random.default_rng(2),
                                 start_jitter_m=3000.0)
    assert 0.9 <= ok <= 0.99
    more = sat.jammer_scene(times_s=(0.0, 3600.0, 7200.0))
    assert sat.locate_jammer(more, more.problem.model(more.x_true)).summary()[0] < 0.7 * major


def test_orbit_errors_and_the_reference_transmitter():
    sc = sat.jammer_scene()
    assert sat.ephemeris_bias_km(sc) == pytest.approx(0.0, abs=1e-3)
    along = sat.ephemeris_bias_km(sc, dpos_m=(0.0, 1000.0, 0.0))
    speed = sat.ephemeris_bias_km(sc, dvel_ms=(0.0, 0.0, 0.01))
    assert along == pytest.approx(7.4, abs=0.3) and speed == pytest.approx(18.5, abs=0.5)
    assert sat.ephemeris_bias_km(sc, dvel_ms=(0.0, 0.0, 0.02)) == pytest.approx(2 * speed, rel=0.03)   # small errors add up
    wrong = believed(sc, dpos_m=(0.0, 1000.0, 0.0), dvel_ms=(0.0, 0.0, 0.01))
    clean = sc.problem.model(sc.x_true)
    raw = float(np.hypot(*sat.locate_jammer(sc, clean, wrong).offset_en(sc.x_true))) / 1e3
    errs = []
    for ref in ((1500.0, -1000.0), (500.0, -300.0), (120.0, 80.0)):
        fix = sat.calibrated(sc, clean, wrong, ref, sc.problem.model(sc.frame.ground(*ref)))
        errs.append(float(np.hypot(*fix.offset_en(sc.x_true))) / 1e3)
    assert raw > 15.0 and errs[0] < raw / 3 and errs[1] < errs[0] / 2 and errs[2] < 0.01   # exact at the reference itself


def test_commands(tmp_path, monkeypatch, capsys):
    import sys

    from ew_toolbox.cli import main

    for cmd, name, want in ((["satcom-link"], "l.png", "EIRP to break the link"),
                            (["satcom-locate", "--trials", "0"], "j.png", "with a reference")):
        out = tmp_path / name
        monkeypatch.setattr(sys, "argv", ["ew-toolbox", *cmd, "--out", str(out)])
        main()
        assert want in capsys.readouterr().out and out.stat().st_size > 20_000
