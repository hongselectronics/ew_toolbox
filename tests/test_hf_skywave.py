"""Skywave radar equation: path geometry, power density, absorption, noise and detection range."""

import numpy as np
import pytest

from ew_toolbox.hf import Ionosphere, trace_fan
from ew_toolbox.hf.antennas import Antenna, Curtain, LinearArray, Monopole, kit
from ew_toolbox.hf.ionosphere import QPLayer
from ew_toolbox.hf.skywave import (
    KT0_DBW_HZ,
    Conditions,
    SkywaveRadar,
    Tubes,
    absorption_db,
    absorption_index,
    bounce_loss_db,
    budget_lines,
    compare,
    detection_span,
    hop_paths,
    one_way,
    overlap,
    radar_equation_db,
    ray_tubes,
    solar_zenith_deg,
)

DAY = Ionosphere.simple(foF2=9.0, hmF2=300.0, ymF2=100.0, foE=3.5)
NIGHT = Ionosphere.simple(foF2=5.0, hmF2=350.0, ymF2=110.0, foE=0.6)


class Hemisphere(Antenna):
    """Equal intensity over the whole sky: gain 2."""

    def _power(self, elev, az, f_mhz, ground):
        e, _ = np.broadcast_arrays(np.asarray(elev, dtype=float), np.asarray(az, dtype=float))
        return np.ones_like(e), np.zeros_like(e)


class Flat(Antenna):
    """The same gain at every angle, for examples that give antenna gains as plain numbers."""

    def __init__(self, gain_db: float):
        self.g = 10 ** (gain_db / 10)

    def gain(self, elev_deg, az_deg, f_mhz, ground="perfect"):
        e, _ = np.broadcast_arrays(np.asarray(elev_deg, dtype=float), np.asarray(az_deg, dtype=float))
        return self.g + 0 * e, 0 * e

    def directivity(self, elev_deg, az_deg, f_mhz, ground="perfect"):
        return self.gain(elev_deg, az_deg, f_mhz, ground)[0]

    def ground_loss_db(self, f_mhz, ground):
        return 0.0


def _lossless(tb: Tubes) -> Tubes:
    return Tubes(tb.f_mhz, tb.elev_deg, tb.d_elev_rad, tb.lo_km, tb.hi_km, tb.hops, tb.group_km, tb.apex_km,
                 np.zeros_like(tb.loss_db), tb.re_km)


@pytest.mark.parametrize("f_mhz", [8.0, 15.0, 20.0])
def test_hop_paths_match_the_stepped_ray_tracer(f_mhz):
    elev = np.arange(2.0, 50.0, 1.0)
    quad = hop_paths(DAY, f_mhz, elev)
    fan = trace_fan(DAY, f_mhz, elev, step_km=0.1)
    assert np.array_equal(quad.landed, fan.landed) and quad.landed.sum() > 5
    ok = quad.landed
    assert np.median(np.abs(quad.ground_km - fan.ground_km)[ok]) < 1.0
    assert np.median(np.abs(quad.group_km - fan.group_km)[ok]) < 1.0
    assert np.max(np.abs(quad.apex_km - fan.apex_km)[ok]) < 1.0


def test_hop_paths_vary_smoothly_with_elevation():
    elev = np.arange(5.0, 8.0, 0.0125)
    d = hop_paths(DAY, 20.0, elev).ground_km
    assert np.all(np.diff(d) < 0)                              # the low ray: range falls as elevation rises
    assert np.std(np.diff(d, 2)) < 0.02                        # km; a stepped tracer's noise here is several km


def test_flat_mirror_gives_inverse_square():
    h, flat = 300.0, 6371.0e3                                  # an Earth so large it is flat
    elev = np.arange(2.0, 60.0, 0.02)
    d, r = 2 * h / np.tan(np.radians(elev)), 2 * h / np.sin(np.radians(elev))
    mid = 0.5 * (elev[:-1] + elev[1:])
    tb = Tubes(15.0, mid, np.radians(np.diff(elev)), np.minimum(d[:-1], d[1:]), np.maximum(d[:-1], d[1:]),
               np.ones(mid.size, int), 0.5 * (r[:-1] + r[1:]), np.full(mid.size, h), np.zeros(mid.size), flat)
    got = one_way(tb, Hemisphere(), "perfect", np.arange(400.0, 6000.0, 50.0), smooth_km=0.0)
    exact = 2.0 / (4 * np.pi * (got.range_km ** 2 + (2 * h) ** 2) * 1e6)
    assert np.max(np.abs(10 * np.log10(got.t / exact))) < 0.01
    assert np.allclose(got.group_km, np.hypot(got.range_km, 2 * h), rtol=2e-3)


def test_thin_layer_matches_a_spherical_mirror():
    """A thin, dense layer reflects like a mirror concentric with the Earth, for which the power density has a
    closed form. The curved mirror focuses: more power density than inverse-square over the same path."""
    a, hm = 6371.0, 300.0
    iono = Ionosphere([QPLayer("mirror", 60.0, hm, 4.0)])
    f = 10.0
    cond = Conditions(iono, chi_deg=120.0)
    tb = _lossless(ray_tubes(cond, f, np.arange(3.0, 40.0, 0.02), max_hops=1))
    edges = np.arange(700.0, 2800.0, 50.0)
    got = one_way(tb, Hemisphere(), "perfect", edges, smooth_km=0.0)
    h = float(np.nanmean(tb.apex_km))                          # where the layer actually turns the rays
    assert abs(h - (hm - 4.0)) < 1.0 and np.ptp(tb.apex_km) < 0.5

    def ground(elev_rad):
        phi = np.arcsin(a * np.cos(elev_rad) / (a + h))
        return 2 * a * (np.pi / 2 - elev_rad - phi)

    e = np.radians(np.linspace(3.0, 40.0, 40001))
    d = ground(e)
    slope = np.gradient(d, e)
    dens = 2.0 * np.cos(e) / (4 * np.pi * a * np.sin(d / a) * np.abs(slope) * np.sin(e)) / 1e6
    exact = np.interp(got.range_km, d[::-1], dens[::-1])
    assert np.max(np.abs(10 * np.log10(got.t / exact))) < 0.05
    focus = 10 * np.log10(got.t * 4 * np.pi * (got.group_km * 1e3) ** 2 / 2.0)
    assert np.all(focus > 0) and focus[-1] > focus[0] and 2.0 < focus[-1] < 8.0


def test_power_that_lands_equals_power_launched():
    tb = _lossless(ray_tubes(Conditions(DAY), 20.0, max_hops=1))
    edges = np.arange(0.0, 9000.0, 25.0)
    for smooth in (0.0, 100.0):
        got = one_way(tb, Hemisphere(), "perfect", edges, smooth_km=smooth)
        strip = tb.re_km * 1e3 * np.sin(got.range_km / tb.re_km) * np.diff(edges) * 1e3
        landed = np.nansum(got.t * np.sin(np.radians(np.nan_to_num(got.elev_deg))) * strip)
        launched = np.sum(2.0 * np.cos(np.radians(tb.elev_deg)) * tb.d_elev_rad / (4 * np.pi))
        assert abs(landed / launched - 1) < (0.002 if smooth == 0 else 0.03)
    share = overlap([0.0, 10.0, 40.0], [20.0, 10.0, 60.0], [0.0, 25.0, 50.0, 75.0])
    assert np.allclose(share.sum(axis=0), 1.0)
    assert np.allclose(share[:, 0], [1, 0, 0]) and np.allclose(share[:, 2], [0, .5, .5])


def test_absorption_formula():
    assert absorption_index(0.0, 0.0) == pytest.approx(1.0)
    assert absorption_index(0.0, 100.0) == pytest.approx(1.37)
    assert absorption_index(60.0, 0.0) == pytest.approx(np.cos(np.radians(0.881 * 60.0)) ** 1.3)
    assert absorption_index(120.0, 150.0) == 0.1                      # night floor
    up = float(absorption_db(10.0, 90.0, chi_deg=0.0, ssn=0.0, gyro_mhz=1.2))
    assert up == pytest.approx(677.2 / (11.2 ** 1.98 + 10.2))         # vertical ray, overhead sun: 5.3 dB
    low = float(absorption_db(10.0, 5.0, chi_deg=0.0, ssn=0.0))
    sec = 1 / np.sqrt(1 - (6371.0 * np.cos(np.radians(5.0)) / 6471.0) ** 2)
    assert low / up == pytest.approx(sec) and 4.5 < sec < 5.5
    assert float(absorption_db(20.0, 5.0)) < 0.35 * float(absorption_db(10.0, 5.0))    # falls roughly as 1/f^2
    assert 0 < float(bounce_loss_db(10.0, 15.0, "sea")) < 1.0 < float(bounce_loss_db(10.0, 15.0, "dry"))


def test_solar_zenith():
    assert solar_zenith_deg(0.0, 81, 12.0) < 1.5                      # equinox noon on the equator
    assert solar_zenith_deg(40.0, 172, 12.0) == pytest.approx(40.0 - 23.44, abs=0.2)
    assert solar_zenith_deg(40.0, 172, 0.0) > 100.0
    assert Conditions.at(DAY, 12.0, 40.0, 172).chi_deg == pytest.approx(16.6, abs=0.2)


@pytest.fixture(scope="module")
def day():
    cond = Conditions.at(DAY, 12.0, ssn=100.0)
    return cond, {f: ray_tubes(cond, f) for f in (15.0, 20.0)}


def test_radar_equation_terms(day):
    cond, tubes = day
    radar = SkywaveRadar(kit("lpda-array"), kit("rx-short"), "wet", "wet")
    res = radar.evaluate(cond, 20.0, 10.0, tubes=tubes[20.0])
    ok = np.isfinite(res.snr_db)
    total = sum(res.terms_db.values()) + res.tx.t_db + res.rx.t_db
    assert np.allclose(res.snr_db[ok], total[ok])
    assert res.terms_db["power"] == pytest.approx(53.01, abs=0.01) and res.terms_db["rcs"] == pytest.approx(10.0)
    assert res.noise_dbw_hz == pytest.approx(KT0_DBW_HZ + res.fa_db, abs=0.3)       # external noise dominates
    assert res.terms_db["losses"] == -13.0
    for change, gain in ((dict(p_avg_w=400e3), 3.01), (dict(cit_s=8.0), 3.01), (dict(loss_db=16.0), -3.0)):
        other = SkywaveRadar(radar.tx, radar.rx, "wet", "wet", **change).evaluate(cond, 20.0, 10.0, tubes=tubes[20.0])
        assert np.allclose(other.snr_db[ok] - res.snr_db[ok], gain, atol=0.01)
    more = radar.evaluate(cond, 20.0, lambda f: 100.0, tubes=tubes[20.0])
    assert np.allclose(more.snr_db[ok] - res.snr_db[ok], 10.0)
    lines = budget_lines(res, 2500.0)
    assert f"{res.snr_db[res.at(2500.0)]:9.1f} dB" in lines[-3] and "take-off" in "\n".join(lines)
    assert "no ray lands" in budget_lines(res, 600.0)[0]


def test_skip_zone_and_bounded_focusing(day):
    cond, tubes = day
    radar = SkywaveRadar(kit("lpda-array"), kit("rx-short"), "wet", "wet")
    res = radar.evaluate(cond, 20.0, 10.0, tubes=tubes[20.0])
    assert 1500.0 < res.skip_km < 1900.0
    assert not np.isfinite(res.snr_db[res.range_km < res.skip_km - 60.0]).any()
    j = res.at(res.skip_km + 60.0)
    assert res.snr_db[j] > res.snr_db[res.at(res.skip_km + 600.0)] + 8.0             # strongest just past the edge
    # one-way focusing, against inverse-square over the group path with the antenna gain at the take-off angle
    for k in (j, res.at(2500.0)):
        gain = float(radar.tx.gain_dbi(res.tx.elev_deg[k], 0.0, 20.0, "wet"))
        free = -10 * np.log10(4 * np.pi * (res.tx.group_km[k] * 1e3) ** 2)
        focus = res.tx.t_db[k] + res.tx.loss_db[k] - free - gain
        assert 2.0 < focus < 12.0
    # a fan four times finer changes little
    fine = radar.evaluate(cond, 20.0, 10.0, tubes=ray_tubes(cond, 20.0, np.arange(0.25, 50.0, 0.0125)))
    both = np.isfinite(res.snr_db) & np.isfinite(fine.snr_db)
    assert np.median(np.abs(res.snr_db[both] - fine.snr_db[both])) < 0.2


def test_path_sum_splits_into_spreading_focusing_loss_and_gain(day):
    cond, tubes = day
    tb = tubes[20.0]
    a = one_way(tb, kit("lpda-array"), "wet")
    b = one_way(tb, kit("curtain"), "sea")
    ok = a.t > 0
    spreading = -10 * np.log10(4 * np.pi * (a.group_km[ok] * 1e3) ** 2)
    assert np.allclose(spreading + a.focus_db[ok] - a.loss_db[ok] + a.antenna_db[ok], a.t_db[ok])
    single = ok & (b.t > 0) & (a.one_hop > 0.99) & (b.one_hop > 0.99)
    assert single.sum() > 20                                # focusing belongs to the path, not the antenna
    assert np.max(np.abs(a.focus_db[single] - b.focus_db[single])) < 0.1
    flat = one_way(tb, Flat(20.0), "wet")
    assert np.allclose(flat.antenna_db[ok], 20.0, atol=0.05)
    j = int(np.argmin(np.abs(a.range_km - 2500.0)))
    assert abs(a.antenna_db[j] - float(kit("lpda-array").gain_dbi(a.elev_deg[j], 0.0, 20.0, "wet"))) < 0.5


def test_published_worked_example():
    """Fabrizio, *High Frequency Over-the-Horizon Radar* (2013), sec. 1.3.9: 200 kW at 20 MHz, gains of 20 and
    30 dB, a 15 dBsm aircraft at 3000 km slant range (2900 km on the ground), 1 s of integration, 10 dB of system
    loss, a propagation factor of +3 dB, 6 dB of two-way absorption and noise at -185 dBW/Hz: 22 dB.

    The model is given the same hardware and works out the path for itself."""
    book = radar_equation_db(200e3, 20.0, 30.0, 20.0, 15.0, 1.0, 3000.0, -185.0, loss_db=16.0, propagation_db=3.0)
    assert book == pytest.approx(21.5, abs=0.1)             # the book rounds each term and prints 22
    radar = SkywaveRadar(Flat(20.0), Flat(30.0), p_avg_w=200e3, cit_s=1.0, loss_db=13.0)    # 10 dB + polarization
    out = {}
    for name, day_of_year, ssn in (("winter", 355, 50.0), ("summer", 172, 100.0)):
        res = radar.evaluate(Conditions.at(DAY, 12.0, 40.0, day_of_year, ssn=ssn), 20.0, 10 ** 1.5)
        j = res.at(2900.0)
        out[name] = dict(snr=res.snr_db[j], noise=res.noise_dbw_hz, focus=2 * res.tx.focus_db[j],
                         absorb=res.tx.loss_db[j] + res.rx.loss_db[j], path=res.tx.group_km[j],
                         elev=res.tx.elev_deg[j])
    w, s = out["winter"], out["summer"]
    assert abs(w["path"] - 3000.0) < 50.0 and 3.0 < w["elev"] < 6.0
    assert 9.0 < w["focus"] < 14.0                          # the book's +3 dB is focusing less polarization mismatch
    assert 6.0 < w["absorb"] < 12.0 and 18.0 < s["absorb"] < 25.0      # book: 3-6 dB usual, 10-20 dB when unfavourable
    assert -185.0 < w["noise"] < -175.0                     # book: -185 when quiet, median above -175
    with_book_noise = w["snr"] + w["noise"] + 185.0
    assert abs(with_book_noise - book) < 4.0                # a winter noon: within a few dB of the worked example
    assert w["snr"] < with_book_noise - 4.0                 # this model's median noise is higher than the book's quiet value
    assert s["snr"] < w["snr"] - 10.0                       # midsummer noon, high sunspot number: absorption takes over


def test_clutter_cell_matches_published_estimate():
    """Same book, sec. 4.1.2: a 10 kHz bandwidth and a 3 km aperture give a cell of 80 to 90 dB(m^2); with a
    backscatter coefficient of -20 dB a 10 to 20 dBsm aircraft is 40 to 60 dB below the clutter in its cell."""
    rx = LinearArray(Monopole(5.0), 300, 10.0)
    radar = SkywaveRadar(Flat(20.0), rx, bandwidth_hz=10e3)
    assert radar.sigma0_db == -20.0
    cond = Conditions.at(DAY, 12.0)
    for f in (15.0, 20.0):
        res = radar.evaluate(cond, f, 10 ** 1.5)
        for r in (2000.0, 3000.0):
            j = res.at(r)
            assert 80.0 < 10 * np.log10(res.cell_m2[j]) < 90.0
            assert -60.0 < res.scr_db[j] < -40.0


def test_site_ground_and_receive_noise(day):
    cond, tubes = day
    tb = tubes[20.0]
    rx = kit("rx-short")
    snr = {g: SkywaveRadar(kit("monopole-array"), rx, g, "wet").evaluate(cond, 20.0, 10.0, tubes=tb) for g in
           ("dry", "wet", "sea")}
    far = snr["dry"].at(3000.0)                                # low take-off angle: the site ground matters most
    assert snr["dry"].tx.elev_deg[far] < 6.0
    assert snr["sea"].snr_db[far] > snr["wet"].snr_db[far] + 4.0 > snr["dry"].snr_db[far] + 4.0
    near = snr["dry"].at(1800.0)                               # higher angle: it matters less
    assert snr["dry"].tx.elev_deg[near] > 12.0
    edge = {k: snr["sea"].snr_db[k] - snr["dry"].snr_db[k] for k in (near, far)}
    assert edge[far] > edge[near] + 3.0
    # Receive side: ground under the array costs gain, but external noise drops with it.
    quiet = {g: SkywaveRadar(kit("lpda-array"), rx, "wet", g).evaluate(cond, 20.0, 10.0, tubes=tb) for g in
             ("perfect", "dry")}
    assert rx.ground_loss_db(20.0, "dry") < -3.0
    gap = quiet["perfect"].snr_db[near] - quiet["dry"].snr_db[near]
    assert abs(gap) < 1.5
    deaf = {g: SkywaveRadar(kit("lpda-array"), rx, "wet", g, rx_noise_figure_db=60.0).evaluate(cond, 20.0, 10.0, tubes=tb)
            for g in ("perfect", "dry")}
    assert deaf["perfect"].snr_db[near] - deaf["dry"].snr_db[near] > gap + 2.5
    # a receive array 6.25 times longer: 8 dB more directivity, and a cell 6.25 times smaller
    long = SkywaveRadar(kit("lpda-array"), kit("rx-long"), "wet", "wet").evaluate(cond, 20.0, 10.0, tubes=tb)
    short = SkywaveRadar(kit("lpda-array"), rx, "wet", "wet").evaluate(cond, 20.0, 10.0, tubes=tb)
    assert long.snr_db[near] - short.snr_db[near] == pytest.approx(7.96, abs=0.3)
    assert short.cell_m2[near] / long.cell_m2[near] == pytest.approx(6.25, rel=0.1)
    assert long.scr_db[near] - short.scr_db[near] == pytest.approx(7.96, abs=0.5)
    assert long.cnr_db[near] > 40.0 and long.scr_db[near] < -30.0     # clutter far above noise, target far below clutter


def test_frequency_scan_and_span(day):
    cond, _ = day
    freqs = np.arange(8.0, 28.1, 2.0)
    cases = [("vertical array, dry", kit("monopole-array"), "dry"), ("vertical array, sea", kit("monopole-array"), "sea"),
             ("curtain", Curtain(4, 4, 1.0, 15.0), "wet")]
    scans = compare(cases, kit("rx-short"), cond, 10.0, freqs)
    top, fbest = scans[0].best()
    assert scans[0].snr_db.shape == (freqs.size, top.size)
    r = scans[0].range_km
    i1, i2 = int(np.argmin(np.abs(r - 1000))), int(np.argmin(np.abs(r - 2500)))
    assert fbest[i1] < fbest[i2]                               # farther targets want higher frequencies
    assert scans[1].span(12.0).covered_km > scans[0].span(12.0).covered_km
    out_of_band = [k for k, f in enumerate(freqs) if not 10.5 <= f <= 21.0]
    assert not np.isfinite(scans[2].snr_db[out_of_band]).any() and np.isfinite(scans[2].snr_db).any()
    span = detection_span([100, 200, 300, 400, 500], [0, 15, 5, 20, 0], 12.0)
    assert (span.near_km, span.far_km, span.covered_km) == (150.0, 450.0, 200.0) and span
    assert not detection_span([100, 200], [0, 1], 12.0)


def test_night_uses_lower_frequencies_and_loses_less():
    freqs = np.arange(6.0, 28.1, 2.0)
    day = Conditions.at(DAY, 12.0)
    night = Conditions.at(NIGHT, 0.0)
    assert night.chi_deg > 100.0
    out = {}
    for name, cond in (("day", day), ("night", night)):
        scan = compare([("tx", kit("lpda-array"), "wet")], kit("rx-short"), cond, 10.0, freqs)[0]
        top, fbest = scan.best()
        k = int(np.argmin(np.abs(scan.range_km - 2000)))
        res = scan.results[int(np.argmin(np.abs(freqs - fbest[k])))]
        out[name] = (fbest[k], res.tx.loss_db[k], res.fa_db)
    assert out["night"][0] < out["day"][0]
    assert out["night"][1] < 2.0 < out["day"][1]               # absorption nearly gone at night...
    assert out["night"][2] > out["day"][2] + 8.0               # ...but the noise is far higher


def test_animations(tmp_path, day):
    from PIL import Image

    from ew_toolbox.hf.skywave import animate_detection, animate_patterns

    cond, _ = day
    cases = [("vertical array, dry", kit("monopole-array"), "dry"), ("vertical array, sea", kit("monopole-array"), "sea")]
    scans = compare(cases, kit("rx-short"), cond, 10.0, np.arange(14.0, 24.1, 2.0))
    out = tmp_path / "sweep.gif"
    assert animate_detection(cases, scans, out, stride=1) == 6
    with Image.open(out) as im:
        assert im.n_frames == 6 and im.size[0] > 600
    out = tmp_path / "ground.gif"
    n = animate_patterns({"monopole": kit("monopole"), "dipole": kit("dipole")}, 15.0, out, steps=2, hold=1)
    assert n == 12                                           # dry, 2 steps, wet, 2 steps, sea, and back
    with Image.open(out) as im:
        assert im.n_frames > 6


def test_following_an_aircraft(tmp_path, day):
    from PIL import Image

    from ew_toolbox.hf.skywave import animate_track, fly, track_lines

    cond, _ = day
    radar = SkywaveRadar(kit("lpda-array"), kit("rx-short"), "wet", "wet")
    scan = radar.scan(cond, np.arange(10.0, 28.1, 1.0), 300.0)
    steady = fly(scan, 3000.0, 900.0, 250.0, 300.0, fading=False)
    assert steady.time_s.size == 29 and steady.range_km[0] == 3000.0 and steady.range_km[-1] == pytest.approx(900.0)
    lit = steady.index >= 0
    assert lit.sum() > 20 and np.array_equal(steady.snr_db[lit], steady.median_db[lit])
    assert np.all(np.diff(steady.f_mhz[lit]) <= 0)             # an inbound aircraft is followed down in frequency
    assert np.all(steady.closing_ms[lit] > 200.0) and np.all(steady.closing_ms[lit] < 250.0)   # speed along the ray
    i = int(np.nonzero(lit)[0][5])
    assert steady.doppler_hz[i] == pytest.approx(2 * steady.closing_ms[i] * steady.f_mhz[i] / 299.792458)
    assert np.array_equal(steady.detected, lit & (steady.median_db >= 15.0))
    faded = fly(scan, 3000.0, 900.0, 250.0, 300.0, seed=3)
    again = fly(scan, 3000.0, 900.0, 250.0, 300.0, seed=3)
    assert np.array_equal(faded.snr_db, again.snr_db) and not np.array_equal(faded.snr_db[lit], steady.snr_db[lit])
    many = fly(scan, 2500.0, 2400.0, 1.0, 1.0, seed=5)         # the fading is exponential about the median
    spread = 10 ** ((many.snr_db - many.median_db) / 10)
    assert np.median(spread) == pytest.approx(1.0, rel=0.03) and spread.mean() == pytest.approx(1 / np.log(2), rel=0.03)
    outbound = fly(scan, 900.0, 3000.0, 250.0, 300.0, fading=False)
    assert np.all(outbound.closing_ms[outbound.index >= 0] < 0)
    text = track_lines(faded)
    assert "detected on" in text[-1] and "first at" in text[-1]
    out = tmp_path / "track.gif"
    short = fly(scan, 2600.0, 1400.0, 250.0, 900.0, seed=2)
    assert animate_track(scan, short, out, "test", dpi=50) == short.time_s.size == 6
    with Image.open(out) as im:
        assert im.n_frames == 6 and im.size[0] > 400


def test_rays_to_a_point_and_their_paths():
    from ew_toolbox.hf.skywave import ray_paths, rays_to

    re = DAY.table().re_km
    assert rays_to(DAY, 20.0, 1000.0)[0].size == 0                  # inside the skip zone
    near, hops = rays_to(DAY, 20.0, 1000.0, nearest_km=3000.0)     # the ray that comes down nearest instead
    assert near.size == 1 and hops == 1
    assert rays_to(DAY, 12.0, 5200.0)[1] == 0                      # beyond two hops
    for f, d, count, want in ((20.0, 2000.0, 2, 1), (8.0, 600.0, 3, 1), (20.0, 4000.0, 2, 2)):
        elev, hops = rays_to(DAY, f, d)
        assert elev.size == count and hops == want and np.all(np.diff(elev) > 0)     # low ray first, then high
        paths, hop = ray_paths(DAY, f, elev, hops), hop_paths(DAY, f, elev)
        for (g, h), e, landing, apex in zip(paths, np.radians(elev), hop.ground_km, hop.apex_km):
            assert np.all(np.diff(g) > 0) and h[0] == 0.0 and h[-1] == pytest.approx(0.0, abs=1e-9)
            assert g[-1] == pytest.approx(hops * landing, abs=1e-6) and h.max() == pytest.approx(apex, abs=1e-6)
            back = re * (np.arccos(re * np.cos(e) / (re + 10.0)) - e)   # the last 10 km of height, in a straight line
            assert g[-1] - back == pytest.approx(d, abs=0.05)             # through the point, to 50 m
    # The stepped tracer follows the same path
    fan = trace_fan(DAY, 20.0, [8.0], step_km=0.1, record_paths=True)
    g, h = ray_paths(DAY, 20.0, [8.0])[0]
    assert g[-1] == pytest.approx(fan.ground_km[0], abs=2.0)
    assert np.abs(np.interp(fan.paths[0][0], g, h) - fan.paths[0][1]).max() < 1.0
    # A ray that goes through the ionosphere is followed to 50 km above the top of the profile
    g, h = ray_paths(DAY, 20.0, [40.0])[0]
    assert h[-1] == pytest.approx(DAY.table().top_km + 50.0, abs=0.3) and np.all(np.diff(h) > 0)


def test_aircraft_on_the_ray_picture(tmp_path, day):
    from PIL import Image

    from ew_toolbox.hf.skywave import animate_track_fan, fly

    cond, _ = day
    radar = SkywaveRadar(kit("lpda-array"), kit("rx-short"), "wet", "wet")
    scan = radar.scan(cond, np.arange(10.0, 28.1, 2.0), 300.0)
    out = tmp_path / "fan.gif"
    inbound = fly(scan, 2600.0, 1400.0, 250.0, 1200.0, seed=2)
    assert animate_track_fan(scan, inbound, DAY, out, "test", coast_km=1000.0, dpi=50) == inbound.time_s.size == 5
    with Image.open(out) as im:
        assert im.n_frames == 5 and im.size[0] == 500
        first = np.asarray(im.convert("RGB")).astype(int)
        assert tuple(first[2, 2]) == (255, 255, 255)               # the background stays exactly white
        im.seek(4)
        last = np.asarray(im.convert("RGB")).astype(int)
    assert 0.01 < (np.abs(last - first).max(axis=2) > 40).mean() < 0.5      # the picture moves; most of it stands still
    # Outbound, beyond one-hop reach at the end, and nothing lit at the start: every case draws
    outbound = fly(scan, 300.0, 5500.0, 250.0, 5200.0, seed=2)
    assert outbound.index[0] < 0 and np.all(outbound.closing_ms[outbound.index >= 0] < 0)
    assert animate_track_fan(scan, outbound, DAY, tmp_path / "out.gif", dpi=40) == 5


def test_commands(tmp_path, monkeypatch, capsys):
    from PIL import Image

    from ew_toolbox import cli

    out = tmp_path / "ant.png"
    monkeypatch.setattr("sys.argv", ["ew-toolbox", "hf-antenna", "--antennas", "monopole,curtain", "--out", str(out)])
    cli.main()
    text = capsys.readouterr().out
    assert out.stat().st_size > 10_000 and "curtain" in text and "cancels below" in text
    out = tmp_path / "detect.png"
    monkeypatch.setattr("sys.argv", ["ew-toolbox", "hf-detect", "--foF2", "9", "--foE", "3.5", "--fstep", "2", "--rx",
                                     "rx-short", "--out", str(out)])
    cli.main()
    text = capsys.readouterr().out
    assert out.stat().st_size > 30_000
    assert "signal-to-noise ratio" in text and "lpda-array by the sea" in text and "range covered at" in text
    out = tmp_path / "track.gif"
    monkeypatch.setattr("sys.argv", ["ew-toolbox", "hf-track", "--foF2", "9", "--foE", "3.5", "--fstep", "2", "--rx",
                                     "rx-short", "--revisit-s", "1500", "--out", str(out)])
    cli.main()
    text = capsys.readouterr().out
    assert out.stat().st_size > 20_000 and "this look dB" in text and "(8 frames)" in text
    with Image.open(out) as im:
        fan_size = im.size
    monkeypatch.setattr("sys.argv", ["ew-toolbox", "hf-track", "--foF2", "9", "--foE", "3.5", "--fstep", "2", "--rx",
                                     "rx-short", "--revisit-s", "3000", "--view", "panels", "--out", str(out)])
    cli.main()
    with Image.open(out) as im:
        assert im.n_frames == 4 and im.size[1] < fan_size[1]       # the ray picture is the taller of the two views
    out, gif = tmp_path / "day.png", tmp_path / "day.gif"
    monkeypatch.setattr("sys.argv", ["ew-toolbox", "hf-day", "--fstep", "3", "--hour-step", "8", "--rx", "rx-short",
                                     "--workers", "2", "--out", str(out), "--gif", str(gif)])
    cli.main()
    text = capsys.readouterr().out
    assert "foF2 from 5 MHz before sunrise to 9 MHz after noon" in text and "widest at" in text and "(3 frames)" in text
    assert out.stat().st_size > 20_000 and gif.stat().st_size > 10_000
    monkeypatch.setattr("sys.argv", ["ew-toolbox", "hf-day", "--profile", "x.csv"])
    with pytest.raises(SystemExit, match="--profile"):
        cli.main()


def test_a_generic_day():
    from ew_toolbox.hf.ionosphere import diurnal, e_layer_critical_mhz

    layers = lambda hour, **kw: {layer.name: layer for layer in diurnal(hour, **kw).layers}
    f2 = np.array([layers(h)["F2"].fo_mhz for h in np.arange(0.0, 24.0, 0.25)])
    assert f2.min() == pytest.approx(5.0, abs=0.01) and f2.max() == pytest.approx(9.0, abs=0.01)
    hours = np.arange(0.0, 24.0, 0.25)
    assert 13.0 <= hours[np.argmax(f2)] <= 16.0 and 3.5 <= hours[np.argmin(f2)] <= 5.5     # after noon; before sunrise
    assert layers(24.0)["F2"].fo_mhz == pytest.approx(layers(0.0)["F2"].fo_mhz)
    # a slower loss carries more of the day into the night
    assert layers(0.0, loss_hours=8.0)["F2"].fo_mhz > layers(0.0, loss_hours=2.0)["F2"].fo_mhz
    # the E layer follows the sun: 0.9 [(180 + 1.44 R) cos chi]^0.25 MHz, and a floor at night
    assert e_layer_critical_mhz(0.0, 0.0) == pytest.approx(0.9 * 180 ** 0.25)
    assert layers(12.0)["E"].fo_mhz == pytest.approx(0.9 * (324 * np.cos(np.radians(40.0 - 23.44))) ** 0.25, abs=0.01)
    assert layers(0.0)["E"].fo_mhz == 0.5 and layers(12.0, ssn=0.0)["E"].fo_mhz < layers(12.0, ssn=150.0)["E"].fo_mhz
    # the F2 layer sits higher and is thicker at night
    assert (layers(12.0)["F2"].hm_km, layers(12.0)["F2"].ym_km) == (300.0, 100.0)
    assert (layers(0.0)["F2"].hm_km, layers(0.0)["F2"].ym_km) == (350.0, 110.0)
    assert layers(12.0, foF2_day=12.0, foF2_night=4.0, hmF2_day=280.0)["F2"].hm_km == 280.0


def test_coverage_through_a_day(tmp_path):
    from PIL import Image

    from ew_toolbox.hf.skywave import animate_day, day_lines, plot_day, scan_day

    radar = SkywaveRadar(kit("lpda-array"), kit("rx-short"), "wet", "wet")
    hours = np.arange(0.0, 24.0, 3.0)
    freqs = np.arange(6.0, 28.1, 2.0)
    seen = []
    day = scan_day(radar, 300.0, freqs, hours, progress=lambda done, total: seen.append((done, total)))
    assert seen[-1] == (8, 8) and day.snr_db.shape == day.best_mhz.shape == (8, day.range_km.size)
    again = scan_day(radar, 300.0, freqs, hours, workers=3)
    assert np.array_equal(day.snr_db, again.snr_db, equal_nan=True) and np.array_equal(day.best_mhz, again.best_mhz,
                                                                                       equal_nan=True)
    noon, night = int(np.argmin(np.abs(hours - 12.0))), 0
    at = lambda km: int(np.argmin(np.abs(day.range_km - km)))
    # by day the ionosphere carries higher frequencies, and the radar uses them
    assert day.foF2_mhz[noon] > day.foF2_mhz[night] + 2 and day.foE_mhz[noon] > 3 and day.foE_mhz[night] == 0.5
    assert day.best_mhz[noon, at(2000)] > day.best_mhz[night, at(2000)] + 4
    assert day.chi_deg[noon] < 20 and day.chi_deg[night] > 100
    assert day.fa_10mhz_db[night] > day.fa_10mhz_db[noon] + 5            # and the night is noisier
    # with no absorption at night, two hops reach beyond the day's one-hop limit
    assert day.spans[night].far_km > day.spans[noon].far_km + 500
    # one scan at the conditions of that hour gives the same row
    from ew_toolbox.hf.ionosphere import diurnal
    one = radar.scan(Conditions.at(diurnal(12.0), 12.0, 40.0, 172, ssn=100.0), freqs, 300.0).best()[0]
    assert day.snr_db[noon] == pytest.approx(np.where(np.isfinite(one), one, np.nan), nan_ok=True)
    text = day_lines(day, every_h=6.0)
    assert len(text) == 6 and text[0].split()[:4] == ["hour", "sun", "deg", "foF2"] and "widest at" in text[-1]
    plot_day(day, "test").savefig(tmp_path / "day.png", dpi=60)
    assert animate_day(day, tmp_path / "day.gif", "test", dpi=50) == 8
    with Image.open(tmp_path / "day.gif") as im:
        assert im.n_frames == 8 and im.size[0] == 500
    assert (tmp_path / "day.png").stat().st_size > 20_000
