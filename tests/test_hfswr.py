import numpy as np
import pytest

from ew_toolbox.hf.hfswr import (
    HFSWR,
    NMI_KM,
    SWRTarget,
    aircraft_rcs_m2,
    calibrate_system_db,
    doppler_hz,
    norton_factor_db,
    nvi_virtual_heights_km,
    range_doppler_environment,
    ship_rcs_m2,
)
from ew_toolbox.hf.ionosphere import Ionosphere
from ew_toolbox.hf.noise import (
    atmospheric_fa_db,
    external_noise_fa_db,
    galactic_fa_db,
    man_made_fa_db,
)
from ew_toolbox.hf.surface import bragg_frequency_hz


@pytest.mark.parametrize("f_mhz, measured_hz", [(2.90, 0.174), (8.37, 0.296)])
def test_bragg_lines_match_measurements_quoted_by_barrick(f_mhz, measured_hz):
    # Crombie et al.'s Barbados spectra, as reported in Barrick (1972)
    assert bragg_frequency_hz(f_mhz) == pytest.approx(measured_hz, abs=0.002)


def test_norton_factor_is_a_loss_that_grows_with_range_and_frequency():
    r = np.array([10.0, 50.0, 100.0, 200.0, 400.0])
    lo, hi = norton_factor_db(r, 4.0), norton_factor_db(r, 12.0)
    assert np.all(lo <= 0) and np.all(hi <= 0)
    assert np.all(np.diff(lo) < 0)
    assert np.all(hi < lo)


def test_ship_rcs_rule():
    assert ship_rcs_m2(4.0, 1.0) == pytest.approx(104.0)
    assert ship_rcs_m2(9.0, 4.0) == pytest.approx(52 * 3 * 8)


def test_aircraft_rcs_peaks_near_wing_resonance():
    span = 35.0
    fr = 299.792458 / (2 * span)
    f = np.linspace(1.5, 25, 200)
    rcs = np.array([aircraft_rcs_m2(x, span, median=False) for x in f])
    assert f[np.argmax(rcs)] == pytest.approx(fr, rel=0.1)
    assert aircraft_rcs_m2(fr, span, median=False) == pytest.approx(0.86 * (2 * span) ** 2, rel=0.01)
    assert aircraft_rcs_m2(fr, span) == pytest.approx(aircraft_rcs_m2(fr, span, median=False) / 10 ** 1.5)


def test_calibration_reproduces_the_operational_detection():
    radar = HFSWR(f_mhz=3.6)
    snr = radar.target_snr_db(ship_rcs_m2(3.6, 4.2), 150 * NMI_KM)
    assert float(snr) == pytest.approx(28.0, abs=1e-6)
    assert calibrate_system_db() == pytest.approx(radar.system_db)


def test_sea_clutter_level_and_slope():
    radar = HFSWR(f_mhz=4.5)
    cnr = radar.sea_cnr_db(np.array([50.0, 100.0, 200.0, 400.0]))
    assert np.all(np.diff(cnr) < 0)
    # Bragg echo far above noise near the radar, still well above it at 400 km at low HF
    assert cnr[0] > 70 and cnr[-1] > 20
    # sigma0 scales the clutter directly
    quieter = HFSWR(f_mhz=4.5, sigma0_db=-27.0)
    assert float(radar.sea_cnr_db(100.0) - quieter.sea_cnr_db(100.0)) == pytest.approx(10.0)


def test_low_frequency_reaches_farther_by_day_and_night_is_worse():
    rcs = ship_rcs_m2
    day = [HFSWR(f_mhz=f).detection_range_km(rcs(f, 4.2)) for f in (4.0, 8.0, 12.0)]
    assert day[0] > day[1] > day[2]
    night = HFSWR(f_mhz=4.5, hour=23).detection_range_km(rcs(4.5, 4.2))
    assert night < HFSWR(f_mhz=4.5, hour=12).detection_range_km(rcs(4.5, 4.2))


def test_noise_model_shapes():
    assert atmospheric_fa_db(5.0, 2) > atmospheric_fa_db(5.0, 12) + 15      # night >> day at low HF
    assert atmospheric_fa_db(3.0, 12) > atmospheric_fa_db(20.0, 12)
    assert man_made_fa_db(10.0, "quiet rural") == pytest.approx(53.6 - 28.6)
    assert galactic_fa_db(30.0) == pytest.approx(52 - 23 * np.log10(30))
    assert galactic_fa_db(3.0, fo_mhz=7.0) < galactic_fa_db(3.0) - 20      # blocked below foF2
    tot = external_noise_fa_db(10.0, 12)
    assert tot >= max(atmospheric_fa_db(10.0, 12), man_made_fa_db(10.0))


def test_nvi_clutter_sits_at_the_virtual_height():
    iono = Ionosphere.simple()
    h1, h2 = nvi_virtual_heights_km(iono, 4.5)
    assert 150 < h1 < 450 and h2 == pytest.approx(2 * h1)
    radar = HFSWR(f_mhz=4.5)
    kw = dict(n_meteors=0, interference=False, seed=1)
    with_iono = range_doppler_environment(radar, "air", 600.0, [], iono, **kw)
    without = range_doppler_environment(radar, "air", 600.0, [], None, **kw)
    centre = np.abs(with_iono.doppler_hz) < 0.1          # the overhead echo sits near 0 Hz, between the Bragg lines
    lin = lambda m: (10 ** (m.power_db[:, centre] / 10)).sum(1)
    excess = np.log10(lin(with_iono) / lin(without))
    first, second = with_iono.range_km < 1.5 * h1, with_iono.range_km >= 1.5 * h1
    assert abs(with_iono.range_km[first][np.argmax(excess[first])] - h1) < 3 * radar.range_cell_km
    assert abs(with_iono.range_km[second][np.argmax(excess[second])] - h2) < 3 * radar.range_cell_km     # and its double
    assert nvi_virtual_heights_km(iono, 30.0) == []    # above foF2: no overhead echo


def test_range_doppler_lines_targets_and_aliasing():
    radar = HFSWR(f_mhz=4.5)
    ship = SWRTarget("ship", 150.0, -6.0, ship_rcs_m2(4.5, 4.2))
    plane = SWRTarget("plane", 120.0, 150.0, aircraft_rcs_m2(4.5))
    m = range_doppler_environment(radar, "ship", 300.0, [ship, plane], n_meteors=0, interference=False, seed=2)
    k = np.argmin(np.abs(m.range_km - 60.0))
    peaks = m.doppler_hz[np.argsort(m.power_db[k])[-6:]]
    assert np.any(np.abs(peaks - radar.bragg_hz) < 0.02) or np.any(np.abs(peaks + radar.bragg_hz) < 0.02)
    s, p = m.targets
    assert s["doppler_hz"] == pytest.approx(doppler_hz(-6.0, 4.5)) and not s["aliased"]
    assert p["aliased"] and p["smeared"]                     # 4.5 Hz > +/-2 Hz ship-mode extent
    assert abs(p["doppler_hz"]) <= radar.extent_hz("ship")
    a = range_doppler_environment(radar, "air", 300.0, [plane], n_meteors=0, interference=False, seed=2)
    assert not a.targets[0]["aliased"]
    assert a.targets[0]["doppler_hz"] == pytest.approx(doppler_hz(150.0, 4.5))
