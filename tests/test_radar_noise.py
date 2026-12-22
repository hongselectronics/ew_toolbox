"""P.372 noise at a receive site in the skywave and surface-wave radar tools."""

import numpy as np

from ew_toolbox.hf.hfswr import HFSWR, ship_rcs_m2
from ew_toolbox.hf.ionosphere import Ionosphere
from ew_toolbox.hf.noise import external_noise_fa_db
from ew_toolbox.hf.skywave import Conditions


def test_conditions_default_is_the_one_site_curve():
    iono = Ionosphere.simple(foF2=8.0)
    cond = Conditions(iono, hour=2.0)
    assert np.isclose(cond.fa_db(10.0), external_noise_fa_db(10.0, 2.0, "quiet rural", iono.fmax_mhz))


def test_conditions_site_uses_p372_at_the_receiver_local_time():
    iono = Ionosphere.simple(foF2=8.0)
    cond = Conditions(iono, hour=10.0, site=(39.78, -84.08), month=12, site_dt_h=-3.0)
    want = external_noise_fa_db(10.0, 7.0, "quiet rural", iono.fmax_mhz, lat_deg=39.78, lon_deg=-84.08, month=12)
    assert np.isclose(cond.fa_db(10.0), want)


def test_noisier_site_shortens_hfswr_detection():
    ship = ship_rcs_m2(4.5, 4.2)
    wet = HFSWR(hour=2.0, site=(1.3, 103.8), month=6)          # tropics, summer night
    cold = HFSWR(hour=2.0, site=(57.0, -2.0), month=12)        # high latitude, winter night
    assert wet.fa_db > cold.fa_db + 5.0
    assert wet.detection_range_km(ship) < cold.detection_range_km(ship)
    assert np.isclose(HFSWR(hour=12.0).noise_offset_db, HFSWR(hour=12.0).fa_db
                      - external_noise_fa_db(3.6, 12.0, "quiet rural"), atol=1.0)


def test_cli_noise_site(monkeypatch):
    from ew_toolbox import cli

    class A:
        noise_at, maps_at, maps_time, day, hour = "40,-84", None, None, 355, 12.0
    site, month, dt = cli._noise_site(A)
    assert site == (40.0, -84.0) and month == 12 and dt == 0.0

    class B(A):
        maps_at, maps_time = "30,130", "2026-06-21T03:00"
    site, month, dt = cli._noise_site(B, hour_lon=130.0)
    assert month == 6 and np.isclose(dt, (-84.0 - 130.0) / 15.0)
    site, month, dt = cli._noise_site(B)
    assert np.isclose(dt, (3.0 - 84.0 / 15.0 - 12.0) % 24.0)
