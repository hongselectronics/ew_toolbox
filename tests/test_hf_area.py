"""SNR over a map from one HF transmitter."""

from datetime import datetime

import numpy as np
import pytest

from ew_toolbox.hf import area as A
from ew_toolbox.hf import link

DAYTON = (39.78, -84.08)


@pytest.fixture(scope="module")
def coarse():
    return A.area(DAYTON, datetime(2026, 12, 21, 15), 14.0, 70, lat_range=(20.0, 60.0), lon_range=(-120.0, -40.0),
                  step_deg=4.0)


def test_outlines_and_destination():
    rings = A.world_outlines()
    assert len(rings) > 200 and all(r.shape[1] == 2 for r in rings)
    lat, lon = A.destination(0.0, 0.0, 90.0, np.pi / 2 * A.RE_KM)
    assert (float(lat), float(lon)) == pytest.approx((0.0, 90.0), abs=1e-9)
    lat, lon = A.destination(*DAYTON, 45.0, 3000.0)
    assert link.great_circle_km(*DAYTON, float(lat), float(lon)) == pytest.approx(3000.0, rel=1e-9)


def test_skip_zone_and_reach(coarse):
    a = coarse
    near = a.distance_km < 500.0
    assert near.any() and np.all(np.isnan(a.snr_db[near]))          # 14 MHz skips over the first few hundred km
    ok = np.isfinite(a.snr_db)
    assert ok.mean() > 0.5
    assert (a.snr_db[ok] >= a.required_snr_db).any()


def test_one_point_agrees_with_the_circuit_prediction(coarse):
    """A receiver on the grid gets the same strongest mode, and close to the same SNR, as hf-link on that
    path (the area view snaps control points to a 2 degree grid)."""
    a = coarse
    i, j = np.unravel_index(np.nanargmax(np.where(a.distance_km > 1500, a.snr_db, np.nan)), a.snr_db.shape)
    rx = (float(a.lat[i]), float(a.lon[j]))
    p = link.predict(DAYTON, rx, datetime(2026, 12, 21), 70, freqs=[14.0], hours=[15.0], design_mhz=14.0)
    assert a.mode[i, j] == p.mode[0, 0]
    assert a.snr_db[i, j] == pytest.approx(p.snr_db[0, 0], abs=3.0)


def test_cli(tmp_path, capsys, monkeypatch):
    from ew_toolbox.cli import main

    monkeypatch.setattr("sys.argv", ["ew-toolbox", "hf-area", "--time", "2026-12-21T15:00", "--region",
                                     "30,50,-100,-60", "--step", "5", "--out", str(tmp_path / "a.png")])
    main()
    out = capsys.readouterr().out
    assert "14 MHz from 39.78, -84.08" in out and (tmp_path / "a.png").exists()


def test_snr_points_fixed_excess_matches_default_shape():
    from datetime import datetime

    import numpy as np

    from ew_toolbox.hf.area import snr_points

    lat, lon = np.array([45.0, 51.5, 30.0]), np.array([-60.0, -0.1, -84.0])
    when = datetime(2026, 12, 21, 15)
    a = snr_points((39.78, -84.08), when, 14.0, 70.0, lat, lon)
    b = snr_points((39.78, -84.08), when, 14.0, 70.0, lat, lon, excess_db=9.0)
    assert a[0].shape == b[0].shape == (3,) and np.isnan(a[0][2]) == np.isnan(b[0][2])
    assert np.allclose(np.nan_to_num(a[2]), np.nan_to_num(b[2]))


def test_far_receivers_use_p533_long_method_like_hf_link():
    from datetime import datetime

    import numpy as np

    from ew_toolbox.hf import link
    from ew_toolbox.hf.area import snr_points

    when = datetime(2026, 12, 21, 15)
    lat, lon = np.array([-30.0, -33.0, 52.0]), np.array([114.0, 150.0, 0.0])
    snr, mode, dist = snr_points((39.78, -84.08), when, 14.0, 70.0, lat, lon)
    assert list(mode[:2]) == ["long", "long"] and dist[0] > 9000 and dist[2] < 7000
    for k in range(2):
        p = link.predict((39.78, -84.08), (lat[k], lon[k]), datetime(2026, 12, 21), 70.0, freqs=np.array([14.0]),
                         hours=np.array([15.0]))
        assert snr[k] == pytest.approx(p.snr_db[0, 0], abs=0.01)
