"""Terrain: the horizon, the knife edge of ITU-R P.526, line of sight over known shapes, tiles and viewsheds."""

import numpy as np
import pytest

from ew_toolbox import terrain as tr


def test_distances_and_horizon():
    d, brg = tr.distance_bearing(35.0, -106.5, 35.2, -106.3)
    lat, lon = tr.destination(35.0, -106.5, brg, d)
    assert (float(lat), float(lon)) == pytest.approx((35.2, -106.3), abs=1e-9)        # there and back
    assert tr.distance_bearing(0.0, 0.0, 0.0, 1.0)[0] == pytest.approx(111.195, abs=0.001)
    # the radio horizon over a 4/3 Earth is the textbook 4.12 (sqrt h1 + sqrt h2) km, heights in metres
    assert tr.radio_horizon_km(10.0, 2.0) == pytest.approx(4.12 * (10 ** 0.5 + 2 ** 0.5), rel=0.002)
    assert tr.radio_horizon_km(100.0) == pytest.approx(41.2, rel=0.002)


def test_knife_edge_loss():
    assert float(tr.knife_edge_loss_db(0.0)) == pytest.approx(6.02, abs=0.05)         # grazing: half the field
    assert float(tr.knife_edge_loss_db(-0.78)) == 0.0 and float(tr.knife_edge_loss_db(-3.0)) == 0.0
    assert np.all(np.diff(tr.knife_edge_loss_db(np.linspace(-0.7, 6, 80))) > 0)
    special = pytest.importorskip("scipy.special")
    for nu in (-0.7, 0.0, 0.5, 1.0, 2.0, 3.0, 5.0):                                   # against the Fresnel integrals
        s, c = special.fresnel(nu)
        exact = -20 * np.log10(abs((1 + 1j) / 2 * ((0.5 - c) - 1j * (0.5 - s))))
        assert float(tr.knife_edge_loss_db(nu)) == pytest.approx(exact, abs=0.15)


def test_clearance_over_a_known_ridge():
    d = np.linspace(0.0, 20.0, 401)
    flat = np.zeros_like(d)
    c = tr.clearance(d, flat, 30.0, 30.0, 300.0)
    mid = d.size // 2
    assert c.bulge_m[mid] == pytest.approx(10e3 * 10e3 / (2 * 4 / 3 * 6371e3), rel=1e-9)     # 5.9 m at mid-path
    assert c.fresnel_m[mid] == pytest.approx(np.sqrt(0.99931 * 10e3 * 10e3 / 20e3), rel=1e-3)  # sqrt(lambda d1 d2 / d)
    assert c.visible and c.index == mid and c.clearance_m == pytest.approx(30.0 - c.bulge_m[mid])
    ridge = flat.copy()
    ridge[mid] = 30.0 - c.bulge_m[mid]                                   # a ridge that just touches the ray
    g = tr.clearance(d, ridge, 30.0, 30.0, 300.0)
    assert g.nu == pytest.approx(0.0, abs=1e-9) and g.loss_db == pytest.approx(6.03, abs=0.02)
    high = tr.clearance(d, flat, 100.0, 100.0, 300.0)                    # taller masts, so that a ridge can stand clear
    ridge[mid] = 100.0 - high.bulge_m[mid] - 0.6 * high.fresnel_m[mid]   # 0.6 of a Fresnel radius below the ray: free
    free = tr.clearance(d, ridge, 100.0, 100.0, 300.0)
    assert free.visible and free.index == mid and free.fresnel_fraction == pytest.approx(0.6, abs=1e-6)
    assert free.loss_db == 0.0 and free.nu == pytest.approx(-0.6 * np.sqrt(2.0), abs=1e-6)
    ridge[mid] = 200.0
    b = tr.clearance(d, ridge, 30.0, 30.0, 300.0)
    assert not b.visible and b.clearance_m < -160 and b.loss_db == pytest.approx(23.8, abs=0.1)   # nu = 3.52
    assert tr.clearance(d, ridge, 30.0, 30.0, 30.0).loss_db < b.loss_db  # a longer wave bends round more easily


def test_grid_lookup_and_tiles(tmp_path):
    z = np.arange(9.0).reshape(3, 3) * 100.0
    t = tr.Terrain(35.0, -107.0, 0.5, 0.5, z)
    assert float(t.height(35.0, -107.0)) == 0.0 and float(t.height(36.0, -106.0)) == 800.0
    assert float(t.height(35.25, -106.75)) == pytest.approx((0 + 100 + 300 + 400) / 4)
    assert float(t.height(40.0, -100.0)) == 800.0                        # off the grid: the nearest edge
    assert t.extent == pytest.approx((-107.0, -106.0, 35.0, 36.0)) and t.summit(1.0) == (36.0, -106.0)
    path = tmp_path / "N35W107.hgt"
    tr.save_hgt(t, path)
    assert path.stat().st_size == 18                                     # nine big-endian 16-bit samples
    back = tr.load_hgt(path)
    assert (back.lat0, back.lon0, back.dlat) == (35.0, -107.0, 0.5) and np.array_equal(back.z, z)
    raw = np.array([[5, -32768], [7, 9]], dtype=">i2")                    # rows from the north; one void
    raw.tofile(tmp_path / "S01E010.hgt")
    south = tr.load_hgt(tmp_path / "S01E010.hgt")
    assert (south.lat0, south.lon0) == (-1.0, 10.0) and south.z.tolist() == [[7.0, 9.0], [5.0, 5.0]]
    with pytest.raises(ValueError, match="south-west corner"):
        tr.load_hgt(tmp_path / "tile.hgt")


def test_viewshed_behind_a_wall():
    n = 201
    z = np.zeros((n, n))
    z[:, 120] = 300.0                                                    # a north-south wall east of the middle
    t = tr.Terrain(-0.2, -0.2, 0.002, 0.002, z)
    vs = tr.viewshed(t, 0.0, 0.0, 20.0, 2.0, 300.0, radius_km=20.0, n_az=72, n_r=200)
    east, west = 18, 54                                                  # bearings 90 and 270 deg
    wall_km = tr.distance_bearing(0.0, 0.0, 0.0, -0.2 + 120 * 0.002)[0]
    assert vs.visible[west].all()
    assert vs.visible[east][vs.r_km < wall_km - 0.3].all() and not vs.visible[east][vs.r_km > wall_km + 0.3].any()
    assert vs.loss_db[east][-1] > 20.0
    assert vs.loss_db[west][:5].max() == 0.0 and vs.loss_db[west].max() < 6.1     # low over flat ground, grazing at most
    inside, seen, loss = vs.lookup(np.array([0.0, 0.0, 0.0]), np.array([-0.1, 0.1, 0.5]))
    assert inside.tolist() == [True, True, False] and seen.tolist()[:2] == [True, False] and loss[1] > 20.0
    los = tr.line_of_sight(t, 0.0, 0.0, 20.0, 0.0, 0.1, 2.0, 300.0)
    assert not los.visible and los.d_km[los.index] == pytest.approx(wall_km, abs=0.1)
    assert los.loss_db == pytest.approx(float(loss[1]), abs=3.0)         # the map and the profile agree, to the grid


def test_synthetic_hills_and_the_command(tmp_path, monkeypatch, capsys):
    import sys

    from ew_toolbox.cli import main

    a, b = tr.synthetic(seed=4, n=65), tr.synthetic(seed=4, n=65)
    assert np.array_equal(a.z, b.z) and not np.array_equal(a.z, tr.synthetic(seed=5, n=65).z)
    assert a.z.min() == pytest.approx(1600.0) and a.z.max() == pytest.approx(2500.0)
    w, e, s, n = a.extent
    assert tr.distance_bearing(s, w, n, w)[0] == pytest.approx(80.0, rel=1e-3)
    out = tmp_path / "los.png"
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "terrain-los", "--radius-km", "20", "--out", str(out)])
    main()
    text = capsys.readouterr().out
    assert "line of sight: no" in text and "knife-edge loss" in text and out.stat().st_size > 20_000
