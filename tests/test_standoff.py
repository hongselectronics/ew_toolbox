"""Standing off: noise and what it leaves, a repeater against a range tracker, and decoys."""

import json

import numpy as np
import pytest

from ew_toolbox.engage import standoff as so
from ew_toolbox.engage.model import Jammer, Radar

RADAR = Radar("A", (0.0, 0.0), erp_dbw=88.0, detect_km=130.0)
JAMMER = Jammer(erp_dbw=33.0)


def test_noise_shrinks_the_reach_and_burn_through_closes_it():
    reach = so.reach_km(RADAR, 5.0)
    assert reach == pytest.approx(215.2, abs=0.2) and so.reach_km(RADAR, 0.05) == pytest.approx(reach * 0.01 ** 0.25)
    assert so.reach_under_noise_km(RADAR, 5.0, -60.0) == pytest.approx(reach, rel=1e-6)
    assert so.reach_under_noise_km(RADAR, 5.0, 12.0) == pytest.approx(reach * (1 + 10 ** 1.2) ** -0.25)
    main = so.noise_over_noise_db(RADAR, JAMMER, 120.0, JAMMER.barrage_hz)
    assert so.noise_over_noise_db(RADAR, JAMMER, 120.0, JAMMER.barrage_hz, 30.0) == pytest.approx(main - 30.0)
    assert so.noise_over_noise_db(RADAR, JAMMER, 240.0, JAMMER.barrage_hz) == pytest.approx(main - 20 * np.log10(2.0))   # noise travels one way
    burn = so.burn_through_km(RADAR, JAMMER, 5.0, JAMMER.barrage_hz)
    assert burn < 5.0                                                     # a kilowatt-class jammer is not seen through until it is almost overhead
    assert burn == pytest.approx(so.reach_under_noise_km(RADAR, 5.0, so.noise_over_noise_db(RADAR, JAMMER, burn, JAMMER.barrage_hz)), rel=1e-6)


def test_bearings_cross_where_the_jammer_is():
    sites, truth = np.array([[-95.0, -110.0], [-10.0, 10.0], [30.0, 50.0]]), np.array([20.0, -150.0])
    brg = np.degrees(np.arctan2(truth[0] - sites[:, 0], truth[1] - sites[:, 1]))
    p, major, minor, lie = so.bearing_fix(sites, brg, 0.5)
    assert np.allclose(p, truth, atol=1e-6) and major > minor > 0 and 0 <= lie < 180
    assert so.bearing_fix(sites, brg, 1.0)[1] == pytest.approx(2 * major, rel=1e-6)          # the ellipse scales with the bearing error
    assert so.bearing_fix(sites[:2], brg[:2], 0.5)[1] > major                              # two bearings fix it less well than three
    rng = np.random.default_rng(1)
    miss = [np.linalg.norm(so.bearing_fix(sites, brg + 0.5 * rng.standard_normal(3), 0.5)[0] - truth) for _ in range(300)]
    assert np.mean(np.array(miss) < major) > 0.9                                           # nearly every fix falls inside the long axis


def test_a_repeater_walks_a_centroid_tracker_off_but_not_a_leading_edge_one():
    out = so.range_gate_pull_off()
    assert out["pulled_m"] == pytest.approx(0.5 * 2.0 * so.G0 * 20.0 ** 2, rel=0.03)         # the gate rides the copy all the way
    assert out["lost_s"] == pytest.approx(22.0 + 2.0, abs=0.2) and np.isnan(out["gate_m"][-1])  # then coasts for two seconds and gives up
    assert np.isnan(out["offset_m"][-1]) and out["offset_m"][0] == 0.0
    lead = so.range_gate_pull_off(leading_edge=True)
    assert lead["worst_m"] < 40.0 and lead["lost_s"] is None                                # the copy is never nearer than the echo
    weak = so.range_gate_pull_off(js_db=-6.0)
    assert abs(weak["pulled_m"]) < 40.0 and weak["lost_s"] is None                          # a copy weaker than the echo cannot capture the gate


def test_a_decoys_repeater():
    lam = so.LIGHT / 3e9
    assert so.repeater_gain_db(5.0, 3e9) == pytest.approx(10 * np.log10(4 * np.pi * 5.0 / lam ** 2)) and 37.5 < so.repeater_gain_db(5.0, 3e9) < 38.5
    assert so.repeater_power_w(5.0, 30.0, 88.0) == pytest.approx(10 ** 8.8 * 5.0 / (4 * np.pi * 30e3 ** 2))
    assert so.repeater_power_w(5.0, 30.0, 88.0) < 1.0


def test_the_stand_off_scene():
    from ew_toolbox.web import STRAIT
    from ew_toolbox.web.stand import standoff

    d = standoff(STRAIT)
    json.dumps(d)
    acts, dt = d["acts"], d["dt"]
    assert 0 < acts["noise"][0] < acts["noise"][1] == acts["walk"][0] < acts["walk"][1] == acts["decoys"][0] < acts["decoys"][1] == d["duration"]
    k = lambda t: int(t / dt)                                                              # noqa: E731
    for r in d["radars"]:
        quiet, loud = r["cover_km"][k(50)], r["cover_km"][k(200)]
        assert quiet == r["reach_km"] == r["cover_km"][k(500)] and loud < 0.6 * quiet       # the dome collapses under noise and comes back
        assert not any(r["seen"][k(acts["noise"][0]):k(acts["noise"][1])])                  # no ship holds the aircraft through its noise
        assert r["burn_km"] < min(r["range_km"])
    assert all(r["seen"][k(50)] for r in d["radars"])                                       # before it, all three do
    fix = d["noise"]["fix"]
    assert fix["miss_km"] < 2 * fix["major_km"] and d["noise"]["two"]["major_km"] > fix["major_km"]
    w = d["walk"]
    assert w["pulled_m"] > 3500 and w["lead_worst_m"] < 40 and abs(w["weak_pulled_m"]) < 40 and len(w["t"]) == len(w["gate_m_t"]) == len(w["offset_m"])
    dec = d["decoys"]
    assert dec["most"] == 4 and len(dec["list"]) == 3 and dec["power_w"] < 1.0 and dec["bare_reach_km"] < 0.4 * d["radars"][0]["reach_km"]
    assert d["aircraft"]["gone_s"] is not None and d["aircraft"]["gone_s"] > acts["decoys"][0]
    assert max(dec["tracks"]["A"][:k(acts["decoys"][0])]) == 1                               # one aircraft until the decoys fly
