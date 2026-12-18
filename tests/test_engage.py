"""The engagement model: detection, jamming and burn-through, the radars' state machine, the scoring, and learning."""

import numpy as np
import pytest

from ew_toolbox.calculators import jammer_to_signal_ratio_db
from ew_toolbox.engage import (
    Engagement,
    Jammer,
    QAgent,
    Radar,
    Scenario,
    albersheim_snr_db,
    always,
    demo_scenario,
    describe_obs,
    detection_probability,
    evaluate,
    rule_of_thumb,
    test_set,
)
from ew_toolbox.engage.model import BARRAGE, N_OBS, SILENT, SPOT, TRACK, Costs

test_set.__test__ = False                                                # a helper, not a test


def test_detection_curves():
    assert float(albersheim_snr_db(0.9, 1e-6)) == pytest.approx(13.2, abs=0.2)     # the textbook single-pulse figure
    assert float(albersheim_snr_db(0.9, 1e-6, 10)) < float(albersheim_snr_db(0.9, 1e-6)) - 7.0   # integration helps
    for pd in (0.5, 0.9):                                                # North's formula against Albersheim's
        assert float(detection_probability(albersheim_snr_db(pd))) == pytest.approx(pd, abs=0.015)
    assert float(detection_probability(-10.0)) < 1e-4 and float(detection_probability(30.0)) == pytest.approx(1.0)
    steps = np.diff(detection_probability(np.linspace(0, 20, 50)))
    assert np.all(steps[:40] > 0) and np.all(steps >= 0)                 # rises, then is 1 to the last bit near 20 dB


def test_radar_and_jammer_equations():
    r, j = Radar("A", (0.0, 0.0)), Jammer()
    assert float(r.snr_db(30.0, 1.0)) == pytest.approx(13.0) and float(r.snr_db(60.0, 1.0)) == pytest.approx(13.0 - 12.04, abs=0.01)
    assert float(r.snr_db(30.0, 10.0)) == pytest.approx(23.0)
    by_hand = 5.0 - 80.0 + 10 * np.log10(4 * np.pi) + 20 * np.log10(50e3) - 10 * np.log10(5.0)   # ERP_j 4 pi R^2 / (ERP_r sigma)
    assert jammer_to_signal_ratio_db(5.0, 80.0, 5.0, 3e9, 50e3, 50e3) == pytest.approx(by_hand, abs=1e-9)
    assert float(j.js_db(r, 50.0, 5.0, j.spot_hz)) == pytest.approx(by_hand - 10.0, abs=1e-9)       # 1 MHz of 10 MHz
    assert float(j.js_db(r, 50.0, 5.0, 0.5e6)) == pytest.approx(by_hand, abs=1e-9)                 # narrower: all gets in
    assert float(j.js_db(r, 100.0, 5.0, j.spot_hz) - j.js_db(r, 50.0, 5.0, j.spot_hz)) == pytest.approx(6.02, abs=0.01)
    for bw in (j.spot_hz, j.barrage_hz):                                 # at burn-through the echo leads by the reference
        assert float(j.js_db(r, j.burn_through_km(r, 5.0, bw), 5.0, bw)) == pytest.approx(-13.0, abs=1e-6)
    ratio = j.burn_through_km(r, 5.0, j.barrage_hz) / j.burn_through_km(r, 5.0, j.spot_hz)
    assert ratio == pytest.approx(np.sqrt(40.0), rel=1e-6)               # 40 times the bandwidth, in power
    assert j.burn_through_km(r, 5.0, j.spot_hz) == pytest.approx(2.51, abs=0.01)


def one_radar(offset_km: float, **kw) -> Scenario:
    return Scenario([Radar("A", (0.0, offset_km), **kw)], [(-120.0, 0.0), (120.0, 0.0)])


def test_flight_path_and_geometry():
    sc = Scenario([Radar("A", (0.0, 30.0))], [(0.0, 0.0), (30.0, 0.0), (30.0, 40.0)], speed_ms=250.0, alt_m=3000.0)
    assert sc.duration_s == pytest.approx(70e3 / 250.0)
    e, n, hdg = sc.position(np.array([0.0, 60.0, 200.0]))
    assert e.tolist() == pytest.approx([0.0, 15.0, 30.0]) and n.tolist() == pytest.approx([0.0, 0.0, 20.0])
    assert hdg.tolist() == pytest.approx([90.0, 90.0, 0.0])
    rng, brg = sc.geometry(np.array([0.0]))
    assert rng[0, 0] == pytest.approx(np.sqrt(30.0 ** 2 + 3.0 ** 2)) and brg[0, 0] == pytest.approx(180.0)


def test_costs():
    c = Costs()
    assert c.step(0, 0, False) == 0.0 and c.step(0, 0, True) == pytest.approx(0.01)
    assert c.step(2, 3, False) == 2.0                                    # tracked: strobes add nothing
    assert c.step(0, 1, True) == pytest.approx(0.11) and c.step(0, 2, True) == pytest.approx(0.51)


def test_a_silent_aircraft_is_tracked_and_a_distant_one_is_not():
    near = Engagement(one_radar(10.0)).run(always(SILENT), 0)
    assert near.tracked_s > 300.0 and near.total == pytest.approx(near.tracked_s)   # a second tracked costs 1
    track = near.range_km[near.mode[:, 0] == TRACK, 0]
    assert 40.0 < track[0] < 62.0                                        # picked up near the 50 km detection range
    assert track[0] < track.max() < 78.0                                 # and held further out, with the track's 6 dB
    far = Engagement(one_radar(80.0)).run(always(SILENT), 0)
    assert far.tracked_s == 0.0 and far.total == 0.0


def test_jamming_holds_the_radar_off_down_to_burn_through():
    eng = Engagement(one_radar(10.0))
    spot = eng.run(always(SPOT), 0)
    assert spot.tracked_s == 0.0                                         # 10 km is outside the 2.5 km burn-through
    assert spot.strobe.any() and spot.total == pytest.approx(0.11 * spot.strobe.sum() * 2 + 0.01 * (~spot.strobe[:, 0]).sum() * 2)
    barrage = eng.run(always(BARRAGE), 0)
    inside = barrage.range_km[barrage.mode[:, 0] == TRACK, 0]
    assert 10.0 < inside[0] < 15.9 * 1.6 and inside.max() < 45.0         # picked up near the 15.9 km burn-through,
    assert barrage.tracked_s < 0.6 * Engagement(one_radar(10.0)).run(always(SILENT), 0).tracked_s   # held a while after
    weak = Scenario([Radar("A", (0.0, 5.0))], [(-120.0, 0.0), (120.0, 0.0)], jammer=Jammer(erp_dbw=-10.0))
    burn = weak.jammer.burn_through_km(weak.radars[0], weak.rcs_m2, weak.jammer.spot_hz)
    assert burn == pytest.approx(2.51 * 10 ** (15 / 20), rel=0.01)       # 15 dB less jammer: 5.6 times the range
    held = Engagement(weak).run(always(SPOT), 0)
    got = held.range_km[held.mode[:, 0] == TRACK, 0]
    assert got.size > 5 and got[0] < 1.6 * burn and got.max() < 3.0 * burn
    assert np.array_equal(eng.run(always(BARRAGE), 3).mode, eng.run(always(BARRAGE), 3).mode)   # seeded


def test_two_strobes_cost_more_than_one():
    radars = [Radar("A", (0.0, 25.0)), Radar("B", (0.0, -25.0), phase=0.5)]
    eng = Engagement(Scenario(radars, [(-100.0, 0.0), (100.0, 0.0)]))
    barrage, spot = eng.run(always(BARRAGE), 0), eng.run(always(SPOT), 0)
    both = (barrage.strobe.sum(1) == 2) & (barrage.mode.sum(1) == 0)
    assert both.sum() > 20 and barrage.cost[both] == pytest.approx(2 * 0.51)
    assert (spot.strobe.sum(1) == 2).mean() < 0.2                        # spot noise shows up at one radar at a time
    assert set(np.unique(spot.target)) <= {0, 1} and (spot.target >= 0).all()


def test_what_the_warning_receiver_reports():
    assert N_OBS == 27 and len({describe_obs(i) for i in range(N_OBS)}) == 27
    assert describe_obs(0).startswith("no radar tracking; in range of no searching radars")
    assert describe_obs(26) == ("two or more radars tracking; in range of two or more searching radars; "
                                "nearest threat beyond burn-through")
    eng = Engagement(one_radar(10.0))
    h = eng.run(always(SILENT), 0)
    assert h.obs[0] == 2                                                 # nothing in range yet, far beyond burn-through
    k = int(np.argmax(h.mode[:, 0] == TRACK)) + 1
    assert h.obs[k] // 9 == 1 and (h.obs[k] // 3) % 3 == 0               # one radar tracking, none left searching


def test_learning_beats_the_fixed_policies():
    scenarios = test_set(8, seed=5)
    fixed = {name: evaluate(p, scenarios) for name, p in (("silent", always(SILENT)), ("barrage", always(BARRAGE)),
                                                          ("spot", always(SPOT)), ("rule", rule_of_thumb))}
    assert fixed["silent"] > 2 * fixed["barrage"] and fixed["rule"] > min(fixed["barrage"], fixed["spot"])
    agent = QAgent(seed=1)
    curve = agent.train(120)
    learned = evaluate(agent.policy, scenarios)
    assert learned < 0.6 * min(fixed.values())
    assert curve[-30:].mean() < 0.7 * curve[:30].mean()                  # it got better as it went
    assert agent.policy(2) == SILENT                                     # out of everyone's range: keep quiet
    assert any("-> spot" in line for line in agent.table_lines()) and any("-> barrage" in line for line in agent.table_lines())
    again = QAgent(seed=1)
    again.train(120)
    assert np.array_equal(again.q, agent.q)


def test_recording_and_command(tmp_path, monkeypatch, capsys):
    import sys

    from ew_toolbox.cli import main
    from ew_toolbox.tacview import read_acmi
    from ew_toolbox.tacview.scenes import record_engagement

    eng = Engagement(demo_scenario())
    hist = eng.run(always(SILENT), 0)
    p = read_acmi(record_engagement(eng, hist, step_s=1.0).text())
    plane = p.named("ACFT").position()
    assert plane[-1, 0] == pytest.approx(hist.t[-1], abs=2.0) and plane[0, 3] == pytest.approx(4600.0)   # 3 km above 1600 m
    locks = [e for e in p.events if e[3] == "tracking"]
    assert len(locks) >= 3 and {p.objects[e[2][0]].props["Name"] for e in locks} == {"Radar A", "Radar B", "Radar C"}
    radar = p.named("Radar B")
    assert radar.props["LockedTargetMode"] in ("0", "1") and float(radar.props["RadarRange"]) == pytest.approx(49.7e3, rel=0.02)
    out, acmi = tmp_path / "e.png", tmp_path / "e.acmi"
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "engage-demo", "--episodes", "40", "--out", str(out), "--acmi", str(acmi)])
    main()
    text = capsys.readouterr().out
    assert "always barrage" in text and "what it learned" in text and out.stat().st_size > 30_000
    assert read_acmi(acmi).named("ACFT").props["Label"].startswith("jammer: ")
