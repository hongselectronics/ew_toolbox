"""Aircraft in formation: what a radar counts, where a tracker points, and a homing missile against a pair."""

import json

import numpy as np
import pytest

from ew_toolbox.engage import formation as fm
from ew_toolbox.web.formation import formation

ABREAST = lambda spacing: np.c_[np.zeros(4), (np.arange(4) - 1.5) * spacing]    # noqa: E731
TRAIL = lambda spacing: np.c_[(np.arange(4) - 1.5) * spacing, np.zeros(4)]      # noqa: E731


def test_a_radar_counts_cells_not_aircraft():
    depth, width = fm.cell(150.0, 1e6, 1.5)
    assert depth == pytest.approx(149.9, abs=0.05) and width == pytest.approx(150e3 * np.radians(1.5))      # c/2B deep, range times beamwidth wide
    assert fm.count(ABREAST(60.0), 150.0, 1e6, 1.5) == 1 and fm.count(ABREAST(60.0), 2.5, 1e6, 1.5) == 1    # close abreast: one target almost to the end
    assert fm.count(ABREAST(60.0), 2.0, 1e6, 1.5) == 4 and fm.split_km(60.0, 1.5) == pytest.approx(2.29, abs=0.01)
    assert fm.count(TRAIL(300.0), 150.0, 1e6, 1.5) == 4 and fm.count(TRAIL(100.0), 150.0, 1e6, 1.5) == 1    # in trail the range cell tells them apart, if they are a cell apart
    assert [fm.count(ABREAST(2500.0), r, 1e6, 1.5) for r in (150.0, 100.0, 90.0, 20.0)] == [1, 1, 4, 4]     # spread abreast: one until the beam is narrower than the gaps
    assert fm.groups([[0, -4000], [0, -3900], [0, 3900], [0, 4000]], 100.0, 1e6, 1.5) == [[0, 1], [2, 3]]    # two pairs, a beam apart
    assert fm.groups([[0, 0], [0, 2000], [0, 4000]], 100.0, 1e6, 1.5) == [[0, 1, 2]]                          # a chain is one target


def test_a_tracker_points_at_the_phasor_weighted_middle():
    assert fm.apparent([-40.0, 40.0], [1.0, 1.0], [0.0, 2.0]) == pytest.approx(0.0, abs=1e-9)                # equal echoes: the middle, whatever the phase
    assert fm.apparent([-40.0, 40.0], [1.0, 0.0], [0.3, 1.0]) == pytest.approx(-40.0)                        # one echo: where it is
    a, phi, x1, x2 = 0.8, 2.5, -40.0, 40.0                                                                    # the two-target glint formula of the textbooks
    assert fm.apparent([x1, x2], [1.0, a], [0.0, phi]) == pytest.approx((x1 + a * a * x2 + a * (x1 + x2) * np.cos(phi)) / (1 + a * a + 2 * a * np.cos(phi)))
    assert fm.apparent([x1, x2], [1.0, a], [0.0, np.pi]) == pytest.approx(-360.0)                             # in antiphase it points far outside the pair
    rng = np.random.default_rng(0)
    wander = np.array([fm.apparent([x1, x2], rng.rayleigh(1.0, 2), rng.uniform(0, 2 * np.pi, 2)) for _ in range(4000)])
    assert abs(np.median(wander)) < 3.0 and np.mean(np.abs(wander) > 40.0) > 0.2                              # centred between them, and often outside them


def test_a_homing_missile_against_a_pair():
    close = [fm.intercept(20.0, seed=i) for i in range(24)]                                                           # 20 m apart: one warhead reaches both, nearly always
    assert all(f["kill"] for f in close) and np.mean([max(f["misses_m"]) <= 15.0 for f in close]) > 0.75 and close[0]["split_km"] == pytest.approx(0.143, abs=0.001)
    apart = fm.intercept(300.0, seed=0)
    assert apart["kill"] and apart["miss_m"] < 2.0 and apart["chose"] in (0, 1) and apart["misses_m"][1 - apart["chose"]] > 290    # told apart 2.1 km out: it has the time
    assert apart["split_km"] == pytest.approx(300.0 / np.radians(8.0) / 1e3, abs=1e-3) and apart == fm.intercept(300.0, seed=0)
    steady = fm.intercept(80.0, steady=True, seed=0)                                                                # two equal, steady echoes: it flies up the middle,
    assert steady["passed"] == "between" and not steady["kill"] and 15.0 < steady["miss_m"] < 40.0                  # turns 0.6 s out, and passes between
    assert max(np.abs(steady["across_m"])[np.array(steady["range_km"]) > steady["split_km"]]) < 0.5
    curve = fm.spacing_curve([20.0, 80.0, 300.0], seeds=24)
    assert curve["kill"][0] == curve["kill"][2] == 1.0 and curve["kill"][1] < 0.5 and curve["median_m"][1] > 15.0 > curve["median_m"][2]
    slow, fast = fm.intercept(400.0, blink_s=8.0), fm.intercept(400.0, blink_s=1.0)
    assert slow["kill"] and slow["miss_m"] < 2.0 and not fast["kill"] and fast["miss_m"] > 100.0 and max(np.abs(fast["across_m"])) < 200.0   # it never reaches either
    assert 2.5 < fm.cross_s(400.0) < 4.0
    blink = fm.blink_curve([8.0, 1.0], 400.0, seeds=24)
    assert blink["kill"][0] > 0.6 and blink["kill"][1] == 0.0 and blink["median_m"][1] > 100.0


def test_the_formation_scene_for_the_page():
    d = formation(None, seeds=24)
    assert json.loads(json.dumps(d))["id"] == "formation" and d["duration"] == pytest.approx(d["flights"][-1]["to"] + 2.7, abs=0.11)
    tight, trail, spread = d["approach"]["shapes"]
    assert set(tight["count"]) == {1} and set(trail["count"]) == {4} and spread["count"][0] == 1 and spread["count"][-1] == 4
    assert spread["apart_km"] == pytest.approx(95.5, abs=0.1) and len(spread["count"]) == len(d["approach"]["range_km"]) == len(d["approach"]["width_m"])
    by = {f["key"]: f for f in d["flights"]}
    assert list(by) == ["both", "between", "apart", "quiet", "slow", "fast"] and all(b["from"] > a["to"] for a, b in zip(d["flights"], d["flights"][1:]))
    assert by["both"]["both_of"][1] == 24 and by["both"]["both_of"][0] > 18
    assert max(by["both"]["misses_m"]) <= 15.0 and by["between"]["passed"] == "between" and not by["between"]["kill"] and by["apart"]["kill"]
    assert by["quiet"]["kill"] and by["slow"]["kill"] and not by["fast"]["kill"] and by["fast"]["blink_s"] == 1.0
    assert d["band_m"][0] <= 60.0 and d["band_m"][1] >= 100.0 and by["between"]["spacing_m"] in d["curve"]["spacing_m"]     # the spacings a pair lives through
    assert len(by["between"]["t"]) == len(by["between"]["across_m"]) == len(by["between"]["aim_m"]) and by["between"]["range_km"][0] == 12.0
