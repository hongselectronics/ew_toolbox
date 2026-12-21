"""Rays through an ionosphere that changes along the path."""

from datetime import datetime

import numpy as np
import pytest

from ew_toolbox.hf import ccir
from ew_toolbox.hf import raytrace2d as r2
from ew_toolbox.hf.raytrace import muf as muf1d
from ew_toolbox.hf.raytrace import trace_fan
from ew_toolbox.hf.skywave import hop_paths

DAYTON, LONDON = (39.78, -84.08), (51.5, -0.1)


@pytest.fixture(scope="module")
def flat():
    p = ccir.peak(*DAYTON, datetime(2026, 12, 21, 18), 70)
    h = np.arange(0.0, 700.0, 1.0)
    return p, r2.Slice.stratified(h, p.plasma_freq_mhz(h))


def test_same_as_the_stratified_tracers_when_nothing_changes(flat):
    p, sl = flat
    el = np.array([1.0, 3.0, 9.0, 15.0, 24.0, 33.0])
    r = r2.trace(sl, 14.0, el, step_km=1.0)
    got = np.array([x[0] for x in r.landings_km])
    assert got == pytest.approx(trace_fan(p.table(), 14.0, el).ground_km[:len(el)], rel=2e-3, nan_ok=True)
    assert got == pytest.approx(hop_paths(p.table(), 14.0, el, dh_km=0.25).ground_km, rel=2e-3)


def test_ground_reflection_repeats_the_hop(flat):
    _, sl = flat
    r = r2.trace(sl, 14.0, [10.0], max_hops=3, step_km=1.0)
    g = np.array(r.landings_km[0])
    assert len(g) == 3 and np.diff(np.r_[0.0, g]) == pytest.approx(np.full(3, g[0]), rel=2e-3)


def test_modes_and_muf_on_a_flat_ionosphere(flat):
    p, sl = flat
    ms = r2.modes(sl, 14.0, 2000.0, max_hops=2)
    assert {m.hops for m in ms} == {1, 2} and all(abs(m.landing_km - 2000.0) < 30 for m in ms)
    assert r2.muf(sl, 1, 3000.0, f_hi=40.0) == pytest.approx(muf1d(p.table(), 3000.0), abs=0.6)


def test_a_dawn_path_shortens_its_hops_toward_the_sunlit_end():
    sl = r2.path_slice(DAYTON, LONDON, datetime(2026, 12, 21, 12), 70)
    fo = [pk.foF2 for pk in sl.peaks]
    assert fo[-1] > 1.8 * fo[0]                                   # dark at Dayton, day at London
    ms = [m for m in r2.modes(sl, 14.0, max_hops=4) if m.hops == 4]
    assert ms
    r = r2.trace(sl, 14.0, [ms[0].elevation_deg], max_hops=4)
    hops = np.diff(np.r_[0.0, r.landings_km[0]])
    assert np.all(np.diff(hops) < 0)                              # each hop shorter than the last
    k = int(np.argmin(np.abs(sl.range_km - 1300.0)))              # under the first reflection
    flat_hop = r2.trace(r2.Slice(np.array([0.0, 1e4]), sl.h_km, np.vstack([sl.fp2[k], sl.fp2[k]])), 14.0,
                        [ms[0].elevation_deg]).landings_km[0][0]
    assert hops[0] < flat_hop                                     # the tilt shortens even the first hop


def test_cli(tmp_path, capsys, monkeypatch):
    from ew_toolbox.cli import main

    monkeypatch.setattr("sys.argv", ["ew-toolbox", "hf-path", "--time", "2026-12-21T12:00", "--out",
                                     str(tmp_path / "p.png")])
    main()
    out = capsys.readouterr().out
    assert "4F" in out and (tmp_path / "p.png").exists()
