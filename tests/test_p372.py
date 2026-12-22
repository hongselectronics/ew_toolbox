"""ITU-R P.372 noise by place, month and time, against VOACAP's own output."""

from datetime import datetime

import numpy as np
import pytest

from ew_toolbox.hf import ccir, p372
from ew_toolbox.hf.noise import external_noise_fa_db

# VOACAP 16.1207W, its bundled test circuit (Tangier to Belgrade, June 1994, SSN 100, CCIR maps, man-made
# noise -145 dBW/Hz at 3 MHz): the 'N DBW' row at the receiver, Belgrade 44.90 N 20.50 E, for these UT hours
# and frequencies.
FREQS = [6.07, 7.20, 9.70, 11.85, 13.70, 15.35, 17.73, 21.65, 25.89]
VOACAP_N_DBW = {
    1: [-149, -152, -158, -161, -163, -164, -166, -169, -171],
    6: [-153, -155, -158, -161, -163, -164, -166, -169, -171],
    12: [-153, -155, -158, -161, -162, -164, -166, -169, -171],
    18: [-149, -151, -155, -159, -161, -163, -166, -169, -171],
    22: [-149, -152, -157, -160, -163, -164, -166, -169, -171],
}


@pytest.mark.parametrize("ut", sorted(VOACAP_N_DBW))
def test_total_noise_matches_voacap(ut):
    mid = ccir.midpoint(35.8, -5.9, 44.9, 20.5)
    fo = ccir.peak(*mid, datetime(1994, 6, 15, ut), 100, maps="ccir").foF2
    n = p372.noise(np.array(FREQS), 44.9, 20.5, 6, (ut + 20.5 / 15.0) % 24.0, environment=145.0, fo_mhz=fo)
    assert n.dbw_hz() == pytest.approx(np.array(VOACAP_N_DBW[ut], dtype=float), abs=0.55)   # VOACAP rounds to 1 dB


def test_night_and_season():
    day = p372.atmospheric_fa_db(5.0, 39.78, -84.08, 7, 12.0)[0]
    night = p372.atmospheric_fa_db(5.0, 39.78, -84.08, 7, 0.0)[0]
    winter_night = p372.atmospheric_fa_db(5.0, 39.78, -84.08, 1, 0.0)[0]
    assert night > day + 10 and night > winter_night + 5
    tropics = p372.atmospheric_fa_db(5.0, -5.0, -60.0, 1, 0.0)[0]          # Amazon, southern summer night
    southern_ocean = p372.atmospheric_fa_db(5.0, -65.0, 130.0, 1, 0.0)[0]
    assert tropics > southern_ocean + 25


def test_local_time_interpolation_is_continuous():
    a = p372.atmospheric_fa_db(7.0, 39.78, -84.08, 12, 3.999)[0]
    b = p372.atmospheric_fa_db(7.0, 39.78, -84.08, 12, 4.001)[0]
    assert a == pytest.approx(b, abs=0.05)


def test_galactic_blocked_below_fof2_and_total_at_least_the_largest_part():
    n = p372.noise(np.array([5.0, 20.0]), 39.78, -84.08, 12, 22.0, "quiet rural", fo_mhz=8.0)
    assert n.galactic[0] == -np.inf and np.isfinite(n.galactic[1])
    assert np.all(n.total >= np.maximum(n.atmospheric, n.man_made) - 0.5)


def test_external_noise_uses_p372_when_given_a_place():
    old = external_noise_fa_db(7.0, 22.0, "rural", 5.0)
    new = external_noise_fa_db(7.0, 22.0, "rural", 5.0, lat_deg=39.78, lon_deg=-84.08, month=12)
    assert new == pytest.approx(p372.noise(7.0, 39.78, -84.08, 12, 22.0, "rural", 5.0).total)
    assert new != old


def test_cli(tmp_path, capsys, monkeypatch):
    from ew_toolbox.cli import main

    monkeypatch.setattr("sys.argv", ["ew-toolbox", "hf-noise", "--freqs", "3.5,14", "--world", str(tmp_path / "n.png")])
    main()
    out = capsys.readouterr().out
    assert "N dBW/Hz" in out and (tmp_path / "n.png").exists()
