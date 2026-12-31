import sys

import numpy as np

from ew_toolbox.modclass import vdsl as V


def test_band_plan_and_amateur_bands():
    assert V.band_of(1e6).startswith("DS1") and V.band_of(10e6).startswith("US2") and V.band_of(15e6).startswith("DS3")
    assert V.in_amateur(7.1e6) and not V.in_amateur(6.9e6)


def test_finds_vdsl2_tones_and_the_notch():
    x, fs, truth = V.make(7.1e6, rng=1)
    r = V.check(x, fs, 7.1e6)
    assert r["found"] and r["profile"] == "8a to 17a"
    on = set(r["tone_index"][r["active"]])
    assert on == set(truth["tones"])
    assert (7.0e6, 7.3e6) in r["notched_bands"]
    assert r["bands"]["DS2 (downstream)"][0] > 0


def test_works_without_the_centre_frequency():
    x, fs, truth = V.make(14.0e6, rng=2)
    r = V.check(x, fs)
    assert r["found"] and r["n_active"] >= len(truth["tones"]) - 3


def test_noise_and_other_ofdm_are_not_vdsl2():
    rng = np.random.default_rng(3)
    z = rng.standard_normal(125000) + 1j * rng.standard_normal(125000)
    assert not V.check(z, 500250.0)["found"]
    from ew_toolbox.modclass import signals as S
    y, fs, _ = S.ofdm(carriers=200, spacing_hz=8000.0, guard=0.25, seconds=0.2, rng=rng)    # OFDM, other grid
    assert not V.check(y, fs)["found"]


def test_sideband_check():
    from ew_toolbox.modclass import modes as M
    x, fs, _ = M.make("ft8", 15, np.random.default_rng(4))
    assert V.sideband(x, fs)["verdict"] == "as received"
    assert V.sideband(np.conj(x), fs)["verdict"].startswith("inverted")


def test_command(tmp_path, monkeypatch, capsys):
    from ew_toolbox import cli
    out = tmp_path / "v.png"
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "vdsl-check", "--out", str(out)])
    cli.main()
    text = capsys.readouterr().out
    assert out.exists() and "7-7.3 MHz" in text and "inverted" in text
