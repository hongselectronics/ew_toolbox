"""Hardware bring-up: hw-check, receive-only capture to SigMF, two-channel B210 capture, and the stand-in drivers."""

import json
import sys

import numpy as np
import pytest

from ew_toolbox import hw, recordings
from ew_toolbox.iq import capture as capmod
from ew_toolbox.iq import fakes
from ew_toolbox.iq.sdr import RadioSettings, open_radio


def test_fakes_restore_modules():
    before = {k: sys.modules.get(k) for k in ("uhd", "adi", "iio")}
    with fakes.installed():
        assert sys.modules["uhd"].__fake__ and sys.modules["adi"].__fake__
    assert {k: sys.modules.get(k) for k in before} == before


def test_b210_two_channel_capture_is_coherent():
    state = {}
    uhd = fakes.fake_uhd(state, product="B210")
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "uhd", uhd)
        r = open_radio("b210", uhd_args="serial=ABC", rx_channels=2)
        r.configure_rx(RadioSettings(fs=2e6, fc=433.92e6, rx_gain_db=20))
        x = r.capture_rx(30000)
    assert state["subdev"] == "A:A A:B" and state["args"] == "serial=ABC"
    assert state["stream_now"] is False and state["time_spec"].get_real_secs() == pytest.approx(1.05)
    assert x.shape == (2, 30000) and state["calls"].count("set_rx_freq") == 2
    cap = capmod.Capture(x, 2e6, 433.92e6, r.describe(), 20.0)
    mag, deg = cap.coherence()
    assert mag > 0.999 and deg == pytest.approx(-144.0, abs=1.0)       # the stand-in's 0.6-cycle step
    assert cap.peaks(1)[0][0] == pytest.approx(0.5e6, abs=2e6 / 4096)


def test_channel_count_checks():
    with fakes.installed():
        with pytest.raises(ValueError, match="B210"):
            open_radio("b205mini", rx_channels=2)
        with pytest.raises(ValueError, match="one receive channel"):
            open_radio("pluto", rx_channels=2)


def test_capture_writes_sigmf_with_metadata(tmp_path):
    with fakes.installed("B205mini"):
        cap = capmod.capture("b205mini", fc=1090e6, fs=2e6, gain_db=25, seconds=0.05, out=str(tmp_path / "c"))
    meta = json.loads((tmp_path / "c.sigmf-meta").read_text())
    g = meta["global"]
    assert "B205mini" in g["core:hw"] and g["ew_toolbox:gain_db"] == 25.0 and g["core:datatype"] == "ci16_le"
    assert meta["captures"][0]["core:frequency"] == 1090e6 and meta["captures"][0]["core:datetime"].endswith("Z")
    rec = recordings.read(tmp_path / "c.sigmf-meta")
    assert rec.x.shape == cap.x.shape and np.max(np.abs(rec.x - cap.x)) < 1e-4
    assert (tmp_path / "c.png").exists()
    text = "\n".join(cap.lines())
    assert "1090.5000 MHz" in text and "WARNING" not in text


def test_capture_warnings():
    x = np.ones((1, 10000), np.complex64)
    assert any("clipping" in s for s in capmod.Capture(x, 1e6, 1e8, "t", 0).lines())
    assert any("very low level" in s for s in capmod.Capture(x * 1e-5, 1e6, 1e8, "t", 0).lines())
    assert any("overflows" in s for s in capmod.Capture(x * 0.1, 1e6, 1e8, "t", 0, overflows=3).lines())


def test_hw_check_with_and_without_drivers(monkeypatch):
    with fakes.installed("B210"):
        checks = hw.check(probe=True)
    names = {c.name for c in checks if c.status == hw.OK}
    assert {"UHD Python API", "USRP found", "Pluto found", "SigMF write and read", "listen"} <= names
    assert not [c for c in checks if c.status == hw.FIX]
    listens = [c.detail for c in checks if c.name == "listen"]
    assert any("2 x 20000" in d for d in listens) and len(listens) == 2      # the B210 both ways, one Pluto
    with monkeypatch.context() as m:                    # as on a computer without UHD, even where it is installed
        m.setitem(sys.modules, "uhd", None)
        bare = hw.check()
    fix = [c for c in bare if c.status == hw.FIX and c.name.startswith("UHD Python API")]
    assert fix and "conda install" in fix[0].fix
    assert "to fix" in hw.report([hw.Check(hw.FIX, "x", "y", "do this\nthen that")])


def test_cli_dry_runs_and_sigmf_replay(monkeypatch, tmp_path, capsys):
    import matplotlib
    matplotlib.use("Agg")
    from ew_toolbox import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["ew-toolbox", "hw-check", "--dry-run"])
    cli.main()
    assert "all good" in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ["ew-toolbox", "iq-capture", "--device", "b210", "--channels", "2",
                                     "--seconds", "0.05", "--dry-run", "--out", "b210"])
    cli.main()
    assert "coherent to 1.000" in capsys.readouterr().out and (tmp_path / "b210.sigmf-meta").exists()
    monkeypatch.setattr("sys.argv", ["ew-toolbox", "iq-loopback", "--tx-device", "sim", "--out-prefix", "lb"])
    cli.main()
    capsys.readouterr()
    monkeypatch.setattr("sys.argv", ["ew-toolbox", "iq-process", "--capture", "lb.sigmf-meta"])
    cli.main()
    assert "recovery 1.00" in capsys.readouterr().out
