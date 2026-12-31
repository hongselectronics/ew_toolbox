import struct
import sys
from pathlib import Path

import numpy as np
import pytest

from ew_toolbox.sources import spyserver as S

DATA = Path(__file__).parent / "data" / "spyserver_directory.json"


def test_wire_format():
    h = S.hello("ew_toolbox")
    assert struct.unpack("<III", h[:12]) == (S.CMD_HELLO, 4 + 10, S.PROTOCOL_VERSION) and h[12:] == b"ew_toolbox"
    assert S.set_setting(S.SET_IQ_FREQUENCY, 7100000) == struct.pack("<IIII", 2, 8, 101, 7100000)
    hd = S.Header(S.PROTOCOL_VERSION, 101, 1, 7, 4096)
    assert S.Header.parse(hd.pack()) == hd and hd.version == "2.0.1700"


@pytest.mark.parametrize("fmt", ["uint8", "int16", "int24", "float32"])
def test_iq_formats_round_trip(fmt):
    rng = np.random.default_rng(0)
    x = (0.5 * (rng.standard_normal(500) + 1j * rng.standard_normal(500)) / 3).astype(np.complex64)
    y = S.decode_iq(fmt, S.encode_iq(fmt, x))
    tol = {"uint8": 1 / 128, "int16": 1e-4, "int24": 1e-6, "float32": 1e-7}[fmt]
    assert len(y) == len(x) and np.max(np.abs(y - x)) <= tol


def test_directory_and_choice():
    rx = S.parse_directory(DATA.read_text())
    assert len(rx) == 3                                  # the offline one is left out
    hf = rx[0]
    assert hf.address == "192.0.2.10:5555" and hf.extra["tunable"] and hf.covers(14.2e6)
    pick = S.choose(rx, 14.2e6, near=(51.0, 4.0))
    assert [r.address for r in pick] == ["192.0.2.10:5555"]     # the full one is skipped
    assert S.can_hear(rx[1], 120e6) and not S.can_hear(rx[1], 450e6)   # not tunable: only near its own frequency


def _tone(f_hz, fs):
    state = {"n": 0}

    def src(n, dec):
        k = state["n"] + np.arange(n)
        state["n"] += n
        return (0.3 * np.exp(2j * np.pi * f_hz / (fs / dec) * k)).astype(np.complex64)
    return src


def test_client_against_a_local_server():
    srv = S.FakeSpyServer(_tone(12000.0, 192000.0), max_sample_rate=192000.0, stages=6)
    try:
        with S.SpyServerClient("127.0.0.1", srv.port, timeout=5) as cl:
            assert cl.device.device == "Airspy HF+" and cl.can_tune
            cap = cl.capture(0.5, freq_hz=7.05e6, rate_hz=100000)
        assert cap.fs == pytest.approx(96000.0) and cap.tuned_hz == 7.05e6
        assert len(cap.x) == int(0.5 * 96000)
        f = np.fft.fftfreq(len(cap.x), 1 / cap.fs)[np.argmax(np.abs(np.fft.fft(cap.x)))]
        assert abs(f - 12000.0) < 10
        assert srv.hello_name == "ew_toolbox"
        assert srv.settings[S.SET_IQ_FREQUENCY] == 7050000 and srv.settings[S.SET_IQ_DECIMATION] == 1
    finally:
        srv.close()


def test_lost_messages_keep_times_and_a_fixed_server_is_not_retuned():
    srv = S.FakeSpyServer(_tone(5000.0, 48000.0), max_sample_rate=48000.0, block=1000, drop_every=5,
                          can_control=False, centre_hz=10e6)
    try:
        with S.SpyServerClient("127.0.0.1", srv.port, timeout=5) as cl:
            assert not cl.can_tune
            fs = cl.tune(14e6, rate_hz=48000)
            lost = sum(n for _, n in cl.stream(1.0))
        assert fs == 48000.0 and cl.freq_hz == 10e6 and S.SET_IQ_FREQUENCY not in srv.settings
        assert 8000 <= lost <= 12000                      # one message in five, a thousand samples each
    finally:
        srv.close()


def test_capture_is_capped():
    srv = S.FakeSpyServer(_tone(1000.0, 48000.0), max_sample_rate=48000.0)
    try:
        with S.SpyServerClient("127.0.0.1", srv.port, timeout=5) as cl:
            with pytest.raises(ValueError, match="shared"):
                cl.capture(120.0)
    finally:
        srv.close()


def test_command_lists_and_demos(monkeypatch, capsys):
    from ew_toolbox import cli
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "spyserver", "--list", "--directory", str(DATA), "--freq-mhz",
                                      "14.2"])
    cli.main()
    assert "192.0.2.10:5555" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "spyserver", "--demo"])
    cli.main()
    assert "named right" in capsys.readouterr().out
