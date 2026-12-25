"""Sources: KiwiSDR WAV files with GNSS time stamps, the public list, receiver choice and the recorder command."""

import math
import struct

import numpy as np
import pytest

from ew_toolbox.sources import kiwi
from ew_toolbox.sources.base import Capture, Receiver


def test_kiwi_wav_round_trip_and_true_rate(tmp_path):
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(12000 * 5) + 1j * rng.standard_normal(12000 * 5)).astype(np.complex64) * 0.2
    fs_true = 12000 * (1 + 7e-6)                     # this receiver's oscillator runs 7 ppm fast
    p = kiwi.write_kiwi_wav(tmp_path / "20261225T120000Z_6337000_iq.wav", x, 12000, t0_s=345600.25,
                            fs_true=fs_true, jitter_s=2e-6)
    assert kiwi.is_kiwi_wav(p)
    cap = kiwi.read_kiwi_wav(p)
    assert cap.tuned_hz == 6337000.0 and cap.fs == 12000.0 and len(cap.x) == len(x)
    assert np.allclose(cap.x / np.abs(cap.x).max(), x / np.abs(x).max(), atol=2e-4)
    assert cap.fs_measured == pytest.approx(fs_true, rel=2e-8)
    assert cap.t0_s == pytest.approx(345600.25, abs=1e-6) and cap.timing_rms_s < 5e-6
    assert cap.time_of(12000) == pytest.approx(345600.25 + 12000 / fs_true, abs=1e-6)


def test_kiwi_wav_layout(tmp_path):
    """The layout the module expects: fmt, then a 10-byte kiwi chunk before each data chunk."""
    p = kiwi.write_kiwi_wav(tmp_path / "a.wav", np.ones(1024, np.complex64), 12000, t0_s=10.5, block=512)
    raw = p.read_bytes()
    assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE" and raw[12:16] == b"fmt "
    i = raw.index(b"kiwi")
    size, flag, pad, sec, nsec = struct.unpack("<IBBII", raw[i + 4:i + 18])
    assert size == 10 and (sec, nsec) == (10, 500_000_000) and raw[i + 18:i + 22] == b"data"
    assert raw.count(b"kiwi") == 2


def test_week_rollover_and_stale_stamp(tmp_path):
    x = np.ones(12000 * 3, np.complex64)
    p = kiwi.write_kiwi_wav(tmp_path / "b.wav", x, 12000, t0_s=604799.0)
    cap = kiwi.read_kiwi_wav(p)
    assert cap.fs_measured == pytest.approx(12000, rel=1e-8) and cap.t0_s == pytest.approx(604799.0, abs=1e-6)
    raw = bytearray(p.read_bytes())                  # one block's stamp a second off: dropped from the fit
    i = raw.index(b"kiwi", raw.index(b"kiwi", raw.index(b"kiwi") + 1) + 1)
    sec = struct.unpack("<I", raw[i + 10:i + 14])[0]
    raw[i + 10:i + 14] = struct.pack("<I", sec + 1)
    (tmp_path / "c.wav").write_bytes(bytes(raw))
    cap = kiwi.read_kiwi_wav(tmp_path / "c.wav")
    assert cap.fs_measured == pytest.approx(12000, rel=1e-7)


LISTING = """
<div class='cl-entry'><!-- name=Test receiver &amp; antenna, Isere --><!-- url=http://kiwi.example.org:8073 -->
<!-- gps=(45.20, 5.70) --><!-- users=1 --><!-- users_max=4 --><!-- bands=0-30000000 --><!-- antenna=loop -->
<!-- sdr_hw=KiwiSDR v1.700 GPS --><!-- fixes_hour=120 --></div>
<div class='cl-entry'><!-- name=Full one --><!-- url=http://full.example.org --><!-- gps=(53.0, 6.6) -->
<!-- users=4 --><!-- users_max=4 --><!-- bands=0-30000000 --><!-- fixes_hour=80 --></div>
<div class='cl-entry'><!-- name=Low band only --><!-- url=http://low.example.org:8074 --><!-- gps=(59.3, 18.0) -->
<!-- users=0 --><!-- users_max=8 --><!-- bands=0-10000000 --><!-- fixes_hour=3 --></div>
<div class='cl-entry'><!-- name=No position --><!-- url=http://nopos.example.org:8073 --><!-- users=0 --></div>
"""


def test_public_list_and_choice():
    rx = kiwi.parse_public_list(LISTING)
    assert [r.name for r in rx] == ["Test receiver & antenna, Isere", "Full one", "Low band only", "No position"]
    a = rx[0]
    assert (a.host, a.port, a.lat, a.lon, a.users, a.users_max, a.gps) == ("kiwi.example.org", 8073, 45.2, 5.7, 1, 4, True)
    assert rx[1].port == 8073 and not rx[1].free and rx[2].mhz == (0.0, 10.0)
    assert math.isnan(rx[3].lat)
    pick = kiwi.choose(rx, 6.337e6, near=(50.0, 10.0))
    assert [r.name for r in pick] == ["Test receiver & antenna, Isere", "Low band only"]
    assert [r.name for r in kiwi.choose(rx, 14e6)] == ["Test receiver & antenna, Isere"]   # 14 MHz: out of the third's band


def test_receiver_by_hand_and_recorder_command(tmp_path, monkeypatch):
    r = kiwi.receiver_from("kiwi.example.org:8074,45.2,5.7,Isere test")
    assert (r.host, r.port, r.lat, r.lon, r.name) == ("kiwi.example.org", 8074, 45.2, 5.7, "Isere test")
    (tmp_path / "kiwirecorder.py").write_text("# stand-in\n")
    monkeypatch.setenv("EW_TOOLBOX_KIWICLIENT", str(tmp_path))
    two = [r, kiwi.receiver_from("other.example.org")]
    cmd = kiwi.record(two, 6337e3, 30, outdir=tmp_path / "out", dry_run=True)
    joined = " ".join(cmd)
    for part in ("--server-host=kiwi.example.org,other.example.org", "--server-port=8074,8073", "--freq=6337.000",
                 "--modulation=iq", "--kiwi-wav", "--user=ew_toolbox", "--tlimit=30", "--station=Isere"):
        assert part in joined
    with pytest.raises(ValueError, match="shared"):
        kiwi.record(two, 6337e3, 600, dry_run=True)
    full = Receiver("full", "f.example.org", 8073, users=4, users_max=4)
    with pytest.raises(RuntimeError, match="full"):
        kiwi.record([full], 6337e3, 10, dry_run=True)


def test_capture_to_sigmf(tmp_path):
    from ew_toolbox import recordings
    cap = Capture(np.ones(100, np.complex64), 12000.0, 6.337e6, Receiver("Isere", lat=45.2, lon=5.7),
                  t0_s=100.5, fs_measured=12000.1, timing_rms_s=1e-6)
    data, meta = cap.write_sigmf(tmp_path / "cap")
    rec = recordings.read(meta)
    assert rec.center_freq == 6.337e6 and rec.x.shape == (1, 100)
    import json
    g = json.loads(meta.read_text())["global"]
    assert g["core:geolocation"]["coordinates"] == [5.7, 45.2] and g["ew_toolbox:gnss_t0_s"] == 100.5
