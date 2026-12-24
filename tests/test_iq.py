import sys
import types

import numpy as np
import pytest

from ew_toolbox.deinterleave import Emitter, Receiver, Scenario
from ew_toolbox.iq import (
    align,
    detect_pulses,
    load_cf32,
    random_iq_scenario,
    run_pipeline,
    save_cf32,
    simulate_channel,
    synthesize,
)
from ew_toolbox.iq.sdr import RadioSettings, loopback, open_radio

FS = 20e6


def _wave(n=5, seed=3, dur=0.05):
    return synthesize(random_iq_scenario(n, fs=FS, duration_s=dur, seed=seed), FS)


# ---------------------------------------------------------------- waveform

def test_waveform_peak_and_truth():
    w = _wave()
    assert w.iq.dtype == np.complex64
    assert abs(np.abs(w.iq).max() - 0.7) < 1e-3
    assert len(w.truth) > 100 and set(np.unique(w.truth.label)) == set(range(5))
    assert np.all(w.truth.toa + w.truth.pw < w.period_s)


def test_if_outside_band_rejected():
    sc = Scenario([Emitter("A", "constant", [200e-6], 11e6, 1e-6)], Receiver(), 0.01, 0)
    with pytest.raises(ValueError):
        synthesize(sc, FS)


def test_too_many_emitters_for_band_rejected():
    with pytest.raises(ValueError):
        random_iq_scenario(30, fs=FS)


def test_ifs_avoid_dc_and_are_spaced():
    sc = random_iq_scenario(10, fs=FS, seed=7)
    f = np.sort([e.freq_hz for e in sc.emitters])
    assert np.all(np.abs(f) >= 1e6) and np.min(np.diff(f)) > 0.8e6


def test_cf32_roundtrip(tmp_path):
    w = _wave(2)
    save_cf32(tmp_path / "x.cf32", w.iq)
    assert np.array_equal(load_cf32(tmp_path / "x.cf32"), w.iq)


# ---------------------------------------------------------------- detector

def test_single_pulse_measurement():
    sc = Scenario([Emitter("A", "constant", [500e-6], 2.3e6, 4e-6, start_s=100e-6)], Receiver(), 0.002, 0)
    w = synthesize(sc, FS)
    rx = simulate_channel(w.iq, FS, w.iq.size, snr_db=50, seed=1)
    pd, info = detect_pulses(rx, FS)
    assert len(pd) == len(w.truth)
    assert np.max(np.abs(pd.toa - w.truth.toa)) < 100e-9
    assert np.max(np.abs(pd.freq - 2.3e6)) < 20e3
    assert np.max(np.abs(pd.pw - w.truth.pw) / w.truth.pw) < 0.05
    assert info.noise_floor_dbfs == pytest.approx(-50, abs=1.5)


def test_noise_only_has_no_detections():
    rng = np.random.default_rng(0)
    noise = (rng.standard_normal(2_000_000) + 1j * rng.standard_normal(2_000_000)) * 1e-3
    pd, _ = detect_pulses(noise.astype(np.complex64), FS)
    assert len(pd) == 0


def test_busy_band_floor_estimate():
    # many emitters -> pulses occupy a large share of samples; floor must not rise to pulse level
    sc = random_iq_scenario(10, fs=FS, duration_s=0.02, seed=2, pw_range_s=(8e-6, 10e-6), pri_range_s=(100e-6, 200e-6))
    w = synthesize(sc, FS)
    rx = simulate_channel(w.iq, FS, w.iq.size, snr_db=45, seed=1)
    _, info = detect_pulses(rx, FS)
    assert info.noise_floor_dbfs < -40


# ---------------------------------------------------------------- alignment and pipeline

def test_alignment_recovers_latency_and_cfo():
    w = _wave(4, seed=5)
    rx = simulate_channel(w.iq, FS, int(1.3 * w.iq.size), delay_s=0.0211, cfo_hz=-4.2e3, seed=2)
    det, _ = detect_pulses(rx, FS)
    labels, rep = align(det, w.truth, w.period_s, rx.size / FS)
    assert rep.offset_s == pytest.approx((-0.0211) % w.period_s, abs=0.3e-6)
    assert rep.cfo_hz == pytest.approx(-4.2e3, abs=1e3)
    assert rep.pd > 0.9 and rep.false_frac < 0.05


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_end_to_end_simulated_link(seed):
    w = synthesize(random_iq_scenario(6, fs=FS, duration_s=0.1, seed=seed), FS)
    rx = simulate_channel(w.iq, FS, int(1.3 * w.iq.size), snr_db=45, delay_s=0.013, cfo_hz=3e3, gain_db=-6, seed=seed)
    r = run_pipeline(w, rx, FS, "sdif")
    assert r.alignment.pd > 0.85
    assert r.alignment.toa_err_ns_median < 150
    assert r.score.recovery == 1.0 and r.score.pulse_accuracy > 0.95


# ---------------------------------------------------------------- radio plumbing (no hardware)

def test_simulated_radio_loopback():
    w = _wave(4, seed=9)
    radio = open_radio("sim")
    rx = loopback(radio, radio, w.iq, RadioSettings(fs=FS), settle_s=0)
    assert rx.size == int(1.3 * w.iq.size)
    assert run_pipeline(w, rx, FS).score.recovery == 1.0


def _fake_uhd(state):
    """Minimal stand-in for UHD's Python API: TX buffer is played cyclically into RX."""
    uhd = types.ModuleType("uhd")
    uhd.types = types.SimpleNamespace()
    uhd.usrp = types.SimpleNamespace()

    class TuneRequest:
        def __init__(self, f):
            self.f = f

    class Meta:
        def __init__(self):
            self.start_of_burst = self.end_of_burst = self.has_time_spec = False
            self.error_code = 0

        def strerror(self):
            return "err"

    class StreamCMD:
        def __init__(self, mode):
            self.mode, self.num_samps, self.stream_now = mode, 0, False

    class StreamArgs:
        def __init__(self, cpu, otw):
            self.channels = []

    class TX:
        def send(self, buf, md, timeout):
            state["tx"] = buf[0].copy()
            state["sends"] = state.get("sends", 0) + 1
            import time
            time.sleep(0.001)
            return buf.shape[1]

    class RX:
        def get_max_num_samps(self):
            return 2000

        def issue_stream_cmd(self, cmd):
            state["want"], state["pos"] = cmd.num_samps, 0

        def recv(self, buf, md, timeout):
            tx = state["tx"]
            k = min(buf.shape[1], state["want"] - state["pos"])
            idx = (state["pos"] + 1234 + np.arange(k)) % tx.size
            buf[0, :k] = tx[idx] * 0.5
            state["pos"] += k
            md.error_code = uhd.types.RXMetadataErrorCode.none
            return k

    class MultiUSRP:
        def __init__(self, args):
            state["args"] = args

        def get_mboard_name(self):
            return "B205mini"

        def __getattr__(self, name):
            if name.startswith("set_"):
                return lambda *a: state.setdefault("calls", []).append(name)
            raise AttributeError(name)

        def get_tx_stream(self, a):
            return TX()

        def get_rx_stream(self, a):
            return RX()

    uhd.types.TuneRequest = TuneRequest
    uhd.types.TXMetadata = Meta
    uhd.types.RXMetadata = Meta
    uhd.types.StreamCMD = StreamCMD
    uhd.types.StreamMode = types.SimpleNamespace(num_done="num_done")
    uhd.types.RXMetadataErrorCode = types.SimpleNamespace(none=0, overflow=1, timeout=2)
    uhd.usrp.MultiUSRP = MultiUSRP
    uhd.usrp.StreamArgs = StreamArgs
    return uhd


def test_uhd_backend_with_fake_driver(monkeypatch):
    state = {}
    monkeypatch.setitem(sys.modules, "uhd", _fake_uhd(state))
    w = _wave(4, seed=11)
    radio = open_radio("b206mini", uhd_args="serial=TEST123")
    rx = loopback(radio, radio, w.iq, RadioSettings(fs=FS, fc=2.45e9), settle_s=0.05)
    assert state["args"] == "serial=TEST123"
    assert {"set_tx_freq", "set_rx_freq", "set_rx_antenna", "set_tx_gain"} <= set(state["calls"])
    assert rx.size == int(1.3 * w.iq.size) and state["sends"] >= 1
    rx = rx + (np.random.default_rng(0).standard_normal(rx.size) * 1e-3).astype(np.complex64)
    a = run_pipeline(w, rx, FS).alignment  # plumbing check: samples arrive contiguous and intact
    assert a.pd > 0.9 and a.toa_err_ns_median < 100


def test_pluto_backend_with_fake_driver(monkeypatch):
    adi = types.ModuleType("adi")

    class Pluto:
        def __init__(self, uri):
            self.uri = uri
            self._tx = None
            self.tx_hardwaregain_chan0 = None

        def tx(self, x):
            assert self.tx_cyclic_buffer is True
            self._tx = np.asarray(x) / 2 ** 14

        def rx(self):
            idx = (777 + np.arange(self.rx_buffer_size)) % self._tx.size
            return np.round(self._tx[idx] * 0.4 * 2 ** 11)

        def tx_destroy_buffer(self):
            self._tx = None

    adi.Pluto = Pluto
    monkeypatch.setitem(sys.modules, "adi", adi)
    w = _wave(4, seed=12)
    radio = open_radio("pluto", pluto_uri="usb:1.2.5")
    with pytest.raises(ValueError):
        radio.configure_tx(RadioSettings(tx_gain_db=10))  # positive "gain" is invalid on Pluto
    rx = loopback(radio, radio, w.iq, RadioSettings(fs=FS), settle_s=0)
    assert radio.sdr.uri == "usb:1.2.5" and radio.sdr.gain_control_mode_chan0 == "manual"
    rx = rx + (np.random.default_rng(0).standard_normal(rx.size) * 1e-3).astype(np.complex64)
    a = run_pipeline(w, rx, FS).alignment
    assert a.pd > 0.9 and a.toa_err_ns_median < 100


def test_missing_driver_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "uhd", None)       # as on a computer without UHD, even where it is installed
    with pytest.raises(RuntimeError, match="conda install"):
        open_radio("b205mini")


@pytest.mark.parametrize("seed", [5, 10])
def test_stagger_with_equal_pair_sums_is_one_emitter(seed):
    # Regression: 4-position staggers whose pairwise sums are ~equal (e.g.
    # 101.7+130.6 ~ 144.8+87.1 us) used to split into a frame/2 train + a frame train.
    w = synthesize(random_iq_scenario(4, fs=FS, duration_s=0.1, seed=seed), FS)
    rx = simulate_channel(w.iq, FS, int(1.3 * w.iq.size), snr_db=45, delay_s=0.0137, cfo_hz=3e3, gain_db=-6, seed=seed)
    s = run_pipeline(w, rx, FS, "sdif").score
    assert s.recovery == 1.0 and s.n_false == 0 and s.pulse_accuracy > 0.98
