"""Stand-ins for the radio drivers' Python modules, for tests and for dry runs with no radio attached.

``ew-toolbox iq-capture --dry-run`` and ``ew-toolbox hw-check --dry-run`` install these in place of ``uhd`` (UHD's
Python API) and ``adi`` (pyadi-iio), then run the real code paths of :mod:`ew_toolbox.iq.sdr` against them: every
call the toolbox makes to the driver is made, and the samples come back through the same buffers. They mimic only
the parts of the two APIs that the toolbox uses, and only what the drivers return, not what a radio does in the
air. A transmitted buffer is played back cyclically into the receiver, as through a cable; with nothing
transmitting, the receiver hears two tones in noise, with a fixed phase step between channels.
"""

from __future__ import annotations

import contextlib
import sys
import time
import types

import numpy as np


def _rx_scene(n: int, pos: int, channels: int, fs: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed + pos)
    t = (pos + np.arange(n)) / fs
    out = np.empty((channels, n), np.complex64)
    for ch in range(channels):
        s = (0.1 * np.exp(2j * np.pi * (0.25 * fs * t + 0.6 * ch))
             + 0.02 * np.exp(2j * np.pi * (-0.15 * fs * t - 1.1 * ch)))
        out[ch] = s + 0.002 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return out


def fake_uhd(state: dict | None = None, product: str = "B205mini", serial: str = "FAKE0001"):
    """A module that answers like ``uhd`` for the calls :class:`ew_toolbox.iq.sdr.UHDRadio` makes. ``state``
    records what was asked of it (``args``, ``calls``, ``subdev``, ``tx``)."""
    state = {} if state is None else state
    uhd = types.ModuleType("uhd")
    uhd.types = types.SimpleNamespace()
    uhd.usrp = types.SimpleNamespace()
    uhd.__fake__ = True
    uhd.get_version_string = lambda: "4.9.0.fake"

    class TuneRequest:
        def __init__(self, f):
            self.f = f

    class TimeSpec:
        def __init__(self, secs=0.0):
            self.secs = float(secs)

        def get_real_secs(self):
            return self.secs

    class Meta:
        def __init__(self):
            self.start_of_burst = self.end_of_burst = self.has_time_spec = False
            self.error_code = 0

        def strerror(self):
            return "fake error"

    class StreamCMD:
        def __init__(self, mode):
            self.mode, self.num_samps, self.stream_now, self.time_spec = mode, 0, False, None

    class StreamArgs:
        def __init__(self, cpu, otw):
            self.cpu, self.otw, self.channels = cpu, otw, []

    class SubdevSpec:
        def __init__(self, text):
            self.text = text

    class TX:
        def send(self, buf, md, timeout):
            state["tx"] = np.asarray(buf[0]).copy()
            state["sends"] = state.get("sends", 0) + 1
            time.sleep(0.001)
            return buf.shape[1]

    class RX:
        def __init__(self, channels):
            self.channels = max(1, len(channels))

        def get_max_num_samps(self):
            return 2000

        def issue_stream_cmd(self, cmd):
            state["want"], state["pos"] = cmd.num_samps, 0
            state["stream_now"], state["time_spec"] = cmd.stream_now, cmd.time_spec

        def recv(self, buf, md, timeout):
            k = min(buf.shape[1], state["want"] - state["pos"])
            if "tx" in state:
                tx = state["tx"]
                idx = (state["pos"] + 1234 + np.arange(k)) % tx.size
                buf[:, :k] = tx[idx] * 0.5
            else:
                buf[:, :k] = _rx_scene(k, state["pos"], self.channels, state.get("rate", 1e6))
            state["pos"] += k
            md.error_code = uhd.types.RXMetadataErrorCode.none
            return k

    class MultiUSRP:
        def __init__(self, args):
            state["args"] = args

        def get_mboard_name(self):
            return product

        def get_usrp_rx_info(self, ch=0):
            return {"mboard_id": product, "mboard_serial": serial}

        def get_time_now(self):
            return TimeSpec(1.0)

        def set_rx_subdev_spec(self, spec, mboard=0):
            state["subdev"] = spec.text

        def set_rx_rate(self, rate, ch=0):
            state["rate"] = rate
            state.setdefault("calls", []).append("set_rx_rate")

        def __getattr__(self, name):
            if name.startswith("set_"):
                return lambda *a: state.setdefault("calls", []).append(name)
            raise AttributeError(name)

        def get_tx_stream(self, a):
            return TX()

        def get_rx_stream(self, a):
            return RX(a.channels)

    uhd.types.TuneRequest = TuneRequest
    uhd.types.TimeSpec = TimeSpec
    uhd.types.TXMetadata = Meta
    uhd.types.RXMetadata = Meta
    uhd.types.StreamCMD = StreamCMD
    uhd.types.StreamMode = types.SimpleNamespace(num_done="num_done")
    uhd.types.RXMetadataErrorCode = types.SimpleNamespace(none=0, overflow=1, timeout=2)
    uhd.usrp.MultiUSRP = MultiUSRP
    uhd.usrp.StreamArgs = StreamArgs
    uhd.usrp.SubdevSpec = SubdevSpec
    uhd.find = lambda args="": [{"type": "b200", "product": product, "serial": serial, "name": "MyB200"}]
    return uhd


def fake_adi(state: dict | None = None):
    """A module that answers like ``adi`` (pyadi-iio) for the calls :class:`ew_toolbox.iq.sdr.PlutoRadio` makes."""
    state = {} if state is None else state
    adi = types.ModuleType("adi")
    adi.__fake__ = True
    adi.__version__ = "0.0.fake"

    class Pluto:
        def __init__(self, uri):
            self.uri = uri
            self._tx = None
            self._pos = 0
            self.tx_hardwaregain_chan0 = None
            self.sample_rate = 1_000_000
            state["pluto"] = self

        def tx(self, x):
            assert self.tx_cyclic_buffer is True
            self._tx = np.asarray(x) / 2 ** 14

        def rx(self):
            n = self.rx_buffer_size
            if self._tx is not None:
                idx = (777 + np.arange(n)) % self._tx.size
                return np.round(self._tx[idx] * 0.4 * 2 ** 11)
            x = _rx_scene(n, self._pos, 1, float(self.sample_rate))[0]
            self._pos += n
            return np.round(x * 2 ** 11)

        def tx_destroy_buffer(self):
            self._tx = None

    adi.Pluto = Pluto
    return adi


def fake_iio(uris=("usb:1.4.5", "ip:192.168.2.1")):
    """A module that answers like ``iio`` (pylibiio) for :func:`ew_toolbox.hw.check`'s scan."""
    iio = types.ModuleType("iio")
    iio.__fake__ = True
    iio.version = (0, 25, "fake")
    iio.scan_contexts = lambda: {u: "0456:b673 (Analog Devices Inc. PlutoSDR (ADALM-PLUTO)), serial=fake" for u in uris}
    return iio


@contextlib.contextmanager
def installed(uhd_product: str = "B205mini"):
    """Put the fake ``uhd``, ``adi`` and ``iio`` in ``sys.modules`` for the duration, restoring what was there."""
    fakes = {"uhd": fake_uhd(product=uhd_product), "adi": fake_adi(), "iio": fake_iio()}
    saved = {k: sys.modules.get(k) for k in fakes}
    sys.modules.update(fakes)
    try:
        yield fakes
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
