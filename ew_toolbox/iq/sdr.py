"""Cabled-loopback playback and capture on small SDRs.

Supported radios
----------------
* **USRP B205mini-i / B206mini-i** (and other B2xx) through UHD's Python API
  (``import uhd``). Both are 1x1 full duplex: TX on the ``TX/RX`` port,
  RX on ``RX2``. The B206mini-i needs UHD 4.9 or newer.
* **USRP B210** through UHD as well, with ``rx_channels=2``: both receivers share one AD9361 and one local
  oscillator, so their samples are coherent (direction finding), with a phase offset that changes at each tune
  and has to be calibrated (:func:`ew_toolbox.df.estimate.calibrate`).
* **ADALM-Pluto** through pyadi-iio (``import adi``). 1x1 full duplex.

:meth:`UHDRadio.capture_rx` and :meth:`PlutoRadio.capture` also receive on their own, with no transmitter:
``ew-toolbox iq-capture``. A receive-only capture may use an antenna, but keep any input under -15 dBm.

The TX side plays the waveform **cyclically**. The RX side captures a block
of samples once the transmitter has settled. TX and RX may be the same radio
or two different radios (for example Pluto TX into B205mini-i RX).

**Safety: cable only.** Connect TX to RX through an SMA cable and **at least
30 dB of fixed attenuation**, with no antennas attached. Ettus's B2xx manual
says never to apply more than -15 dBm to any RF input and to always use at
least 30 dB of attenuation in loopback; the same margin protects the Pluto's
AD9363. These radios can output roughly +5 to +10 dBm at full gain, and
anything connected to an antenna would radiate. The default gains (UHD TX 50
dB, Pluto TX -30 dB) with a 30 dB pad put roughly -50 to -60 dBm at the
receiver.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np

UHD_KINDS = ("b205mini", "b206mini", "b210", "uhd")
DEVICE_KINDS = (*UHD_KINDS, "pluto", "sim")


@dataclass
class RadioSettings:
    fs: float = 20e6
    fc: float = 2.45e9
    tx_gain_db: float | None = None  # UHD: 0..~89 dB gain. Pluto: 0..-89 dB (attenuation, <= 0)
    rx_gain_db: float | None = None
    bandwidth: float | None = None  # analog filter bandwidth; default = fs


def _need(module: str, hint: str):
    try:
        return __import__(module)
    except ImportError as exc:  # pragma: no cover - depends on host
        raise RuntimeError(f"Python module '{module}' is not installed. {hint}") from exc


# ---------------------------------------------------------------------------
# UHD (USRP B205mini-i, B206mini-i, other B2xx)
# ---------------------------------------------------------------------------

class UHDRadio:
    """One UHD device used for TX, RX or both."""

    DEFAULT_TX_GAIN = 50.0
    DEFAULT_RX_GAIN = 30.0

    def __init__(self, args: str = "type=b200", tx_antenna: str = "TX/RX", rx_antenna: str = "RX2",
                 rx_channels: int = 1):
        uhd = _need("uhd", 'Install UHD with: conda install -c conda-forge "uhd>=4.9"  (then run uhd_images_downloader)')
        self.uhd = uhd
        self.usrp = uhd.usrp.MultiUSRP(args)
        self.args = args
        self.tx_antenna, self.rx_antenna = tx_antenna, rx_antenna
        self.rx_channels = int(rx_channels)
        if self.rx_channels == 2:              # B210: both receivers of side A
            self.usrp.set_rx_subdev_spec(uhd.usrp.SubdevSpec("A:A A:B"), 0)
        elif self.rx_channels != 1:
            raise ValueError("rx_channels is 1, or 2 on a B210")
        self._tx_thread: threading.Thread | None = None
        self._tx_stop = threading.Event()
        self.tx_underflows = 0
        self.rx_overflows = 0

    def describe(self) -> str:
        try:
            name = self.usrp.get_mboard_name()
        except Exception:  # pragma: no cover
            name = ""
        try:
            serial = dict(self.usrp.get_usrp_rx_info(0)).get("mboard_serial", "")
        except Exception:  # pragma: no cover
            serial = ""
        return f"UHD {name}{' serial ' + serial if serial else ''} ({self.args})".replace("UHD  ", "UHD ")

    def configure_tx(self, s: RadioSettings) -> None:
        u, ch = self.usrp, 0
        u.set_tx_rate(s.fs, ch)
        u.set_tx_freq(self.uhd.types.TuneRequest(s.fc), ch)
        u.set_tx_gain(self.DEFAULT_TX_GAIN if s.tx_gain_db is None else s.tx_gain_db, ch)
        u.set_tx_bandwidth(s.bandwidth or s.fs, ch)
        u.set_tx_antenna(self.tx_antenna, ch)

    def configure_rx(self, s: RadioSettings) -> None:
        u = self.usrp
        for ch in range(self.rx_channels):
            u.set_rx_rate(s.fs, ch)
            u.set_rx_freq(self.uhd.types.TuneRequest(s.fc), ch)
            u.set_rx_gain(self.DEFAULT_RX_GAIN if s.rx_gain_db is None else s.rx_gain_db, ch)
            u.set_rx_bandwidth(s.bandwidth or s.fs, ch)
            u.set_rx_antenna(self.rx_antenna, ch)

    def start_tx(self, iq: np.ndarray) -> None:
        uhd = self.uhd
        st_args = uhd.usrp.StreamArgs("fc32", "sc16")
        st_args.channels = [0]
        streamer = self.usrp.get_tx_stream(st_args)
        buf = np.ascontiguousarray(np.asarray(iq, dtype=np.complex64).reshape(1, -1))
        self._tx_stop.clear()

        def run():
            md = uhd.types.TXMetadata()
            md.start_of_burst = True
            md.end_of_burst = False
            md.has_time_spec = False
            while not self._tx_stop.is_set():
                streamer.send(buf, md, 1.0)
                md.start_of_burst = False
            md.end_of_burst = True
            streamer.send(np.zeros((1, 1), dtype=np.complex64), md, 1.0)

        self._tx_thread = threading.Thread(target=run, daemon=True)
        self._tx_thread.start()

    def stop_tx(self) -> None:
        self._tx_stop.set()
        if self._tx_thread:
            self._tx_thread.join(timeout=5)
            self._tx_thread = None

    def capture(self, n: int) -> np.ndarray:
        """``n`` samples from the first receive channel."""
        return self.capture_rx(n)[0]

    def capture_rx(self, n: int) -> np.ndarray:
        """``n`` samples from every receive channel at once: (channels, n)."""
        uhd = self.uhd
        nch = self.rx_channels
        st_args = uhd.usrp.StreamArgs("fc32", "sc16")
        st_args.channels = list(range(nch))
        streamer = self.usrp.get_rx_stream(st_args)
        spp = streamer.get_max_num_samps()
        out = np.zeros((nch, n), dtype=np.complex64)
        buf = np.zeros((nch, spp), dtype=np.complex64)
        md = uhd.types.RXMetadata()
        cmd = uhd.types.StreamCMD(uhd.types.StreamMode.num_done)
        cmd.num_samps = n
        cmd.stream_now = nch == 1
        if nch > 1:                            # start both channels together, a little in the future
            cmd.time_spec = uhd.types.TimeSpec(self.usrp.get_time_now().get_real_secs() + 0.05)
        streamer.issue_stream_cmd(cmd)
        got = 0
        while got < n:
            k = streamer.recv(buf, md, 3.0)
            if md.error_code == uhd.types.RXMetadataErrorCode.overflow:
                self.rx_overflows += 1
                continue
            if md.error_code == uhd.types.RXMetadataErrorCode.timeout:
                break
            if md.error_code != uhd.types.RXMetadataErrorCode.none:
                raise RuntimeError(f"UHD receive error: {md.strerror()}")
            k = min(k, n - got)
            out[:, got:got + k] = buf[:, :k]
            got += k
        if got < n:
            raise RuntimeError(f"UHD capture ended early ({got}/{n} samples)")
        return out

    def close(self) -> None:
        self.stop_tx()


# ---------------------------------------------------------------------------
# ADALM-Pluto
# ---------------------------------------------------------------------------

class PlutoRadio:
    DEFAULT_TX_GAIN = -30.0  # Pluto TX "gain" is attenuation: 0 (max power) .. -89.75 dB
    DEFAULT_RX_GAIN = 30.0
    TX_SCALE = 2 ** 14  # pyadi-iio expects TX samples scaled to +/-2^14
    RX_SCALE = 2 ** 11  # 12-bit ADC

    def __init__(self, uri: str = "ip:192.168.2.1"):
        adi = _need("adi", "Install with: conda install -c conda-forge libiio pylibiio pyadi-iio")
        self.sdr = adi.Pluto(uri)
        self.uri = uri
        self.tx_underflows = 0
        self.rx_overflows = 0

    def describe(self) -> str:
        return f"ADALM-Pluto ({self.uri})"

    def _common(self, s: RadioSettings) -> None:
        self.sdr.sample_rate = int(s.fs)

    def configure_tx(self, s: RadioSettings) -> None:
        self._common(s)
        self.sdr.tx_lo = int(s.fc)
        self.sdr.tx_rf_bandwidth = int(s.bandwidth or s.fs)
        g = self.DEFAULT_TX_GAIN if s.tx_gain_db is None else s.tx_gain_db
        if g > 0:
            raise ValueError("Pluto TX gain is an attenuation: use a value <= 0 dB (e.g. -30)")
        self.sdr.tx_hardwaregain_chan0 = g

    def configure_rx(self, s: RadioSettings) -> None:
        self._common(s)
        self.sdr.rx_lo = int(s.fc)
        self.sdr.rx_rf_bandwidth = int(s.bandwidth or s.fs)
        self.sdr.gain_control_mode_chan0 = "manual"
        self.sdr.rx_hardwaregain_chan0 = self.DEFAULT_RX_GAIN if s.rx_gain_db is None else s.rx_gain_db

    def start_tx(self, iq: np.ndarray) -> None:
        self.sdr.tx_cyclic_buffer = True
        self.sdr.tx(np.asarray(iq, dtype=np.complex64) * self.TX_SCALE)

    def stop_tx(self) -> None:
        try:
            self.sdr.tx_destroy_buffer()
        except Exception:  # pragma: no cover
            pass

    def capture(self, n: int) -> np.ndarray:
        self.sdr.rx_buffer_size = int(n)
        self.sdr.rx()  # discard: first buffer can hold stale samples
        return (np.asarray(self.sdr.rx()) / self.RX_SCALE).astype(np.complex64)

    def capture_rx(self, n: int) -> np.ndarray:
        return self.capture(n)[None, :]

    def hw_name(self) -> str:
        return "ADALM-Pluto"

    def close(self) -> None:
        self.stop_tx()


# ---------------------------------------------------------------------------

def open_radio(kind: str, uhd_args: str | None = None, pluto_uri: str = "ip:192.168.2.1",
               tx_antenna: str = "TX/RX", rx_antenna: str = "RX2", rx_channels: int = 1):
    kind = kind.lower()
    if kind == "sim":
        return SimulatedRadio(rx_channels=rx_channels)
    if kind == "pluto":
        if rx_channels != 1:
            raise ValueError("the Pluto has one receive channel here")
        return PlutoRadio(pluto_uri)
    if kind in UHD_KINDS:
        # B205mini-i, B206mini-i and B210 all enumerate under UHD's b200 driver. With
        # more than one B2xx attached, pass uhd_args="serial=..." (see uhd_find_devices).
        if rx_channels == 2 and kind != "b210" and kind != "uhd":
            raise ValueError(f"{kind} has one receive channel; two need a B210")
        return UHDRadio(uhd_args or "type=b200", tx_antenna, rx_antenna, rx_channels)
    raise ValueError(f"device must be one of {DEVICE_KINDS}")


def loopback(tx_radio, rx_radio, iq: np.ndarray, settings: RadioSettings,
             rx_settings: RadioSettings | None = None, n_rx: int | None = None,
             settle_s: float = 0.5) -> np.ndarray:
    """Play ``iq`` cyclically on ``tx_radio``, capture ``n_rx`` samples on ``rx_radio``.

    ``tx_radio`` and ``rx_radio`` may be the same object.
    """
    rx_settings = rx_settings or settings
    n_rx = n_rx or int(1.3 * iq.size)
    tx_radio.configure_tx(settings)
    rx_radio.configure_rx(rx_settings)
    tx_radio.start_tx(iq)
    try:
        time.sleep(settle_s)
        return rx_radio.capture(n_rx)
    finally:
        tx_radio.stop_tx()


class SimulatedRadio:
    """Stand-in radio for tests and dry runs: cyclic playback through
    :func:`ew_toolbox.iq.waveform.simulate_channel`."""

    def __init__(self, snr_db: float = 45.0, delay_s: float = 0.0137, cfo_hz: float = 2.5e3, gain_db: float = -6.0,
                 seed: int = 0, rx_channels: int = 1):
        self.kw = dict(snr_db=snr_db, delay_s=delay_s, cfo_hz=cfo_hz, gain_db=gain_db, seed=seed)
        self._iq = None
        self.fs = None
        self.rx_channels = int(rx_channels)
        self.tx_underflows = self.rx_overflows = 0

    def describe(self) -> str:
        return "simulated radio"

    def configure_tx(self, s: RadioSettings) -> None:
        self.fs = s.fs

    def configure_rx(self, s: RadioSettings) -> None:
        self.fs = s.fs

    def start_tx(self, iq):
        self._iq = np.asarray(iq, dtype=np.complex64)

    def stop_tx(self):
        pass

    def capture(self, n: int) -> np.ndarray:
        from .waveform import simulate_channel
        if self._iq is None:
            raise RuntimeError("nothing is transmitting")
        return simulate_channel(self._iq, self.fs, n, **self.kw)

    def capture_rx(self, n: int) -> np.ndarray:
        """With nothing transmitting: two tones in noise (one at a quarter of the rate, one weaker at -0.15 of it),
        arriving at the channels with a fixed phase step, as a two-element array would see them."""
        if self._iq is not None:
            return np.vstack([self.capture(n)] * self.rx_channels)
        rng = np.random.default_rng(self.kw["seed"])
        t = np.arange(n) / self.fs
        out = []
        for ch in range(self.rx_channels):
            s = (0.1 * np.exp(2j * np.pi * (0.25 * self.fs * t + 0.6 * ch))
                 + 0.02 * np.exp(2j * np.pi * (-0.15 * self.fs * t - 1.1 * ch)))
            s = s + 0.002 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
            out.append(s.astype(np.complex64))
        return np.vstack(out)

    def close(self):
        pass
