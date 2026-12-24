"""Receive-only capture to SigMF, with a first look at what came in: ``ew-toolbox iq-capture``.

Listen on a USRP (B205mini-i, B206mini-i, or both channels of a B210) or an ADALM-Pluto, save the samples as SigMF
with the receiver, gain, frequency and time in the metadata, and report what a first test needs to know: the level
in dBFS and whether anything clipped, the DC offset, the strongest lines in the spectrum, and for two channels how
coherent they are and their phase difference (which a direction-finding calibration then takes out). A spectrum
plot is saved beside the recording.

Receive only: an antenna is fine, but keep the input under -15 dBm (the B2xx and Pluto limit).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


@dataclass
class Capture:
    x: np.ndarray                    # (channels, samples), about +-1 full scale
    fs: float
    fc: float
    hw: str
    gain_db: float
    files: list = field(default_factory=list)
    overflows: int = 0

    def level_dbfs(self) -> np.ndarray:
        return 20 * np.log10(np.sqrt(np.mean(np.abs(self.x) ** 2, axis=1)) + 1e-12)

    def dc_dbfs(self) -> np.ndarray:
        return 20 * np.log10(np.abs(self.x.mean(axis=1)) + 1e-12)

    def clipped_pct(self) -> np.ndarray:
        return 100 * np.mean(np.maximum(np.abs(self.x.real), np.abs(self.x.imag)) > 0.99, axis=1)

    def spectrum(self, nfft: int = 4096):
        """Averaged power spectrum per channel (Hann window, half-overlapped), dBFS per bin, and the
        frequencies in Hz relative to the centre."""
        n = min(nfft, self.x.shape[1])
        w = np.hanning(n).astype(np.float32)
        step = n // 2
        segs = range(0, self.x.shape[1] - n + 1, step)
        p = np.zeros((self.x.shape[0], n))
        for i in segs:
            p += np.abs(np.fft.fft(self.x[:, i:i + n] * w, axis=1)) ** 2
        p /= max(1, len(segs)) * np.sum(w) ** 2
        f = np.fft.fftshift(np.fft.fftfreq(n, 1.0 / self.fs))
        return f, 10 * np.log10(np.fft.fftshift(p, axes=1) + 1e-20)

    def peaks(self, count: int = 3, guard_hz: float | None = None):
        """The strongest lines on channel 0, away from DC: (offset Hz, dBFS)."""
        f, p = self.spectrum()
        p0 = p[0].copy()
        guard = guard_hz if guard_hz is not None else 12 * self.fs / len(f)
        p0[np.abs(f) < guard] = -np.inf
        out = []
        for _ in range(count):
            i = int(np.argmax(p0))
            if not np.isfinite(p0[i]):
                break
            out.append((float(f[i]), float(p0[i])))
            p0[np.abs(f - f[i]) < guard] = -np.inf
        return out

    def coherence(self):
        """Two channels: magnitude of their normalised cross-correlation (1 = fully coherent) and the phase of
        channel 1 against channel 0, degrees, on the strongest line."""
        if self.x.shape[0] < 2:
            return None
        f, _ = self.spectrum()
        f0 = self.peaks(1)[0][0]
        t = np.arange(self.x.shape[1]) / self.fs
        a = self.x[0] * np.exp(-2j * np.pi * f0 * t)
        b = self.x[1] * np.exp(-2j * np.pi * f0 * t)
        k = max(1, int(self.fs / 2000))                     # average down to about 2 kHz around the line
        a = a[: a.size // k * k].reshape(-1, k).mean(axis=1)
        b = b[: b.size // k * k].reshape(-1, k).mean(axis=1)
        c = np.vdot(a, b) / np.sqrt(np.vdot(a, a).real * np.vdot(b, b).real)
        return float(abs(c)), float(np.degrees(np.angle(c)))

    def lines(self) -> list[str]:
        out = [f"{self.hw}: {self.x.shape[0]} channel(s) x {self.x.shape[1]} samples, {self.fs / 1e6:g} MS/s at "
               f"{self.fc / 1e6:g} MHz, gain {self.gain_db:g} dB"]
        for ch in range(self.x.shape[0]):
            out.append(f"  channel {ch}: level {self.level_dbfs()[ch]:.1f} dBFS, DC {self.dc_dbfs()[ch]:.1f} dBFS, "
                       f"{self.clipped_pct()[ch]:.2f} % clipped")
        out.append("  strongest lines: " + ", ".join(f"{(self.fc + fo) / 1e6:.4f} MHz ({p:.1f} dBFS)"
                                                     for fo, p in self.peaks()))
        coh = self.coherence()
        if coh:
            out.append(f"  channels coherent to {coh[0]:.3f}; channel 1 leads channel 0 by {coh[1]:.1f} deg on the "
                       "strongest line (set at each tune: calibrate before direction finding)")
        if self.overflows:
            out.append(f"  WARNING: {self.overflows} overflows (samples dropped): lower --fs or use a USB 3 port")
        if np.any(self.clipped_pct() > 0.1):
            out.append("  WARNING: clipping: lower --gain")
        elif np.all(self.level_dbfs() < -60):
            out.append("  note: very low level: raise --gain, or check the antenna and port")
        out.append("  saved " + ", ".join(str(p) for p in self.files))
        return out


def capture(device: str, fc: float = 915e6, fs: float = 2e6, gain_db: float | None = None, seconds: float = 0.5,
            channels: int = 1, uhd_args: str | None = None, pluto_uri: str = "ip:192.168.2.1",
            antenna: str = "RX2", datatype: str = "ci16_le", out: str | None = "capture",
            plot: bool = True) -> Capture:
    """Listen for ``seconds`` and save ``<out>.sigmf-data``, ``.sigmf-meta`` and ``<out>.png`` (``out`` None: keep
    in memory only)."""
    from .. import recordings
    from .sdr import RadioSettings, open_radio

    radio = open_radio(device, uhd_args=uhd_args, pluto_uri=pluto_uri, rx_antenna=antenna, rx_channels=channels)
    g = gain_db if gain_db is not None else getattr(radio, "DEFAULT_RX_GAIN", 30.0)
    try:
        radio.configure_rx(RadioSettings(fs=fs, fc=fc, rx_gain_db=g))
        when = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        x = np.atleast_2d(radio.capture_rx(int(round(seconds * fs))))
        hw = radio.describe()
        over = int(getattr(radio, "rx_overflows", 0))
    finally:
        radio.close()
    cap = Capture(x, fs, fc, hw, float(g), overflows=over)
    if out:
        d, m = recordings.write_sigmf(out, x, fs, fc, datatype, description=f"ew_toolbox iq-capture, {hw}", hw=hw,
                                      datetime_utc=when, extra={"ew_toolbox:gain_db": float(g),
                                                                "ew_toolbox:overflows": over})
        cap.files = [d, m]
        if plot:
            fig = plot_capture(cap)
            png = Path(f"{out}.png")
            fig.savefig(png, dpi=120, bbox_inches="tight")
            cap.files.append(png)
    return cap


def plot_capture(cap: Capture):
    import matplotlib.pyplot as plt

    f, p = cap.spectrum()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for ch in range(p.shape[0]):
        ax.plot((cap.fc + f) / 1e6, p[ch], lw=0.8, label=f"channel {ch}")
    ax.set_xlabel("frequency, MHz")
    ax.set_ylabel("power per bin, dBFS")
    ax.set_title(f"{cap.hw}, gain {cap.gain_db:g} dB", fontsize=10)
    ax.grid(alpha=0.3)
    if p.shape[0] > 1:
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig
