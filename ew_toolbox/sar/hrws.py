"""High-resolution wide-swath SAR: several receive channels along the track, and the reconstruction that lets
the pulse rate drop below the Doppler bandwidth.

**The trade.** A strip-map SAR with an antenna ``d`` long resolves ``d / 2`` along the track, but its echoes
spread over a Doppler band of about ``2V / d``, and the pulse rate (PRF) must cover that band. The PRF also
sets the swath: the echoes of one pulse must be in before the next is sent, so the slant swath is at most
``c / 2 PRF``. Fine detail and a wide swath pull the PRF opposite ways.

**Several channels.** Transmit with one short aperture and receive on ``N`` subapertures ``d`` long side by
side along the track. Each pulse then gives ``N`` samples of the Doppler history at once, at the phase
centres midway between the transmitter and each receiver, ``d / 2`` apart. At the PRF ``2V / (N d)`` the
platform moves ``N d / 2`` between pulses and the samples fall on a uniform grid ``d / 2`` apart: the same
samples a single channel would take at ``N`` times the PRF, with ``N`` times the swath.

**Reconstruction.** At any other PRF the samples are uneven. Each channel alone is aliased ``N`` times
over; in the Doppler domain the ``N`` channels give ``N`` equations for the ``N`` aliased parts of the
spectrum at every frequency, which a small matrix inverse separates (Krieger, Gebert and Moreira, 2004).
The price is noise: away from the uniform PRF the inverse amplifies it, and where samples of consecutive
pulses fall on top of each other (PRF ``2V / (k d)``, ``k < N``) the equations become singular.
:func:`snr_scaling_db` is that cost (Gebert, Krieger and Moreira, 2009).

**Channel errors.** The reconstruction assumes the channels match. A phase or gain error between them is
not removed by it and lets the ghosts back in; :func:`ghost_level_db` measures them.

The model is one range cell, range-compressed, with the exact two-way path to each receiver and each
antenna's pattern; range migration is left out, since it does not change the azimuth sampling.

References:

* G. Krieger, N. Gebert, A. Moreira, "Unambiguous SAR signal reconstruction from nonuniform displaced phase
  center sampling", IEEE Geosci. Remote Sens. Lett., vol. 1, no. 4, pp. 260-264, 2004.
* N. Gebert, G. Krieger, A. Moreira, "Digital beamforming on receive: techniques and optimization strategies
  for high-resolution wide-swath SAR imaging", IEEE Trans. Aerosp. Electron. Syst., vol. 45, no. 2,
  pp. 564-592, 2009.
* J. C. Curlander, R. N. McDonough, "Synthetic Aperture Radar: Systems and Signal Processing", Wiley, 1991
  (azimuth ambiguities and the timing diagram).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

C = 299_792_458.0


@dataclass
class Hrws:
    """A notional C-band HRWS radar: ``channels`` receive subapertures ``sub_m`` long along the track, and a
    transmit aperture ``tx_m`` long, at slant range ``range_m``."""

    wavelength_m: float = 0.0555
    speed_ms: float = 7500.0
    range_m: float = 850e3
    channels: int = 5
    sub_m: float = 2.0
    tx_m: float = 2.0
    processed_frac: float = 0.8       # processed Doppler band as a share of 2V / sub_m

    @property
    def doppler_band_hz(self) -> float:
        """``2V / d``: the band a single channel with a ``d`` aperture would have to sample."""
        return 2 * self.speed_ms / self.sub_m

    @property
    def uniform_prf_hz(self) -> float:
        """The PRF at which the channels' samples fall on an even grid ``d / 2`` apart: ``2V / (N d)``."""
        return 2 * self.speed_ms / (self.channels * self.sub_m)

    @property
    def processed_hz(self) -> float:
        return self.processed_frac * self.doppler_band_hz

    @property
    def resolution_m(self) -> float:
        """Along-track resolution of the processed band, ``0.886 V / B_p``."""
        return 0.886 * self.speed_ms / self.processed_hz

    def offsets_m(self) -> np.ndarray:
        """Receiver centres along the track relative to the transmitter."""
        return (np.arange(self.channels) - (self.channels - 1) / 2) * self.sub_m

    def coincident_prfs_hz(self) -> np.ndarray:
        """PRFs at which a later pulse's samples land on an earlier one's: ``2V / (k d)``, ``k = 1 .. N-1``."""
        return 2 * self.speed_ms / (np.arange(1, self.channels) * self.sub_m)

    def ghost_offset_m(self, prf_hz: float) -> float:
        """Along-track distance from a target to its first azimuth ambiguity at ``prf_hz``: ``lambda R PRF / 2V``."""
        return self.wavelength_m * self.range_m * prf_hz / (2 * self.speed_ms)


def swath_km(prf_hz: float, pulse_s: float = 40e-6) -> float:
    """Most slant swath the timing allows at ``prf_hz``: the echo window between pulses, less one pulse, in km."""
    return float(C * (1.0 / prf_hz - 2 * pulse_s) / 2 / 1e3)


def simulate(radar: Hrws, targets_m, amplitudes, prf_hz: float, span_m: float | None = None, noise: float = 0.0,
             phase_err_rad=None, gain_err=None, seed: int = 0):
    """Echoes of point targets at along-track positions ``targets_m``, as each channel records them.

    Returns ``(t, samples)``: slow times (s) and an array (channels, pulses). ``noise`` is the standard deviation
    of complex white noise added to every sample. ``phase_err_rad`` and ``gain_err`` (one per channel) are
    channel mismatches the reconstruction does not know about.
    """
    rng = np.random.default_rng(seed)
    x_t = np.atleast_1d(np.asarray(targets_m, float))
    amp = np.broadcast_to(np.asarray(amplitudes, complex), x_t.shape)
    lam, r0, v = radar.wavelength_m, radar.range_m, radar.speed_ms
    k = 2 * np.pi / lam
    reach = 2.5 * lam / radar.sub_m * r0            # past the second null of the receive pattern
    span = (x_t.max() - x_t.min() + 2 * reach) if span_m is None else span_m
    m = int(np.ceil(span / (v / prf_hz))) // 2 * 2
    t = (np.arange(m) - m // 2) / prf_hz + 0.5 * (x_t.max() + x_t.min()) / v
    xp = v * t
    out = np.zeros((radar.channels, m), complex)
    for i, dx in enumerate(radar.offsets_m()):
        for xt, a in zip(x_t, amp):
            rt = np.hypot(r0, xp - xt)
            rr = np.hypot(r0, xp + dx - xt)
            st = (xt - xp) / rt
            sr = (xt - xp - dx) / rr
            g = np.sinc(radar.tx_m * st / lam) * np.sinc(radar.sub_m * sr / lam)
            out[i] += a * g * np.exp(-1j * k * (rt + rr))
    if phase_err_rad is not None:
        out *= np.exp(1j * np.asarray(phase_err_rad, float))[:, None]
    if gain_err is not None:
        out *= (1.0 + np.asarray(gain_err, float))[:, None]
    if noise > 0:
        out += noise / np.sqrt(2) * (rng.standard_normal(out.shape) + 1j * rng.standard_normal(out.shape))
    return t, out


def _alias_freqs(fb, prf_hz: float, n: int):
    """For each baseband frequency, the ``n`` frequencies of the full band ``[-n PRF/2, n PRF/2)`` it aliases."""
    lo = -n * prf_hz / 2
    k0 = np.ceil((lo - fb) / prf_hz - 1e-9)
    return fb[:, None] + (k0[:, None] + np.arange(n)[None, :]) * prf_hz


def transfer(radar: Hrws, f_hz) -> np.ndarray:
    """Channel transfer functions against the equivalent single channel at the transmitter: (..., channels).

    Receiver ``i`` at ``dx`` sees the monostatic history at the midpoint, ``dx / 2`` ahead, delayed by
    ``dx / 2V``, with a constant phase ``-k dx^2 / 4R``.
    """
    dx = radar.offsets_m()
    k = 2 * np.pi / radar.wavelength_m
    f = np.asarray(f_hz, float)[..., None]
    return np.exp(-1j * k * dx ** 2 / (4 * radar.range_m)) * np.exp(1j * np.pi * f * dx / radar.speed_ms)


def reconstruction(radar: Hrws, prf_hz: float, fb):
    """The matrices that recover the full band: for each baseband frequency ``fb``, ``P`` (n x n) with
    ``U(alias freqs) = P @ S(channels)``, and the alias frequencies."""
    n = radar.channels
    fa = _alias_freqs(np.asarray(fb, float), prf_hz, n)       # (F, n)
    h = transfer(radar, fa)                                    # (F, n alias, n channel)
    a = np.transpose(h, (0, 2, 1))                             # S = A U, A[channel, alias]
    return np.linalg.pinv(a), fa


def reconstruct(radar: Hrws, t, samples, prf_hz: float):
    """The single-channel history at ``N`` times the PRF, recovered from the channels' samples.

    Returns ``(t_out, u)``. Where the PRF is uniform this is the channels interleaved.
    """
    n, m = samples.shape
    s = np.fft.fft(samples, axis=1)                            # (n, m)
    fb = np.fft.fftfreq(m, 1.0 / prf_hz)
    p, fa = reconstruction(radar, prf_hz, fb)
    u = np.einsum("fac,cf->fa", p, s)                          # (m, n alias)
    full = np.zeros(n * m, complex)
    idx = np.rint(fa / (prf_hz / m)).astype(int) % (n * m)
    full[idx.ravel()] = u.ravel()
    t_out = t[0] + np.arange(n * m) / (n * prf_hz)
    return t_out, np.fft.ifft(full) * n


def compress(radar: Hrws, t, history, band_hz: float | None = None, centre_m: float | None = None,
             upsample: int = 4):
    """Azimuth compression of a single-channel history sampled at times ``t`` (evenly): correlation with the
    monostatic reference of a target at the centre, over ``band_hz`` of Doppler (default the processed band, but
    at most the sampling rate), Hamming-weighted, on a grid ``upsample`` times finer than the samples. Returns
    ``(x_m, image)``, normalised so that a lone target of amplitude 1 at the centre peaks at 1."""
    rate = 1.0 / (t[1] - t[0])
    band = min(radar.processed_hz if band_hz is None else band_hz, rate)
    v, r0 = radar.speed_ms, radar.range_m
    k = 2 * np.pi / radar.wavelength_m
    x0 = v * t[t.size // 2] if centre_m is None else centre_m
    m = t.size
    f = np.fft.fftfreq(m, 1.0 / rate)
    win = np.where(np.abs(f) <= band / 2, 0.54 + 0.46 * np.cos(2 * np.pi * f / band), 0.0)
    # The reference is sampled finely enough to hold its whole Doppler history unaliased (a reference sampled
    # at the PRF would fold like the echo), and only its in-band part is kept.
    span = v * (t[-1] - t[0])
    f_top = 2 * v / radar.wavelength_m * np.sin(np.arctan(span / r0))
    up = max(1, int(np.ceil(2.2 * f_top / rate)))
    th = t[0] + np.arange(m * up) / (rate * up)
    ref_hi = np.fft.fft(np.exp(-2j * k * np.hypot(r0, v * th - x0)))
    ref_f = ref_hi[np.rint(f / (rate / m)).astype(int) % (m * up)] / up
    spec = np.fft.fft(history) * np.conj(ref_f) * win
    mm = m * int(upsample)
    big = np.zeros(mm, complex)
    q = np.rint(f / (rate / m)).astype(int) % mm
    big[q] = spec
    img = np.fft.ifft(big) * upsample
    lag = np.fft.fftfreq(mm, 1.0 / mm) * (v / rate / upsample)
    order = np.argsort(lag)
    peak = np.sum(np.abs(ref_f) ** 2 * win) / m
    return x0 + lag[order], img[order] / peak


def snr_scaling_db(radar: Hrws, prf_hz: float, bins: int = 512) -> float:
    """Noise gain of the reconstruction against uniform sampling, over the processed band (Gebert et al., 2009).

    White noise of equal power in every channel comes out of ``P`` with power ``sum_c |P_ac|^2`` in alias band
    ``a``; at the uniform PRF that is ``1 / N``. The figure is the mean over the processed band, relative to that.
    """
    fb = (np.arange(bins) + 0.5) / bins * prf_hz - prf_hz / 2
    p, fa = reconstruction(radar, prf_hz, fb)
    gain = radar.channels * np.sum(np.abs(p) ** 2, axis=2)     # (F, n alias)
    inside = np.abs(fa) <= radar.processed_hz / 2
    if not inside.any():
        return float("nan")
    return float(10 * np.log10(np.mean(gain[inside])))


def aasr_db(radar: Hrws, prf_hz: float, orders: int = 12, samples: int = 4001, channels: int | None = None) -> float:
    """Azimuth-ambiguity-to-signal ratio over the processed band with the channels' sampling at ``prf_hz``.

    The two-way pattern ``sinc^2(L_t f / 2V) sinc^2(d f / 2V)`` mapped to Doppler, with ambiguities spaced
    ``N PRF`` apart after reconstruction (``channels`` = 1: one channel alone, spaced PRF apart). Uniform-PRF
    figure: away from it the reconstruction also leaks some aliased energy, which :func:`ghost_level_db` sees.
    """
    n = radar.channels if channels is None else channels
    step = n * prf_hz
    bp = min(radar.processed_hz, step)
    f = np.linspace(-bp / 2, bp / 2, samples)
    v = radar.speed_ms

    def g2(ff):
        return (np.sinc(radar.tx_m * ff / (2 * v)) * np.sinc(radar.sub_m * ff / (2 * v))) ** 2

    trap = getattr(np, "trapezoid", None) or np.trapz       # NumPy 2 renamed trapz
    sig = trap(g2(f), f)
    amb = sum(trap(g2(f + j * step), f) for j in range(-orders, orders + 1) if j)
    return float(10 * np.log10(amb / sig))


def ghost_level_db(x, image, target_m: float, offset_m: float, width_m: float = 40.0) -> float:
    """Peak of the image within ``width_m`` of ``target_m +/- offset_m`` (the first ambiguities), dB below the
    target's own peak."""
    a = np.abs(image)
    main = a[np.abs(x - target_m) <= width_m / 2].max()
    side = max(a[np.abs(x - (target_m + s * offset_m)) <= width_m / 2].max() for s in (-1, 1))
    return float(20 * np.log10(side / main))


@dataclass
class Look:
    """One pass over a scene, as one channel alone and as all channels reconstructed."""

    prf_hz: float
    x_single: np.ndarray
    single: np.ndarray
    x_multi: np.ndarray
    multi: np.ndarray
    ghost_single_db: float          # one channel: first ghosts, PRF apart in Doppler
    ghost_multi_db: float           # reconstructed: the worst of what is left at 1 .. N-1 times that spacing
    ghost_far_db: float             # reconstructed: the first ghosts that remain, N PRF apart


def look(radar: Hrws, prf_hz: float, targets_m=(0.0, 1500.0), amplitudes=(1.0, 0.1), noise: float = 0.0,
         phase_err_rad=None, gain_err=None, seed: int = 0) -> Look:
    """Image a scene with one channel alone (the centre one, compressed over the band its PRF allows) and with
    all channels reconstructed, and measure the first target's ghosts in each."""
    t, s = simulate(radar, targets_m, amplitudes, prf_hz, noise=noise, phase_err_rad=phase_err_rad,
                    gain_err=gain_err, seed=seed)
    c = radar.channels // 2
    # the centre receiver sits at offsets_m()[c]; its phase centre is half that ahead of the transmitter
    t1 = t + radar.offsets_m()[c] / (2 * radar.speed_ms)
    xs, img1 = compress(radar, t1, s[c] * np.exp(1j * 2 * np.pi / radar.wavelength_m * radar.offsets_m()[c] ** 2
                                                 / (4 * radar.range_m)), band_hz=prf_hz, centre_m=0.0)
    tu, u = reconstruct(radar, t, s, prf_hz)
    xm, imgm = compress(radar, tu, u, centre_m=0.0)
    off = radar.ghost_offset_m(prf_hz)
    x0 = float(np.atleast_1d(targets_m)[0])
    left = max(ghost_level_db(xm, imgm, x0, j * off) for j in range(1, radar.channels))
    return Look(prf_hz, xs, img1, xm, imgm, ghost_level_db(xs, img1, x0, off), left,
                ghost_level_db(xm, imgm, x0, radar.channels * off))


def _envelope(x, a, bins: int):
    """Peak of ``a`` in each of ``bins`` equal stretches of ``x``, for drawing an oversampled image."""
    edges = np.linspace(x[0], x[-1], bins + 1)
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, bins - 1)
    out = np.zeros(bins)
    np.maximum.at(out, idx, a)
    return 0.5 * (edges[1:] + edges[:-1]), out


def plot(radar: Hrws, lk: Look, prfs=None, title: str = ""):
    """Three panels: the scene with one channel and reconstructed, and the noise cost of the PRF."""
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1.2, 1.2, 1.0]})
    off = radar.ghost_offset_m(lk.prf_hz)
    far = radar.channels * off
    for ax, x, img, lab, span in ((axs[0], lk.x_single, lk.single, f"one channel, {lk.prf_hz:.0f} Hz PRF", 1.6 * off),
                                  (axs[1], lk.x_multi, lk.multi, f"{radar.channels} channels reconstructed", 1.15 * far)):
        keep = np.abs(x) <= span
        xe, env = _envelope(x[keep], np.abs(img[keep]), 1600)
        ax.plot(xe / 1e3, 20 * np.log10(np.maximum(env, 1e-6)), color="#1f5f8b", lw=0.9)
        for sgn in (-1, 1):
            ax.axvline(sgn * off / 1e3, color="#b04a2f", lw=0.8, ls="--")
        ax.set_ylim(-90, 5)
        ax.set_xlabel("along track, km")
        ax.set_ylabel("dB")
        ax.set_title(lab, fontsize=10)
        ax.grid(alpha=0.3)
    for sgn in (-1, 1):
        axs[1].axvline(sgn * far / 1e3, color="#3c7a3c", lw=0.8, ls="--")
    axs[1].text(far / 1e3, 1, "remaining ghosts ", color="#3c7a3c", fontsize=8, va="top", ha="right")
    axs[0].text(off / 1e3, 1, " first ghosts", color="#b04a2f", fontsize=8, va="top")
    axs[1].text(off / 1e3, 1, " (gone)", color="#b04a2f", fontsize=8, va="top")
    prfs = np.linspace(0.85, 1.65, 161) * radar.uniform_prf_hz if prfs is None else np.asarray(prfs)
    phi = [snr_scaling_db(radar, p) for p in prfs]
    axs[2].plot(prfs, phi, color="#1f5f8b")
    for p in radar.coincident_prfs_hz():
        if prfs.min() <= p <= prfs.max():
            axs[2].axvline(p, color="#b04a2f", lw=0.8, ls=":")
    axs[2].axvline(radar.uniform_prf_hz, color="#3c7a3c", lw=0.8)
    axs[2].set_ylim(-1, 20)
    axs[2].set_xlabel("PRF, Hz")
    axs[2].set_ylabel("noise gain of the reconstruction, dB")
    axs[2].set_title("noise cost of the PRF (green: uniform, red: coincident)", fontsize=10)
    axs[2].grid(alpha=0.3)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def summary_lines(radar: Hrws, prf_hz: float) -> list[str]:
    """The trade in numbers: PRF, swath, resolution, ambiguity level and noise cost."""
    single_prf = radar.doppler_band_hz            # one channel sampling the same grid alone
    lines = [
        f"{radar.channels} receive channels of {radar.sub_m:g} m, transmit {radar.tx_m:g} m, "
        f"{radar.wavelength_m * 100:.2f} cm, {radar.speed_ms:g} m/s, slant range {radar.range_m / 1e3:g} km",
        f"  Doppler band 2V/d {radar.doppler_band_hz:.0f} Hz, processed {radar.processed_hz:.0f} Hz: "
        f"resolution {radar.resolution_m:.2f} m along track",
        f"  one channel on the same grid needs {single_prf:.0f} Hz: swath {swath_km(single_prf):.1f} km",
        f"  uniform PRF {radar.uniform_prf_hz:.0f} Hz: swath {swath_km(radar.uniform_prf_hz):.1f} km",
        f"  at {prf_hz:.0f} Hz: swath {swath_km(prf_hz):.1f} km, ambiguity-to-signal "
        f"{aasr_db(radar, prf_hz):.1f} dB with the channels ({aasr_db(radar, prf_hz, channels=1):.1f} dB one alone), "
        f"noise cost {snr_scaling_db(radar, prf_hz):.1f} dB",
        "  samples coincide at " + ", ".join(f"{p:.0f}" for p in radar.coincident_prfs_hz()[::-1]) + " Hz",
    ]
    return lines
