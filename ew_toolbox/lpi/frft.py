"""The fractional Fourier transform (FrFT) and an FrFT detector for linear-FM pulses in a wideband ESM receiver.

The FrFT of order ``a`` rotates the time-frequency plane by ``alpha = a pi / 2``: order 0 is the signal itself,
order 1 its Fourier transform. A linear-FM pulse is a line in that plane, so at the order whose rotation lines it
up with the frequency axis all its energy lands at one point: a chirp becomes a tone. A receiver that tries a set
of orders and thresholds the largest magnitude detects chirps of unknown rate and centre (Barth et al., below).

:func:`frft` computes it with the Ozaktas et al. (1996) method: interpolate by two, multiply by a chirp, convolve
with a chirp by FFT, multiply by a chirp. With ``oversample=True`` the 2N samples before the last decimation are
kept (Barth et al. 2026). Because a chirp's projection rarely lands exactly on a sample, the decimated output loses
up to ``1 - sinc(1/2) = 36 %`` of the peak, like DFT scalloping; the oversampled output loses at most
``1 - sinc(1/4) = 10 %``, at no extra cost in the transform itself.

:func:`peak_loss` gives that loss in closed form for any centre frequency; :func:`detect` is the amplitude
detector (largest FrFT magnitude over the orders against a Rayleigh threshold for the false-alarm rate);
:func:`pd_curve` runs it by Monte Carlo.

References:

* H. M. Ozaktas, O. Arikan, M. A. Kutay and G. Bozdagi, "Digital computation of the fractional Fourier
  transform," *IEEE Trans. Signal Process.*, 44(9), 1996.
* C. Barth, O. Saotome, A. de Oliveira and R. Machado, "Enhanced LFM detection in digital ESM receivers via
  oversampled fractional Fourier transform," *IEEE Signal Process. Lett.*, 33, 2026 (CC BY 4.0).
* A. de Oliveira and F. D. Backx, "Detection in the fractional Fourier domain for digital wideband ESM receivers
  in electronic warfare," *European Radar Conference*, 2024.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _cdft(x, inverse: bool = False) -> np.ndarray:
    """Centred unitary DFT (sample 0 in the middle), the order 1 (or -1) FrFT of the sampled signal."""
    f = np.fft.ifft if inverse else np.fft.fft
    n = len(x)
    y = np.fft.fftshift(f(np.fft.ifftshift(x)))
    return y * (np.sqrt(n) if inverse else 1 / np.sqrt(n))


def _interp2(x) -> np.ndarray:
    """Band-limited interpolation by two of a centred sequence (even length)."""
    n = len(x)
    X = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(x)))
    Xp = np.zeros(2 * n, complex)
    Xp[n // 2:n // 2 + n] = X
    return np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(Xp))) * 2


def _core(x, a: float, oversample: bool) -> np.ndarray:
    """The FrFT for 0.5 <= |a| <= 1.5 by chirp - convolution - chirp (Ozaktas et al. 1996, eq. 29)."""
    n = len(x)
    du = np.sqrt(n)
    alpha = a * np.pi / 2
    f2 = _interp2(x)                                   # samples at k / (2 du), k = -n .. n-1
    k = np.arange(-n, n)
    chirp = np.exp(-1j * np.pi * np.tan(alpha / 2) * (k / (2 * du)) ** 2)
    m = np.arange(-2 * n, 2 * n)
    kern = np.exp(1j * np.pi / np.sin(alpha) * (m / (2 * du)) ** 2)
    g = f2 * chirp
    L = 1 << int(np.ceil(np.log2(len(g) + len(kern) - 1)))
    full = np.fft.ifft(np.fft.fft(g, L) * np.fft.fft(kern, L))
    G = full[2 * n:4 * n]
    s = np.sign(np.sin(alpha))
    A = np.exp(-1j * (np.pi * s / 4 - alpha / 2)) / np.sqrt(abs(np.sin(alpha)))
    out = A / (2 * du) * chirp * G
    return out if oversample else out[::2]


def frft(x, a: float, oversample: bool = False) -> np.ndarray:
    """Fractional Fourier transform of order ``a`` of a centred, even-length sequence (sample spacing
    ``1/sqrt(N)`` in normalised time). Returns N samples, or 2N (spacing ``1 / (2 sqrt(N))``) with
    ``oversample``."""
    x = np.asarray(x, complex)
    if len(x) % 2:
        raise ValueError("the length must be even")
    a = (a + 2) % 4 - 2                                # into (-2, 2]
    if abs(a) < 1e-12:
        y = x
        return _interp2(y) if oversample else y.copy()
    if abs(abs(a) - 2) < 1e-12:
        y = x[::-1].copy()
        y = np.roll(y, 1)
        return _interp2(y) if oversample else y
    if abs(abs(a) - 1) < 1e-12 and not oversample:
        return _cdft(x, inverse=a < 0)
    if 0.5 <= abs(a) <= 1.5:
        return _core(x, a, oversample)
    if abs(a) < 0.5:                                   # F^a = F^(a+1) F^-1  (or F^(a-1) F^1)
        return _core(_cdft(x, inverse=True), a + 1, oversample) if a >= 0 else \
            _core(_cdft(x), a - 1, oversample)
    return _core(_cdft(x), a - 1, oversample) if a > 0 else _core(_cdft(x, inverse=True), a + 1, oversample)


# ------------------------------------------------------------------------------------------- chirps
def lfm(n: int, fs_hz: float, rate_hz_s: float, fc_hz: float = 0.0, amp: float = 1.0) -> np.ndarray:
    """A linear-FM pulse filling ``n`` samples, centred on the middle sample: ``amp exp(j 2 pi (fc t + rate t^2 / 2))``."""
    t = (np.arange(n) - n // 2) / fs_hz
    return amp * np.exp(2j * np.pi * (fc_hz * t + 0.5 * rate_hz_s * t ** 2))


def matched_order(rate_hz_s: float, n: int, fs_hz: float) -> float:
    """The FrFT order that turns a chirp of this rate into a tone. In normalised time (spacing ``1/sqrt(N)``) the
    chirp's phase is ``pi c x^2`` with ``c = rate N / fs^2``; the kernel cancels it where ``cot(alpha) = -c``."""
    c = rate_hz_s * n / fs_hz ** 2
    alpha = np.arctan2(1.0, -c)                        # cot(alpha) = -c, alpha in (0, pi)
    return float(alpha * 2 / np.pi)


def projected_u(fc_hz: float, rate_hz_s: float, n: int, fs_hz: float) -> float:
    """Where a chirp centred on ``fc_hz`` lands in the matched-order fractional domain (normalised units)."""
    nu = fc_hz * np.sqrt(n) / fs_hz                    # centre frequency in normalised units
    alpha = matched_order(rate_hz_s, n, fs_hz) * np.pi / 2
    return float(nu * np.sin(alpha))


def peak_loss(fc_hz, rate_hz_s: float, n: int, fs_hz: float, oversample: bool = False) -> np.ndarray:
    """Peak magnitude relative to the ideal, ``sinc(eps * du)``, where ``eps`` is the distance from the projected
    point to the nearest sample of the fractional domain (spacing ``1/du``, or ``1/(2 du)`` oversampled)."""
    du = np.sqrt(n)
    step = 1 / (2 * du) if oversample else 1 / du
    u = np.array([projected_u(f, rate_hz_s, n, fs_hz) for f in np.atleast_1d(fc_hz)])
    eps = np.abs(u / step - np.round(u / step)) * step
    return np.sinc(eps * du)


# ------------------------------------------------------------------------------------------- detection
@dataclass
class Detector:
    """The amplitude detector over a set of chirp rates (one FrFT order each)."""

    n: int
    fs_hz: float
    rates_hz_s: tuple
    oversample: bool = False
    pfa: float = 1e-4

    def orders(self) -> np.ndarray:
        return np.array([matched_order(r, self.n, self.fs_hz) for r in self.rates_hz_s])

    def cells(self) -> int:
        return len(self.rates_hz_s) * self.n * (2 if self.oversample else 1)

    def noise_gain(self, trials: int = 8, seed: int = 99) -> float:
        """Mean |FrFT|^2 of unit-power white noise, over the orders (about 1: the transform is near unitary)."""
        rng = np.random.default_rng(seed)
        acc = []
        for a in self.orders():
            for _ in range(trials):
                w = (rng.standard_normal(self.n) + 1j * rng.standard_normal(self.n)) / np.sqrt(2)
                acc.append(np.mean(np.abs(frft(w, a, self.oversample)) ** 2))
        return float(np.mean(acc))

    def threshold(self, noise_power: float = 1.0) -> float:
        """Amplitude threshold for ``pfa`` over all cells, taking each cell's magnitude as Rayleigh."""
        if not hasattr(self, "_gain"):
            self._gain = self.noise_gain()
        sv2 = noise_power * self._gain
        return float(np.sqrt(-sv2 * np.log(1 - (1 - self.pfa) ** (1 / self.cells()))))

    def statistic(self, x) -> tuple:
        """Largest FrFT magnitude over the orders, and the order index and sample where it is."""
        best, where = -1.0, (0, 0)
        for i, a in enumerate(self.orders()):
            z = np.abs(frft(x, a, self.oversample))
            j = int(np.argmax(z))
            if z[j] > best:
                best, where = float(z[j]), (i, j)
        return best, where


def detect(x, det: Detector, noise_power: float = 1.0) -> bool:
    return det.statistic(x)[0] > det.threshold(noise_power)


def pd_curve(det: Detector, snr_db, trials: int = 200, rate_hz_s=None, fc_hz=None, seed: int = 0) -> np.ndarray:
    """Probability of detection against per-sample SNR (dB) by Monte Carlo, unit-power noise. A chirp of
    ``rate_hz_s`` at ``fc_hz`` when given; otherwise a random rate from the detector's set and a random centre in
    the band the chirp fits in."""
    rng = np.random.default_rng(seed)
    thr = det.threshold(1.0)
    out = []
    bw = None
    for s in np.atleast_1d(snr_db):
        amp = 10 ** (s / 20)
        hits = 0
        for _ in range(trials):
            r = rate_hz_s if rate_hz_s is not None else float(rng.choice(det.rates_hz_s))
            bw = abs(r) * det.n / det.fs_hz
            f = fc_hz if fc_hz is not None else float(rng.uniform(-(det.fs_hz - bw) / 2, (det.fs_hz - bw) / 2))
            w = (rng.standard_normal(det.n) + 1j * rng.standard_normal(det.n)) / np.sqrt(2)
            x = lfm(det.n, det.fs_hz, r, f, amp) + w
            hits += det.statistic(x)[0] > thr
        out.append(hits / trials)
    del bw
    return np.array(out)


def worst_centre(rate_hz_s: float, n: int, fs_hz: float, oversample: bool = False, near_hz: float = 0.0) -> float:
    """A centre frequency (near ``near_hz``) whose projection falls halfway between fractional-domain samples:
    the worst case for the peak."""
    du = np.sqrt(n)
    step = 1 / (2 * du) if oversample else 1 / du
    alpha = matched_order(rate_hz_s, n, fs_hz) * np.pi / 2
    u0 = projected_u(near_hz, rate_hz_s, n, fs_hz)
    u = (np.floor(u0 / step) + 0.5) * step
    return float(u / np.sin(alpha) * fs_hz / np.sqrt(n))


# ------------------------------------------------------------------------------------------- scanning
@dataclass
class Hit:
    start: int                       # first sample of the block
    statistic: float
    threshold: float
    rate_hz_s: float
    fc_hz: float                     # centre frequency at the block centre, from where the peak landed


def scan(x, fs_hz: float, det: Detector, step: int | None = None, noise_power: float | None = None) -> list:
    """Run the detector over blocks of ``det.n`` samples (every ``step``); noise power from the median power if
    not given. Each hit has the matched rate and the centre frequency its peak position implies."""
    x = np.asarray(x, complex)
    n = det.n
    step = step or n
    npw = noise_power if noise_power is not None else float(np.median(np.abs(x) ** 2) / np.log(2))
    thr = det.threshold(npw)
    out = []
    for s0 in range(0, len(x) - n + 1, step):
        stat, (i, j) = det.statistic(x[s0:s0 + n])
        if stat > thr:
            r = det.rates_hz_s[i]
            alpha = det.orders()[i] * np.pi / 2
            ns = n * (2 if det.oversample else 1)
            u = (j - ns // 2) / (np.sqrt(n) * (2 if det.oversample else 1))
            fc = u / np.sin(alpha) * fs_hz / np.sqrt(n)
            out.append(Hit(s0, stat, thr, float(r), float(fc)))
    return out


def figure(n: int = 1024, fs_hz: float = 1024e6, rates=None, pfa: float = 1e-4, trials: int = 150, seed: int = 0):
    """Three panels: the FrFT plane of a chirp in noise, peak loss against centre frequency (model, decimated,
    oversampled), and probability of detection against SNR for both detectors, worst case and random."""
    import matplotlib.pyplot as plt

    rates = rates or tuple(r * 1e12 for r in range(-64, 65, 8))
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.6))
    rng = np.random.default_rng(seed)
    beta = 40e12
    x = lfm(n, fs_hz, beta, 150e6, 10 ** (-6 / 20))
    x = x + (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    orders = np.linspace(0.9, 1.1, 81)
    plane = np.array([20 * np.log10(np.abs(frft(x, a)) + 1e-9) for a in orders])
    u = (np.arange(n) - n // 2) / np.sqrt(n)
    a = ax[0]
    a.imshow(plane, aspect="auto", origin="lower", extent=[u[0], u[-1], orders[0], orders[-1]], cmap="magma",
             vmin=plane.max() - 25, vmax=plane.max())
    a.axhline(matched_order(beta, n, fs_hz), color="w", lw=0.6, ls=":")
    a.set_xlabel("fractional-domain position (normalised)")
    a.set_ylabel("FrFT order")
    a.set_title("A 40 MHz/us chirp at -6 dB SNR: energy gathers at one order", fontsize=10, loc="left")

    a = ax[1]
    b2 = 50e12
    fc = np.linspace(100e6, 104e6, 1600)            # a few cycles of the loss; it repeats across the band
    a.plot(fc / 1e6, peak_loss(fc, b2, n, fs_hz), color="0.5", lw=2.5, label="model, N samples")
    a.plot(fc / 1e6, peak_loss(fc, b2, n, fs_hz, True), color="#7cb342", lw=2.5, label="model, 2N samples")
    a0 = matched_order(b2, n, fs_hz)
    sub = fc[::20]
    a.plot(sub / 1e6, [np.abs(frft(lfm(n, fs_hz, b2, f), a0)).max() / np.sqrt(n) for f in sub], ".", color="k",
           ms=4, label="computed, N")
    a.plot(sub / 1e6, [np.abs(frft(lfm(n, fs_hz, b2, f), a0, True)).max() / np.sqrt(n) for f in sub], ".",
           color="#33691e", ms=4, label="computed, 2N")
    a.axhline(np.sinc(0.5), color="0.5", lw=0.6, ls=":")
    a.axhline(np.sinc(0.25), color="#7cb342", lw=0.6, ls=":")
    a.set_ylim(0.55, 1.03)
    a.set_xlabel("chirp centre frequency (MHz)")
    a.set_ylabel("peak / ideal")
    a.legend(fontsize=7, loc="lower left")
    a.set_title("Peak loss at the matched order (50 MHz/us)", fontsize=10, loc="left")

    a = ax[2]
    snr = np.arange(-20, -9, 1.0)
    for ov, col in ((False, "0.35"), (True, "#2e7d32")):
        d = Detector(n, fs_hz, rates, ov, pfa)
        rnd = pd_curve(d, snr, trials, seed=seed + 1)
        bw = 64e12
        wc = pd_curve(d, snr, trials, bw, worst_centre(bw, n, fs_hz, ov, near_hz=fs_hz / 4), seed=seed + 2)
        lab = "2N (oversampled)" if ov else "N"
        a.plot(snr, rnd, "-o", ms=3, color=col, label=f"{lab}, random rate and centre")
        a.plot(snr, wc, "--", color=col, label=f"{lab}, worst-case centre")
    a.set_xlabel("SNR per sample (dB)")
    a.set_ylabel("probability of detection")
    a.set_ylim(-0.02, 1.02)
    a.legend(fontsize=7, loc="upper left")
    a.set_title(f"Amplitude detector, {len(rates)} orders, Pfa {pfa:g}, {trials} trials", fontsize=10, loc="left")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------------- command
def rates_arg(text: str):
    if ":" in text:
        a, b, c = (float(v) for v in text.split(":"))
        return tuple(r * 1e12 for r in np.arange(a, c + b / 2, b))
    return tuple(float(v) * 1e12 for v in text.split(","))


def command(args) -> None:
    import sys

    import matplotlib.pyplot as plt
    F = sys.modules[__name__]
    rates = rates_arg(args.rates)
    if args.input:
        from .. import recordings
        rec = recordings.read(args.input, fmt=args.fmt)
        fs = args.fs_mhz * 1e6 if args.fs_mhz else rec.sample_rate
        if not fs:
            raise SystemExit("give --fs-mhz: the file doesn't say its sample rate")
        det = F.Detector(args.block, fs, rates, not args.plain, args.pfa)
        hits = F.scan(rec.x[0], fs, det)
        print(f"{rec.samples} samples at {fs / 1e6:g} MHz, {args.block}-sample blocks, {len(rates)} chirp rates, "
              f"{'2N' if not args.plain else 'N'} outputs: {len(hits)} detections")
        for h in hits[:50]:
            print(f"  {h.start / fs * 1e6:10.2f} us  {h.rate_hz_s / 1e12:+6.1f} MHz/us  centre {h.fc_hz / 1e6:+8.2f} MHz"
                  f"  ({h.statistic / h.threshold:.2f} x threshold)")
        if len(hits) > 50:
            print(f"  ... {len(hits) - 50} more")
        return
    n, fs = args.block, (args.fs_mhz or 1024.0) * 1e6
    b = 64e12
    print(f"{n} samples at {fs / 1e6:g} MHz ({n / fs * 1e6:g} us), {len(rates)} chirp rates")
    print(f"worst-case peak: {np.sinc(0.5):.3f} of ideal with N outputs, {np.sinc(0.25):.3f} with 2N "
          f"(+{20 * np.log10(np.sinc(0.25) / np.sinc(0.5)):.1f} dB)")
    print(f"for {b / 1e12:g} MHz/us the worst centre near {fs / 4e6:g} MHz is "
          f"{F.worst_centre(b, n, fs, False, fs / 4) / 1e6:.2f} MHz (N) and "
          f"{F.worst_centre(b, n, fs, True, fs / 4) / 1e6:.2f} MHz (2N)")
    fig = F.figure(n, fs, rates, args.pfa, args.trials)
    fig.savefig(args.out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {args.out}")
