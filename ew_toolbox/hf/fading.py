"""HF fading channels: the Watterson model of ITU-R F.1487, for testing anything that listens to HF.

A skywave channel is modelled as two paths of equal mean power, a delay apart, each with a tap gain that fades as a
complex Gaussian process (Rayleigh in amplitude) whose power spectrum is Gaussian. The *frequency spread* is twice
that spectrum's standard deviation, and a *frequency shift* may move it off zero (Watterson, Juroshek and Bensema,
1970; ITU-R F.1487)::

    y(t) = (g1(t) x(t) + g2(t) x(t - tau)) / sqrt(2),   E|g1|^2 = E|g2|^2 = 1

Two paths a delay ``tau`` apart notch the band every ``1 / tau`` Hz; the spread sets how fast the notches move and
how fast the signal fades. The presets are F.1487's Table 1 and the older CCIR 520 names that modem tests still use.

The tap processes are made at a low rate (32 times the spread, at least 64 Hz) by filtering white Gaussian noise with
the Gaussian Doppler filter in the frequency domain, normalised to unit power, and interpolated to the signal's rate.
The delay is applied exactly (also for fractions of a sample) as a linear phase in the frequency domain.

References
----------
* ITU-R F.1487, "Testing of HF modems with bandwidths of up to about 12 kHz using ionospheric channel simulators",
  2000.
* C. C. Watterson, J. R. Juroshek and W. D. Bensema, "Experimental confirmation of an HF channel model," *IEEE
  Trans. Communication Technology*, 18(6), 792-803, 1970.
* CCIR Recommendation 520-2, "Use of high frequency ionospheric channel simulators", 1992.
"""

from __future__ import annotations

import math

import numpy as np

# name: (differential delay in s, frequency spread in Hz), ITU-R F.1487 Table 1 and CCIR 520
CHANNELS = {
    "low-quiet": (0.5e-3, 0.5), "low-moderate": (2e-3, 1.5), "low-disturbed": (6e-3, 10.0),
    "mid-quiet": (0.5e-3, 0.1), "mid-moderate": (1e-3, 0.5), "mid-disturbed": (2e-3, 1.0),
    "mid-disturbed-nvis": (7e-3, 1.0),
    "high-quiet": (1e-3, 0.5), "high-moderate": (3e-3, 10.0), "high-disturbed": (7e-3, 30.0),
    "good": (0.5e-3, 0.1), "moderate": (1e-3, 0.5), "poor": (2e-3, 1.0), "flutter": (0.5e-3, 10.0),
}


def channel(name_or_params) -> tuple:
    """(delay_s, spread_hz) for a preset name or a pair given directly."""
    if isinstance(name_or_params, str):
        try:
            return CHANNELS[name_or_params]
        except KeyError:
            raise ValueError(f"unknown channel {name_or_params!r}; one of {', '.join(CHANNELS)}") from None
    d, s = name_or_params
    return float(d), float(s)


def tap(n: int, fs: float, spread_hz: float, rng=None, shift_hz: float = 0.0) -> np.ndarray:
    """One path's tap gain, ``n`` samples at ``fs``: unit-power complex Gaussian with a Gaussian Doppler spectrum of
    standard deviation ``spread_hz / 2``, centred on ``shift_hz``. A spread of 0 gives a fixed random phase."""
    rng = np.random.default_rng(rng)
    t = np.arange(n) / fs
    if spread_hz <= 0:
        g = np.full(n, np.exp(2j * np.pi * rng.random()), dtype=complex)
        return g * np.exp(2j * np.pi * shift_hz * t)
    fl = max(32.0 * spread_hz, 64.0)                        # low rate for the tap process
    m = int(math.ceil((n / fs) * fl)) + 64
    nfft = 1 << int(math.ceil(math.log2(2 * m)))
    w = rng.standard_normal(nfft) + 1j * rng.standard_normal(nfft)
    f = np.fft.fftfreq(nfft, 1 / fl)
    sigma = spread_hz / 2
    h = np.exp(-f ** 2 / (4 * sigma ** 2))                  # amplitude: power spectrum exp(-f^2 / (2 sigma^2))
    g = np.fft.ifft(np.fft.fft(w) * h)[:m]
    g /= math.sqrt(np.mean(np.abs(g) ** 2))
    tl = np.arange(m) / fl
    out = np.interp(t, tl, g.real) + 1j * np.interp(t, tl, g.imag)
    return out * np.exp(2j * np.pi * shift_hz * t)


def delay(x, delay_s: float, fs: float) -> np.ndarray:
    """``x`` delayed by ``delay_s`` (any fraction of a sample), with zeros shifted in at the start."""
    x = np.asarray(x, dtype=complex)
    n = len(x)
    pad = int(math.ceil(delay_s * fs)) + 8
    nfft = 1 << int(math.ceil(math.log2(n + pad)))
    f = np.fft.fftfreq(nfft, 1 / fs)
    y = np.fft.ifft(np.fft.fft(x, nfft) * np.exp(-2j * np.pi * f * delay_s))[:n]
    y[: int(math.floor(delay_s * fs))] = 0
    return y


def watterson(x, fs: float, ch="moderate", rng=None, shift_hz: float = 0.0, taps: tuple | None = None) -> np.ndarray:
    """``x`` through a two-path Watterson channel (a preset name or ``(delay_s, spread_hz)``). ``taps`` passes in
    the two tap processes instead of drawing them (for repeatable comparisons)."""
    d, s = channel(ch)
    rng = np.random.default_rng(rng)
    x = np.asarray(x, dtype=complex)
    if taps is None:
        taps = (tap(len(x), fs, s, rng, shift_hz), tap(len(x), fs, s, rng, shift_hz))
    g1, g2 = taps
    return (g1 * x + g2 * delay(x, d, fs)) / math.sqrt(2)


def response(fs: float, ch="moderate", seconds: float = 10.0, n_freq: int = 256, band_hz: float = 3000.0,
             frame_s: float = 0.05, rng=None) -> tuple:
    """The channel's frequency response over time: (times, frequencies, |H| in dB). ``H(f, t) = (g1 + g2
    exp(-j 2 pi f tau)) / sqrt(2)``."""
    d, s = channel(ch)
    rng = np.random.default_rng(rng)
    n = int(seconds / frame_s)
    g1, g2 = tap(n, 1 / frame_s, s, rng), tap(n, 1 / frame_s, s, rng)
    f = np.linspace(-band_hz / 2, band_hz / 2, n_freq)
    H = (g1[:, None] + g2[:, None] * np.exp(-2j * np.pi * f[None, :] * d)) / math.sqrt(2)
    return np.arange(n) * frame_s, f, 20 * np.log10(np.abs(H) + 1e-9)


def doppler_spectrum(g, fs: float, nfft: int = 4096) -> tuple:
    """Averaged power spectrum of a tap process: (frequencies, power), normalised to unit area."""
    seg = min(nfft, len(g))
    k = len(g) // seg
    win = np.hanning(seg)
    p = np.zeros(seg)
    for i in range(k):
        p += np.abs(np.fft.fft(g[i * seg:(i + 1) * seg] * win)) ** 2
    f = np.fft.fftshift(np.fft.fftfreq(seg, 1 / fs))
    p = np.fft.fftshift(p)
    return f, p / (p.sum() * (f[1] - f[0]))


# ------------------------------------------------------------------ demo

def run(plots: bool = True, trials: int = 10, seed: int = 1, curves: bool = True):
    """The channels in figures, and the signal identifier's recognition in each. Returns (lines, figures, data)."""
    rng = np.random.default_rng(seed)
    lines = ["Watterson two-path channels (ITU-R F.1487 Table 1, CCIR 520 names):",
             "  name                  delay     spread    notches every   fades about every"]
    for name in ("good", "moderate", "poor", "flutter", "low-disturbed", "high-disturbed"):
        d, s = CHANNELS[name]
        lines.append(f"  {name:20s} {d * 1e3:5.1f} ms  {s:6.1f} Hz   {1 / d:7.0f} Hz       {1 / s:6.2f} s")
    fs = 500.0
    g = tap(int(600 * fs), fs, 1.0, rng)
    f, p = doppler_spectrum(g, fs)
    sigma = math.sqrt(np.sum(f ** 2 * p) * (f[1] - f[0]))
    lines.append(f"\nCheck: a tap with a 1 Hz spread has a Doppler spectrum of standard deviation {sigma:.3f} Hz (0.5 "
                 f"expected); mean power {np.mean(np.abs(g) ** 2):.3f}; |g| below -10 dB {np.mean(np.abs(g) ** 2 < 0.1):.1%} "
                 f"of the time (Rayleigh: {1 - math.exp(-0.1):.1%})")
    data = {"sigma": sigma}
    if curves:
        from ..modclass import identify as I
        snrs = (5, 10, 15, 20, 30)
        rows = {}
        for chn in (None, "good", "moderate", "poor"):
            cv = I.curves(snrs=snrs, trials=trials, seed=seed, channel=chn)
            rows[chn or "white noise"] = cv
        data["curves"] = rows
        lines.append(f"\nSignal identifier, share named right ({trials} trials a point, SNR in the occupied bandwidth):")
        lines.append("  class         " + "".join(f"{k:>16s}" for k in rows))
        lines.append("                " + "".join(f"{'at 10 / 30 dB':>16s}" for _ in rows))
        for c in I.CLASSES:
            cells = "".join(f"{100 * cv[c][10][0] / trials:7.0f} / {100 * cv[c][30][0] / trials:3.0f} %" for cv in rows.values())
            lines.append(f"  {c:13s} {cells}")
    figs = {}
    if plots:
        figs["fading"] = figure(seed)
    return lines, figs, data


def figure(seed: int = 1):
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    fs = 200.0
    t = np.arange(int(20 * fs)) / fs
    for name, col in (("good", "#1c7ed6"), ("poor", "#f08c00"), ("flutter", "#e03131")):
        g = tap(len(t), fs, CHANNELS[name][1], rng)
        ax[0].plot(t, 20 * np.log10(np.abs(g) + 1e-6), color=col, lw=0.9, label=f"{name}, spread {CHANNELS[name][1]:g} Hz")
    ax[0].set_ylim(-35, 10)
    ax[0].set_xlabel("time, s")
    ax[0].set_ylabel("|tap gain|, dB")
    ax[0].legend(fontsize=7.5)
    ax[0].set_title("One path's fading", fontsize=9, loc="left")
    for name, col in (("moderate", "#1c7ed6"), ("poor", "#f08c00")):
        g = tap(int(1200 * 50), 50.0, CHANNELS[name][1], rng)
        f, p = doppler_spectrum(g, 50.0, 2048)
        s = CHANNELS[name][1] / 2
        ax[1].plot(f, p, color=col, lw=1, label=f"{name}: measured")
        ax[1].plot(f, np.exp(-f ** 2 / (2 * s * s)) / (s * math.sqrt(2 * math.pi)), color=col, ls="--", lw=0.8,
                   label=f"{name}: Gaussian, 2 sigma = {CHANNELS[name][1]:g} Hz")
    ax[1].set_xlim(-3, 3)
    ax[1].set_xlabel("Doppler, Hz")
    ax[1].set_ylabel("power density")
    ax[1].legend(fontsize=7.5)
    ax[1].set_title("Doppler spectrum of the tap", fontsize=9, loc="left")
    tt, ff, H = response(8000.0, "poor", seconds=20.0, rng=rng)
    im = ax[2].imshow(H.T, origin="lower", aspect="auto", extent=[tt[0], tt[-1], ff[0], ff[-1]], vmin=-25, vmax=5,
                      cmap="viridis")
    fig.colorbar(im, ax=ax[2], label="|H|, dB")
    ax[2].set_xlabel("time, s")
    ax[2].set_ylabel("frequency in a 3 kHz channel, Hz")
    ax[2].set_title("Poor channel (2 ms, 1 Hz): notches every 500 Hz, moving", fontsize=9, loc="left")
    fig.tight_layout()
    return fig


def command(args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lines, figs, _ = run(trials=args.trials, seed=args.seed, curves=not args.no_curves)
    print("\n".join(lines))
    figs["fading"].savefig(args.out, dpi=120, bbox_inches="tight")
    plt.close(figs["fading"])
    print(f"\nwrote {args.out}")
