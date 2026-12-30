"""A digital RF memory and the interrupted-sampling repeater jamming it makes possible.

DRFM: a stored copy of the radar's pulse, kept as quantised phase (or amplitude) samples. A phase DRFM
of ``n`` bits on a tone puts spurs at ``(1 + m 2^n)`` times the tone's frequency, the ``k``-th
``20 log10 |k|`` dB below it (Pace, eq. 2.1): a 2-bit DRFM's worst spur is 9.5 dB down.

Interrupted-sampling repeater jamming (ISRJ): a jammer with one antenna cannot listen and transmit at
once, so it stores a short slice of the pulse, sends it back, stores the next, and so on (Wang et al.
2007; Feng et al. 2017; Tang et al., section 6.4). Against a linear-FM pulse the slicing gate, period
``Ts`` and width ``tw``, is a comb of tones ``k / Ts`` apart with weights ``(tw / Ts) sinc(k tw / Ts)``;
the radar's matched filter turns each tone into a shift of ``k / (mu Ts)`` in delay, so one jammer
draws a row of false targets, the strongest ``tw`` behind the true one.

The slice need not be cut square. Shaping it with a window (Hann, Blackman, flat-top...) turns the comb's weights
into samples of that window's spectrum at ``k / Ts``: a wider, flatter main lobe gives more false targets of more
even strength, at the cost of the energy the window takes off (Liao et al. 2026, a flat-top window on a microwave
photonic jammer). :func:`sampling_window`, :func:`window_spectrum` and the ``window`` argument of :func:`isrj` and
:func:`false_targets` do this.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

C = 299_792_458.0


# ------------------------------------------------------------------------------------------------ pulse
@dataclass
class Chirp:
    """A linear-FM pulse: ``bandwidth_hz`` swept up in ``width_s``, sampled at ``fs_hz`` (complex baseband)."""

    bandwidth_hz: float = 10e6
    width_s: float = 50e-6
    fs_hz: float = 40e6

    @property
    def rate(self) -> float:
        """Chirp rate mu, Hz per second."""
        return self.bandwidth_hz / self.width_s

    @property
    def n(self) -> int:
        return int(round(self.width_s * self.fs_hz))

    def samples(self) -> np.ndarray:
        t = np.arange(self.n) / self.fs_hz - self.width_s / 2
        return np.exp(1j * np.pi * self.rate * t ** 2)

    @property
    def resolution_m(self) -> float:
        return C / (2 * self.bandwidth_hz)


def matched_filter(x, pulse) -> np.ndarray:
    """Pulse compression: correlate ``x`` with the pulse (same length out as in, peak at the echo's start)."""
    x, h = np.asarray(x, complex), np.asarray(pulse, complex)
    n = len(x) + len(h) - 1
    m = 1 << int(np.ceil(np.log2(n)))
    y = np.fft.ifft(np.fft.fft(x, m) * np.conj(np.fft.fft(h, m)))
    return y[: len(x)]


# ------------------------------------------------------------------------------------------------ DRFM
def phase_quantise(x, bits: int) -> np.ndarray:
    """A phase DRFM: keep only the phase, on ``2**bits`` equal steps; unit amplitude out."""
    q = 2 ** bits
    ph = np.angle(np.asarray(x, complex))
    return np.exp(1j * 2 * np.pi / q * np.round(ph * q / (2 * np.pi)))


def amplitude_quantise(x, bits: int, full_scale: float | None = None) -> np.ndarray:
    """An amplitude DRFM: I and Q each on ``2**bits`` levels across +-``full_scale`` (mid-rise)."""
    x = np.asarray(x, complex)
    fs = float(np.max(np.abs(np.r_[x.real, x.imag]))) if full_scale is None else full_scale
    q = 2 ** bits
    step = 2 * fs / q

    def one(v):
        return np.clip((np.floor(v / step) + 0.5) * step, -fs + step / 2, fs - step / 2)

    return one(x.real) + 1j * one(x.imag)


def phase_spurs_dbc(bits: int, orders: int = 4) -> dict:
    """Spurs of an ideal ``bits``-bit phase DRFM on a tone: harmonic ``k = 1 + m 2^bits`` (m != 0) at ``-20 log10|k|`` dBc."""
    out = {}
    for m in range(-orders, orders + 1):
        if m:
            k = 1 + m * 2 ** bits
            out[k] = -20 * np.log10(abs(k))
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def spectrum_dbc(x, window: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Power spectrum in dB relative to its peak, with the bin frequencies in cycles per sample (FFT order shifted)."""
    x = np.asarray(x, complex)
    w = np.blackman(len(x)) if window else np.ones(len(x))
    s = np.abs(np.fft.fftshift(np.fft.fft(x * w))) ** 2
    f = np.fft.fftshift(np.fft.fftfreq(len(x)))
    return f, 10 * np.log10(s / s.max() + 1e-30)


# ------------------------------------------------------------------------------------------------ ISRJ
# Generalised cosine windows: w(t) = sum_l (-1)^l A_l cos(2 pi l t / tau) on 0 <= t <= tau. The flat-top
# coefficients are the usual five-term set (as in Liao et al. 2026, eq. 14).
COSINE_WINDOWS = {
    "rect": (1.0,),
    "hann": (0.5, 0.5),
    "hamming": (0.54, 0.46),
    "blackman": (0.42, 0.5, 0.08),
    "flattop": (0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368),
}


def sampling_window(kind: str, n: int) -> np.ndarray:
    """The slice's ``n`` weights for a generalised cosine window (``rect``, ``hann``, ``hamming``, ``blackman``,
    ``flattop``), sampled at the middle of each sample across the slice."""
    a = COSINE_WINDOWS[kind]
    t = (np.arange(n) + 0.5) / n
    return sum(((-1) ** k) * c * np.cos(2 * np.pi * k * t) for k, c in enumerate(a))


def window_spectrum(kind: str, f_tau) -> np.ndarray:
    """Fourier transform of the window over a slice of unit length, at ``f * tau`` (magnitude; centred window):
    ``A0 sinc(x) + sum_l A_l [sinc(x - l) + sinc(x + l)] / 2``."""
    x = np.asarray(f_tau, float)
    a = COSINE_WINDOWS[kind]
    out = a[0] * np.sinc(x)
    for k, c in enumerate(a[1:], 1):
        out = out + c * 0.5 * (np.sinc(x - k) + np.sinc(x + k))
    return np.abs(out)


def gate(n: int, fs_hz: float, period_s: float, width_s: float, start_s: float = 0.0) -> np.ndarray:
    """The jammer's sampling gate: 1 for ``width_s`` at the start of every ``period_s``, from ``start_s``."""
    i = np.arange(n) - int(round(start_s * fs_hz))                      # whole samples, as isrj() slices them
    p, w = int(round(period_s * fs_hz)), int(round(width_s * fs_hz))
    return ((i >= 0) & (np.mod(i, p) < w)).astype(float)


def isrj(x, fs_hz: float, period_s: float, width_s: float, repeats: int = 1, bits: int | None = None,
         window: str = "rect") -> np.ndarray:
    """Interrupted-sampling repeater jamming of the samples ``x`` the jammer intercepts.

    Each period it stores a slice ``width_s`` long, then sends it back ``repeats`` times in a row (1 is
    direct repeat). ``repeats * width_s`` must fit in the period with the slice itself. With ``bits`` the
    stored slice passes through a phase DRFM of that many bits; ``window`` shapes each slice (see
    :data:`COSINE_WINDOWS`). Returns what the jammer transmits, on the same sample grid (its own delay included).
    """
    x = np.asarray(x, complex)
    w = int(round(width_s * fs_hz))
    p = int(round(period_s * fs_hz))
    if w < 1 or (repeats + 1) * w > p:
        raise ValueError("the slice and its repeats must fit in one sampling period")
    out = np.zeros(len(x), complex)
    shape = sampling_window(window, w)
    for s0 in range(0, len(x), p):
        piece = x[s0:s0 + w] * shape[: len(x[s0:s0 + w])]
        if bits is not None:
            piece = phase_quantise(piece, bits) * np.abs(piece).mean()
        for r in range(1, repeats + 1):
            a = s0 + r * w
            b = min(a + len(piece), len(x))
            if a < len(x):
                out[a:b] += piece[: b - a]
    return out


def false_targets(chirp: Chirp, period_s: float, width_s: float, orders: int = 3, repeats: int = 1,
                  window: str = "rect") -> list[dict]:
    """Where the matched filter puts ISRJ's false targets, and how strong, relative to a full-power true echo.

    The gate's ``k``-th harmonic, ``(tw / Ts) sinc(k tw / Ts)`` of it, is offset ``k / Ts`` in frequency, which a
    linear-FM matched filter reads as a delay ``-k / (mu Ts)``; each repeat ``r`` adds its own delay ``r tw``.
    Amplitudes are of the jamming at the same received power per sample as the echo.
    """
    duty = width_s / period_s
    out = []
    for r in range(1, repeats + 1):
        for k in range(-orders, orders + 1):
            a = duty * float(window_spectrum(window, k * duty))
            if a <= 0:
                continue
            delay = r * width_s - k / (chirp.rate * period_s)
            out.append({"repeat": r, "order": k, "delay_s": delay, "range_m": delay * C / 2, "db": 20 * np.log10(a)})
    return out


def blank_slices(rx, fs_hz: float, threshold: float | None = None, guard_s: float = 0.05e-6) -> tuple[np.ndarray, np.ndarray]:
    """A simple counter to ISRJ: find the stretches where the jamming is on and zero them before pulse compression.

    The repeater's slices are much stronger than the echo and switch on and off abruptly, so the envelope gives
    them away. ``threshold`` defaults to three times the median envelope. Returns the cleaned samples and the
    mask of what was kept. The echo loses the blanked share of its energy; the false targets go with the slices.
    """
    rx = np.asarray(rx, complex)
    env = np.abs(rx)
    k = max(1, int(round(0.1e-6 * fs_hz)))
    smooth = np.convolve(env, np.ones(k) / k, mode="same")
    thr = 3.0 * float(np.median(smooth)) if threshold is None else threshold
    on = smooth > thr
    g = int(round(guard_s * fs_hz))
    if g:
        on = np.convolve(on.astype(float), np.ones(2 * g + 1), mode="same") > 0
    keep = ~on
    return rx * keep, keep


def window_comparison(period_s: float, width_s: float, kinds=("rect", "hann", "blackman", "flattop"),
                      within_db=(3.0, 6.0), orders: int = 60) -> dict:
    """For each window: the false targets' predicted strengths (dB re a full-power repeat, orders ``-orders`` to
    ``orders``), how many lie within each of ``within_db`` of that window's strongest, how much adjacent ones
    differ (mean absolute step in dB among those within the widest margin), and the strongest's level."""
    duty = width_s / period_s
    k = np.arange(-orders, orders + 1)
    out = {}
    for kind in kinds:
        a = duty * window_spectrum(kind, k * duty)
        db = 20 * np.log10(np.maximum(a, 1e-12))
        top = db.max()
        counts = {w: int((db >= top - w).sum()) for w in within_db}
        sel = db >= top - max(within_db)
        idx = np.flatnonzero(sel)
        run = idx[(idx >= idx.min()) & (idx <= idx.max())]
        steps = np.abs(np.diff(db[run])) if run.size > 1 else np.array([0.0])
        out[kind] = {"orders": k, "db": db, "top_db": float(top), "counts": counts, "step_db": float(steps.mean())}
    return out

