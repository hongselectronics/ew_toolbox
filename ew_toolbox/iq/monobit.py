"""Monobit receiver model: an FFT receiver with no multipliers, and how many signals it can hold at once.

A monobit receiver digitizes with one or two bits and replaces the Fourier
kernel ``exp(-j 2 pi k n / N)`` by the nearest of four values ``1, -j, -1, j``.
Every product in the transform becomes a sign change or a swap of real and
imaginary parts, so a whole FFT fits in adders and runs at gigasamples per
second. It reports several signals that are present at the same time, which an
instantaneous-frequency receiver cannot. The price is paid in *instantaneous
dynamic range*: a hard limiter and a square-wave kernel both turn one strong
signal into a family of spurs, and a second signal is only believable if it
stands above them.

This module is a software model of that receiver family, built to measure the
price:

* :func:`quantize` - an n-bit converter on I and Q (1 bit is a hard limiter).
* :func:`kernel_matrix` - the exact kernel, the four-point "monobit" kernel and
  the eight-point "tribit" kernel (``+-1, +-j, +-1 +-j``).
* :func:`frame_spectra`, :func:`pick_peaks` - short transforms on a sliding
  frame and the N strongest bins of each frame, found the way the hardware
  does: take the largest, blank it and its neighbours, repeat.
* :func:`detect_pulses_monobit` - track the reported bins from frame to frame
  and turn each run into a pulse descriptor word, in the same form as
  :func:`ew_toolbox.iq.detect_pulses`.
* :func:`tone_spurs`, :func:`two_signal_test`, :func:`capacity_test` - the
  measurements: spur levels of one tone against theory, how much weaker a second
  signal may be, and how many equal signals are all reported correctly.

Why the spurs sit where they do. A hard limiter turns the phasor
``exp(j phi)`` into the square-wave phasor ``sign(cos phi) + j sign(sin phi)``,
whose Fourier series has terms at 1, -3, 5, -7, ... times the frequency with
amplitudes 1, 1/3, 1/5, 1/7, ...: the third harmonic is 9.5 dB down, the fifth
14 dB. The four-point kernel is the same square wave on the other side of the
product, so bin k also answers to inputs at -3k and 5k at the same levels.

References: D. S. K. Pok, C.-I. H. Chen, J. J. Schamus, C. T. Montgomery and
J. B. Y. Tsui, "Chip design for monobit receiver," IEEE Trans. Microwave Theory
Tech. 45(12), 1997; J. Grajal et al., "Analysis and characterization of a
monobit receiver for electronic warfare," IEEE Trans. Aerosp. Electron. Syst.
39(1), 2003; J. Tsui, *Digital Techniques for Wideband Receivers*, 2nd ed.,
SciTech, 2004. The staged architecture (shift register, monobit FFT, magnitude,
sort and track up to eight signals) follows J. D. Pelan, "Modular multi-signal
tracking pulse descriptor word (PDW) generator with field programmable gate
array (FPGA) implementation," M.S. thesis, Wright State University, 2016,
which reports that its monobit FFT falls short with more than two signals.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..deinterleave.pdw import PDWs

KERNELS = ("exact", "monobit", "tribit")


@dataclass
class MonobitConfig:
    nfft: int = 64                   # frame length in samples (the receiver's time resolution)
    hop: int = 8                     # frame advance in samples
    adc_bits: int = 2                # bits per rail; 1 = hard limiter, 0 = no quantization
    kernel: str = "monobit"          # one of KERNELS
    window: str = "rect"             # "rect" or "hann" (a window needs multipliers; for comparison)
    n_signals: int = 4               # bins reported per frame at most
    guard_bins: int = 1              # bins blanked either side of a reported bin
    second_db: float = 5.0           # a further bin is reported only within this many dB of the frame's strongest
    threshold_db: float = 12.0       # the strongest bin must exceed its frame's noise level by this much
    min_frames: int | None = None    # a run of reports shorter than this is not a pulse (default: half a frame length)
    agc: str = "capture"             # converter full scale: the capture's peak, or each frame's own peak ("frame")
    ear_db: float = 6.0              # a run this much weaker than a pulse, at one of that pulse's edges, is its transient
    drop_coincident: bool = False    # also drop a weaker run inside a stronger pulse that starts or ends with it

    def __post_init__(self) -> None:
        if self.kernel not in KERNELS:
            raise ValueError(f"kernel must be one of {KERNELS}")
        if self.window not in ("rect", "hann"):
            raise ValueError("window must be 'rect' or 'hann'")
        if self.min_frames is None:
            self.min_frames = max(2, self.nfft // (2 * self.hop))

    @classmethod
    def preset(cls, name: str, **kw) -> MonobitConfig:
        """Named receivers, from most to least hardware:

        ``fft``       no quantization, exact kernel, Hann window: a conventional FFT receiver
        ``fft-rect``  the same with no window
        ``2bit-fft``  2-bit converter, exact kernel
        ``tribit``    2-bit converter, eight-point kernel
        ``monobit``   2-bit converter, four-point kernel
        ``limiter``   1-bit converter (a hard limiter), four-point kernel

        The 2-bit receivers set their gain frame by frame, the best case for them. ``second_db`` is set
        to what each can support (see :func:`two_signal_test`). Receivers that report a second signal
        9 dB or more down blank two bins either side of a peak, not one: with no window the spectrum of
        a carrier halfway between two bins is only 9.6 dB down a bin and a half away.
        """
        base = {"fft": dict(adc_bits=0, kernel="exact", window="hann", guard_bins=2, second_db=30.0),
                "fft-rect": dict(adc_bits=0, kernel="exact", guard_bins=2, second_db=11.0),
                "2bit-fft": dict(adc_bits=2, kernel="exact", agc="frame", guard_bins=2, second_db=9.0),
                "tribit": dict(adc_bits=2, kernel="tribit", agc="frame", guard_bins=2, second_db=9.0),
                "monobit": dict(adc_bits=2, kernel="monobit", agc="frame", second_db=5.0),
                "limiter": dict(adc_bits=1, kernel="monobit", second_db=2.0)}
        if name not in base:
            raise ValueError(f"preset must be one of {sorted(base)}")
        return cls(**{**base[name], **kw})


PRESETS = ("fft", "fft-rect", "2bit-fft", "tribit", "monobit", "limiter")


# ---------------------------------------------------------------------------
# Converter and transform
# ---------------------------------------------------------------------------

def quantize(x, bits: int, full_scale: float | None = None) -> np.ndarray:
    """Quantize I and Q separately with a uniform ``bits``-bit converter (mid-rise, clipping at full scale).

    One bit keeps only the signs. Two bits put the thresholds at 0 and at half of full scale either
    side. ``full_scale`` defaults to the largest |I| or |Q| in ``x``: gain set so the strongest signal just fits.
    ``bits = 0`` returns ``x`` unchanged. Output is in units of one step.
    """
    x = np.asarray(x, dtype=np.complex64)
    if bits <= 0:
        return x
    if bits == 1:
        return (np.where(x.real >= 0, 0.5, -0.5) + 1j * np.where(x.imag >= 0, 0.5, -0.5)).astype(np.complex64)
    fs = float(max(np.abs(x.real).max(), np.abs(x.imag).max())) if full_scale is None else float(full_scale)
    step = 2.0 * max(fs, 1e-30) / 2 ** bits
    top = 2 ** (bits - 1) - 1

    def rail(v):
        return np.clip(np.floor(v / step), -top - 1, top) + 0.5

    return (rail(x.real) + 1j * rail(x.imag)).astype(np.complex64)


def kernel_matrix(nfft: int, kind: str = "monobit") -> np.ndarray:
    """K[k, n], the value used for ``exp(-j 2 pi k n / nfft)``; bins in FFT order.

    ``monobit``: the nearest of 1, -j, -1, j. ``tribit``: the nearest in angle of the eight values
    +-1, +-j, +-1 +-j (the diagonal ones are sqrt(2) long, which costs no multiplier).
    """
    k, n = np.meshgrid(np.arange(nfft), np.arange(nfft), indexing="ij")
    turns = (k * n % nfft) / nfft                                   # exact fraction of a turn, 0 <= turns < 1
    if kind == "exact":
        return np.exp(-2j * np.pi * turns).astype(np.complex64)
    if kind == "monobit":
        q = np.floor(turns * 4 + 0.5).astype(int) % 4
        return np.array([1, -1j, -1, 1j], dtype=np.complex64)[q]
    if kind == "tribit":
        q = np.floor(turns * 8 + 0.5).astype(int) % 8
        return np.array([1, 1 - 1j, -1j, -1 - 1j, -1, -1 + 1j, 1j, 1 + 1j], dtype=np.complex64)[q]
    raise ValueError(f"kernel must be one of {KERNELS}")


def frame_spectra(x, cfg: MonobitConfig, full_scale: float | None = None, block: int = 16384):
    """Bin powers |X|^2 of every frame, shape (frames, nfft) in FFT bin order, and the frames' first samples.

    The power is I^2 + Q^2 with no square root, as the hardware computes it. With ``cfg.agc == "frame"``
    each frame is converted at its own full scale (its largest |I| or |Q|); otherwise the whole
    capture shares ``full_scale`` (default: the capture's peak).
    """
    x = np.asarray(x, dtype=np.complex64)
    n_frames = (x.size - cfg.nfft) // cfg.hop + 1
    if n_frames <= 0:
        return np.zeros((0, cfg.nfft), np.float32), np.zeros(0, int)
    per_frame = cfg.agc == "frame" and cfg.adc_bits >= 2 and full_scale is None
    src = x if per_frame else quantize(x, cfg.adc_bits, full_scale)
    view = np.lib.stride_tricks.sliding_window_view(src, cfg.nfft)[::cfg.hop][:n_frames]
    win = np.hanning(cfg.nfft + 1)[:-1].astype(np.float32) if cfg.window == "hann" else None
    kern = None if cfg.kernel == "exact" else kernel_matrix(cfg.nfft, cfg.kernel).T
    top = 2 ** (max(cfg.adc_bits, 1) - 1) - 1
    power = np.empty((n_frames, cfg.nfft), np.float32)
    for i in range(0, n_frames, block):
        f = view[i:i + block]
        if per_frame:
            step = 2.0 * np.maximum(np.maximum(np.abs(f.real).max(axis=1), np.abs(f.imag).max(axis=1)), 1e-30) / 2 ** cfg.adc_bits
            f = ((np.clip(np.floor(f.real / step[:, None]), -top - 1, top) + 0.5)
                 + 1j * (np.clip(np.floor(f.imag / step[:, None]), -top - 1, top) + 0.5)).astype(np.complex64)
        if win is not None:
            f = f * win
        spec = np.fft.fft(f, axis=1) if kern is None else f @ kern
        power[i:i + block] = spec.real ** 2 + spec.imag ** 2
    return power, np.arange(n_frames) * cfg.hop


def pick_peaks(power: np.ndarray, n_signals: int, guard_bins: int = 1):
    """The ``n_signals`` strongest bins of each frame, strongest first: (bins, powers), each (frames, n_signals).

    Found as the hardware sorts them: take the largest bin, blank it and ``guard_bins`` either side
    (circularly), and repeat. Blanked-out slots report power 0.
    """
    p = np.array(power, dtype=np.float32, copy=True)
    m, n = p.shape
    rows = np.arange(m)
    bins, vals = np.zeros((m, n_signals), int), np.zeros((m, n_signals), np.float32)
    for s in range(n_signals):
        b = np.argmax(p, axis=1)
        bins[:, s], vals[:, s] = b, p[rows, b]
        for d in range(-guard_bins, guard_bins + 1):
            p[rows, (b + d) % n] = 0.0
    return bins, vals


def frame_reports(power: np.ndarray, cfg: MonobitConfig):
    """What the receiver reports frame by frame: (bins, powers, reported), each (frames, n_signals), and each
    frame's noise level.

    The strongest bin is reported if it clears that frame's noise level by ``threshold_db``; further bins
    only if they are also within ``second_db`` of the strongest. The noise level is taken from the frame
    itself (:func:`noise_level`), so the test does not depend on the gain, on the noise power, or on how
    a limiter or a frame-by-frame gain control has rescaled the frame.
    """
    floor = noise_level(power)
    bins, vals = pick_peaks(power, cfg.n_signals, cfg.guard_bins)
    ok = vals >= vals[:, :1] * 10 ** (-cfg.second_db / 10)
    ok &= (vals[:, :1] >= floor[:, None] * 10 ** (cfg.threshold_db / 10)) & (vals > 0)
    return bins, vals, ok, floor


def noise_level(power: np.ndarray) -> np.ndarray:
    """Mean noise power per bin in each frame, from the median over the frame's bins (mean = median / ln 2 for
    an exponential distribution). Valid while signals and their sidelobes fill fewer than half of the bins."""
    return np.median(power, axis=1) / np.log(2.0) if power.size else np.zeros(len(power))


# ---------------------------------------------------------------------------
# Pulses
# ---------------------------------------------------------------------------

@dataclass
class MonobitInfo:
    bin_hz: float
    frame_s: float
    hop_s: float
    noise_db: float                 # typical noise power per bin, dB (arbitrary reference)
    n_frames: int
    n_reports: int                  # bins reported over all frames
    n_tracks: int                   # runs of reports, before the minimum length is applied
    reports_per_frame: np.ndarray   # histogram: frames that reported 0, 1, 2, ... bins


def _offset(a_lo: float, a_mid: float, a_hi: float, window: str) -> float:
    """Frequency offset in bins from the peak bin, from the amplitudes of the peak and its two neighbours."""
    if a_mid <= 0:
        return 0.0
    hi = a_hi >= a_lo
    r = (a_hi if hi else a_lo) / a_mid
    d = r / (1.0 + r) if window == "rect" else (2.0 * r - 1.0) / (r + 1.0)
    return float(np.clip(d, 0.0, 0.5) * (1 if hi else -1))


def _half_fill_error(delta: float) -> float:
    """With no window, a tone ``delta`` bins off centre reaches half its final amplitude when the frame is
    ``asin(sin(pi delta) / 2) / (pi delta)`` full, not half full. Returns 0.5 minus that fraction."""
    d = abs(delta)
    return 0.0 if d < 1e-3 else 0.5 - float(np.arcsin(0.5 * np.sin(np.pi * d)) / (np.pi * d))


def detect_pulses_monobit(iq, fs: float, cfg: MonobitConfig | None = None,
                          full_scale: float | None = None) -> tuple[PDWs, MonobitInfo]:
    """Monobit-style receiver: complex baseband in, PDWs out.

    Per frame the strongest bin is reported if it clears the frame's noise level by ``threshold_db``, and
    up to ``n_signals - 1`` more if they are within ``second_db`` of it. Reports in the same or an
    adjacent bin on consecutive frames form a run; a run is one pulse. Arrival time and width are
    the instants where the bin's amplitude crosses half of the level next to that edge, interpolated
    between frames, so they are good to a fraction of the hop. A frame that straddles a pulse's edge
    holds a truncated tone, whose spectrum is wide: weaker runs that lie wholly at an edge of a
    stronger pulse are dropped as its transients. ``drop_coincident`` goes further and drops any weaker
    run inside a stronger pulse that shares one of its edges, as a spur does. It is off by default: on
    dense scenes it removes more true pulses than spurs.

    Two limits come with the method. A pulse shorter than one frame is detected, but its width reads
    as the frame length. And a hard limiter normalizes its input, so the strongest possible bin is
    only ``10 log10(nfft)`` dB above the noise level whatever the signal's strength: ``threshold_db``
    must leave room under that. With one or two bits the amplitude is only a rough guide.
    """
    cfg = cfg or MonobitConfig()
    x = np.asarray(iq, dtype=np.complex64)
    x = x - x.mean()                                               # the receiver's DC offset
    power, start = frame_spectra(x, cfg, full_scale)
    n_frames, n = power.shape
    info = MonobitInfo(fs / cfg.nfft, cfg.nfft / fs, cfg.hop / fs, -np.inf, n_frames, 0, 0, np.zeros(cfg.n_signals + 1, int))
    if n_frames == 0:
        return PDWs.empty(), info
    bins, vals, ok, floor = frame_reports(power, cfg)
    info.noise_db = 10 * np.log10(max(float(np.median(floor)), 1e-30))
    info.n_reports = int(ok.sum())
    info.reports_per_frame = np.bincount(ok.sum(axis=1), minlength=cfg.n_signals + 1)

    # Runs: a report continues the run that reported the same or an adjacent bin on the previous frame.
    live: dict[int, list] = {}                                     # last bin -> [first frame, last frame, bins]
    runs = []
    for m in np.nonzero(ok.any(axis=1))[0]:
        for b in [k for k, r in live.items() if r[1] < m - 1]:
            runs.append(live.pop(b))
        for b in bins[m][ok[m]]:
            key = next((k for k in (b, (b - 1) % n, (b + 1) % n) if k in live and live[k][1] < m), None)
            r = [m, m, []] if key is None else live.pop(key)
            r[1] = m
            r[2].append(int(b))
            live[int(b)] = r
    runs.extend(live.values())
    info.n_tracks = len(runs)

    centre = (start + cfg.nfft / 2.0) / fs                         # time of each frame's centre
    hop_s, span = cfg.hop / fs, max(cfg.nfft // cfg.hop, 1)        # span: frames per frame length
    gain = cfg.nfft * (0.5 if cfg.window == "hann" else 1.0)
    rows = []
    for m0, m1, rb in runs:
        if m1 - m0 + 1 < cfg.min_frames:
            continue
        b = int(np.bincount(rb).argmax())
        first = max(m0 - 2 * span, 0)
        a = np.sqrt(power[first:m1 + 2 * span + 1, b])
        i0, i1 = m0 - first, m1 - first

        def level(lo: int, hi: int) -> float:
            """Median amplitude over frames lo..hi-1 of the run; the run's maximum when that range is empty."""
            lo, hi = max(lo, i0), min(hi, i1 + 1)
            return float(np.median(a[lo:hi])) if hi > lo else float(a[i0:i1 + 1].max())

        # Each edge is timed against the level next to it, not the pulse's overall level: a limiter or a gain
        # control rescales the frame when another signal comes or goes, so levels far apart are not comparable.
        half = 0.5 * level(i0 + span // 2, i0 + span // 2 + span)
        i = i0
        while i > max(i0 - span, 0) and a[i - 1] >= half:
            i -= 1
        while i < i1 and a[i] < half:
            i += 1
        t_on = centre[first + i] - hop_s * ((a[i] - half) / (a[i] - a[i - 1]) if i > 0 and a[i] > a[i - 1] >= 0 and a[i] >= half else 0.0)
        half = 0.5 * level(i1 - span // 2 - span + 1, i1 - span // 2 + 1)
        j = i1
        while j < min(i1 + span, a.size - 1) and a[j + 1] >= half:
            j += 1
        while j > i and a[j] < half:
            j -= 1
        t_off = centre[first + j] + hop_s * ((a[j] - half) / (a[j] - a[j + 1]) if j < a.size - 1 and a[j] > a[j + 1] and a[j] >= half else 0.0)
        top = np.arange(first + i, first + j + 1)
        plateau = level(i0 + span // 2, i1 - span // 2 + 1)
        mean = [float(np.sqrt(power[top, (b + d) % n].mean())) for d in (-1, 0, 1)]
        delta = _offset(*mean, cfg.window)                            # how far the carrier is from the bin's centre
        k = (b + delta + n / 2) % n - n / 2                           # signed bin number, with the fractional part
        # A carrier between two bins reads low (scalloping), and with no window its bin fills faster at first:
        # the half-amplitude point comes before the frame is half full. Both follow from delta.
        early = _half_fill_error(delta) * cfg.nfft / fs if cfg.window == "rect" else 0.0
        t_on, t_off = t_on + early, t_off - early
        shape = np.sinc(delta) / (1.0 - delta ** 2 if cfg.window == "hann" else 1.0)
        rows.append((t_on, k * fs / n, max(t_off - t_on, hop_s), 20 * np.log10(max(plateau / (gain * shape), 1e-12))))
    if not rows:
        return PDWs.empty(), info
    r = np.array(rows)
    t_on, t_off, amp = r[:, 0], r[:, 0] + r[:, 2], r[:, 3]
    keep = np.zeros(len(r), bool)
    frame = cfg.nfft / fs
    for i in np.argsort(-amp):                                     # strongest first
        k = np.flatnonzero(keep)
        if cfg.drop_coincident:                                    # a spur lives and dies with the pulse that makes it
            inside = (t_on[i] > t_on[k] - frame) & (t_off[i] < t_off[k] + frame)
            if (inside & ((np.abs(t_on[i] - t_on[k]) < frame) | (np.abs(t_off[i] - t_off[k]) < frame))).any():
                continue
        k = k[amp[k] - amp[i] >= cfg.ear_db]
        at_start = (t_on[i] > t_on[k] - frame) & (t_off[i] < t_on[k] + frame)
        at_end = (t_on[i] > t_off[k] - frame) & (t_off[i] < t_off[k] + frame)
        keep[i] = not (at_start | at_end).any()
    return PDWs(r[keep, 0], r[keep, 1], r[keep, 2], r[keep, 3]).sorted(), info


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------

def _spectra_of_frames(frames: np.ndarray, cfg: MonobitConfig) -> np.ndarray:
    """Bin powers of independent test frames (each one converted at its own full scale)."""
    one = replace(cfg, hop=cfg.nfft, agc="frame")
    return frame_spectra(np.asarray(frames, dtype=np.complex64).reshape(-1), one)[0]


def _tones(rng, n: int, n_frames: int, bins: np.ndarray, amps_db, snr_db: float | None) -> np.ndarray:
    """Frames holding tones at ``bins`` (frames x tones, in bins) with random phases, plus noise ``snr_db`` below 0 dB."""
    t = np.arange(n)
    ph = rng.uniform(0, 2 * np.pi, (n_frames, bins.shape[1], 1))
    amp = 10 ** (np.asarray(amps_db, dtype=float)[None, :, None] / 20)
    x = np.sum(amp * np.exp(1j * (2 * np.pi * bins[:, :, None] * t / n + ph)), axis=1)
    if snr_db is not None:
        sig = 10 ** (-snr_db / 20) / np.sqrt(2)
        x = x + sig * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))
    return x


def _random_bins(rng, n: int, n_frames: int, k: int, min_sep: float) -> np.ndarray:
    """k frequencies per frame (in bins, not on bin centres), at least ``min_sep`` bins apart (circularly)."""
    out = np.zeros((n_frames, k))
    for i in range(n_frames):
        while True:
            f = rng.uniform(0, n, k)
            d = np.abs(f[:, None] - f[None, :])
            d = np.minimum(d, n - d) + np.eye(k) * n
            if d.min() >= min_sep:
                out[i] = f
                break
    return out


def _all_found(power: np.ndarray, freqs: np.ndarray, guard_bins: int) -> float:
    """Fraction of frames whose k strongest bins are the k signals (each within one bin)."""
    n = power.shape[1]
    b, _ = pick_peaks(power, freqs.shape[1], guard_bins)
    d = np.abs(b[:, :, None] - freqs[:, None, :])
    d = np.minimum(d, n - d)
    return float((d.min(axis=1) <= 1.0).all(axis=1).mean())


def tone_spurs(cfg: MonobitConfig, bin_index: int = 3, snr_db: float | None = None, n_frames: int = 2000, seed: int = 0):
    """Bins of the responses to one on-bin tone and their levels (dB below the tone), strongest first.

    ``snr_db`` adds noise (per sample, against the tone); ``None`` is noise-free, which shows the spurs
    at their theoretical levels: 9.5 dB and 14 dB down for a hard limiter with an exact transform, and
    the same for the four-point kernel with an unquantized input.
    """
    rng = np.random.default_rng(seed)
    x = _tones(rng, cfg.nfft, n_frames, np.full((n_frames, 1), float(bin_index)), [0.0], snr_db)
    p = _spectra_of_frames(x, cfg).mean(axis=0)
    order = np.argsort(-p)
    return order, 10 * np.log10(np.maximum(p[order], 1e-30) / p[order[0]])


def two_signal_test(cfg: MonobitConfig, ratio_db, snr_db: float = 15.0, n_frames: int = 2000, min_sep: float = 4.0,
                    seed: int = 0) -> np.ndarray:
    """Probability that the two strongest reported bins are the two signals, for a second signal ``ratio_db`` weaker.

    Two tones at random frequencies (at least ``min_sep`` bins apart) and random phases in every frame,
    plus noise ``snr_db`` below the stronger tone per sample. The receiver's *instantaneous dynamic
    range* is the largest ratio at which this probability is still high: beyond it a spur of the strong
    signal, a sidelobe of its spectrum or the noise outranks the weak one.
    """
    rng = np.random.default_rng(seed)
    out = []
    for r in np.atleast_1d(ratio_db):
        f = _random_bins(rng, cfg.nfft, n_frames, 2, min_sep)
        x = _tones(rng, cfg.nfft, n_frames, f, [0.0, -float(r)], snr_db)
        out.append(_all_found(_spectra_of_frames(x, cfg), f, cfg.guard_bins))
    return np.array(out)


def capacity_test(cfg: MonobitConfig, counts=(1, 2, 3, 4, 6, 8), snr_db: float = 15.0, n_frames: int = 2000,
                  min_sep: float = 4.0, seed: int = 0) -> np.ndarray:
    """Probability that all of k equal-strength signals are the k strongest reported bins, for each k in ``counts``."""
    rng = np.random.default_rng(seed)
    out = []
    for k in counts:
        f = _random_bins(rng, cfg.nfft, n_frames, k, min_sep)
        x = _tones(rng, cfg.nfft, n_frames, f, np.zeros(k), snr_db)
        out.append(_all_found(_spectra_of_frames(x, cfg), f, cfg.guard_bins))
    return np.array(out)


def dynamic_range_db(cfg: MonobitConfig, snr_db: float = 15.0, level: float = 0.9, ratios=None, n_frames: int = 2000,
                     seed: int = 0) -> float:
    """Instantaneous dynamic range: the amplitude ratio (dB) at which :func:`two_signal_test` falls to ``level``.

    Linear interpolation between the tested ratios (default 0 to 24 dB in 1 dB steps); returns the
    last ratio when the probability never falls that far, and 0 when it starts below ``level``.
    """
    r = np.arange(0.0, 25.0, 1.0) if ratios is None else np.asarray(ratios, dtype=float)
    p = two_signal_test(cfg, r, snr_db, n_frames, seed=seed)
    below = np.nonzero(p < level)[0]
    if below.size == 0:
        return float(r[-1])
    i = int(below[0])
    if i == 0:
        return 0.0
    return float(r[i - 1] + (r[i] - r[i - 1]) * (p[i - 1] - level) / (p[i - 1] - p[i]))
