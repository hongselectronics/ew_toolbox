"""Keep the last minute of the whole band, and analyse any box on its waterfall after the fact.

A receiver usually lets you identify only what it is tuned to, and only while the signal is on the air. Keeping
every sample of the whole band for a while changes that: a box drawn on the waterfall around a burst that ended
half a minute ago can still be cut out of memory and identified. This follows SignalAssassin (Isaac Gerg,
gergltd.com/signalassassin), which keeps 60 s of the band; no code is taken from it.

* :class:`BandBuffer` is a ring buffer of complex samples, ``seconds`` long, fed block by block from any source
  (a recording, an SDR, an internet receiver). It knows the time of every sample it holds, refuses what has
  already been overwritten, and cuts a box: a stretch of time and a band of frequency, moved to zero, filtered and
  decimated (:func:`ew_toolbox.modclass.identify.cut`).
* :func:`waterfall` is the buffer's spectrogram, for display and for the detector.
* :func:`auto_boxes` finds the boxes by itself: a per-frequency noise floor, a threshold over it, runs of hot bins
  in each frame, and tracks of those runs across frames (the search receiver's tracker, :mod:`.events`), with a
  hang time so that Morse and speech pauses don't split one signal into many.
* :func:`identify_box` hands a box, with some noise either side, to the identifier.

Memory: a buffer holds ``seconds * fs`` complex64 samples, 8 bytes each: one minute at 1 MS/s is 480 MB, at 96
kS/s 46 MB.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .events import Tracker, frame_runs


class BandBuffer:
    """The last ``seconds`` of a band sampled at ``fs``, tuned to ``centre_hz``."""

    def __init__(self, fs: float, seconds: float = 60.0, centre_hz: float = 0.0, t0_s: float = 0.0):
        self.fs = float(fs)
        self.centre_hz = float(centre_hz)
        self.size = int(round(seconds * fs))
        self.data = np.zeros(self.size, np.complex64)
        self.written = 0                 # samples pushed so far
        self.t0_s = float(t0_s)          # time of the first sample ever pushed
        self.lost = 0                    # samples a source said it dropped (gaps are filled with zeros)

    @property
    def seconds(self) -> float:
        return self.size / self.fs

    @property
    def now_s(self) -> float:
        """Time just after the newest sample."""
        return self.t0_s + self.written / self.fs

    @property
    def oldest_s(self) -> float:
        """Time of the oldest sample still held."""
        return self.t0_s + max(0, self.written - self.size) / self.fs

    def push(self, block, lost: int = 0) -> None:
        """Append samples; ``lost`` samples before them were dropped by the source and are held as zeros, so that
        times stay right."""
        if lost:
            self.lost += lost
            self.push(np.zeros(lost, np.complex64))
        b = np.asarray(block, np.complex64)
        if len(b) >= self.size:
            b = b[-self.size:]
            self.written += len(block) - len(b)
        i = self.written % self.size
        k = min(len(b), self.size - i)
        self.data[i:i + k] = b[:k]
        self.data[: len(b) - k] = b[k:]
        self.written += len(b)

    def feed(self, blocks) -> int:
        """Push every block from an iterable (blocks, or (block, lost) pairs); returns how many were pushed."""
        n = 0
        for b in blocks:
            if isinstance(b, tuple):
                self.push(b[0], lost=b[1])
            else:
                self.push(b)
            n += 1
        return n

    def window(self, t0: float, t1: float) -> np.ndarray:
        """Samples from time ``t0`` to ``t1``, oldest first. Raises if any of it has been overwritten or hasn't
        arrived yet."""
        a = int(round((t0 - self.t0_s) * self.fs))
        b = int(round((t1 - self.t0_s) * self.fs))
        first = max(0, self.written - self.size)
        if a < first:
            raise ValueError(f"{t0:.2f} s is gone: the buffer holds {self.oldest_s:.2f} to {self.now_s:.2f} s")
        if b > self.written:
            raise ValueError(f"{t1:.2f} s hasn't arrived: the buffer holds up to {self.now_s:.2f} s")
        idx = np.arange(a, b) % self.size
        return self.data[idx].astype(complex)

    def box(self, t0: float, t1: float, f_lo: float, f_hi: float, guard: float = 1.6) -> tuple:
        """The box from ``t0`` to ``t1`` and ``f_lo`` to ``f_hi`` (Hz from the buffer's centre): (samples moved to
        zero and decimated, their sample rate)."""
        from ..modclass.identify import cut
        x = self.window(t0, t1)
        return cut(x, self.fs, 0.5 * (f_lo + f_hi), f_hi - f_lo, guard)


def waterfall(buf: BandBuffer, nfft: int = 1024, average: int = 8, t0: float | None = None,
              t1: float | None = None) -> tuple:
    """The buffer's spectrogram: (frame times s, frequencies Hz from the centre, power per frame and bin), Hann
    windows half overlapped, ``average`` frames averaged into each row."""
    t0 = buf.oldest_s if t0 is None else t0
    t1 = buf.now_s if t1 is None else t1
    x = buf.window(t0, t1)
    hop = nfft // 2
    m = (len(x) - nfft) // hop
    w = np.hanning(nfft).astype(np.float32)
    rows = []
    for a in range(0, m - average + 1, average):
        seg = np.stack([x[(a + j) * hop:(a + j) * hop + nfft] * w for j in range(average)])
        rows.append(np.mean(np.abs(np.fft.fft(seg, axis=1)) ** 2, axis=0))
    P = np.fft.fftshift(np.array(rows, np.float32), axes=1) / float(np.sum(w ** 2))
    f = np.fft.fftshift(np.fft.fftfreq(nfft, 1 / buf.fs))
    t = t0 + (np.arange(len(rows)) * average + average / 2) * hop / buf.fs + nfft / (2 * buf.fs)
    return t, f, P


@dataclass
class Box:
    t0: float
    t1: float
    f_lo: float
    f_hi: float
    label: str = ""
    confidence: float = 0.0
    summary: str = ""

    @property
    def centre_hz(self) -> float:
        return 0.5 * (self.f_lo + self.f_hi)

    @property
    def width_hz(self) -> float:
        return self.f_hi - self.f_lo


class _WideTracker(Tracker):
    """The search receiver's tracker, with a signal's edges taken as the 10th and 90th percentiles of its per-frame
    edges rather than their medians: one frame of FSK can show a single tone."""

    def _emit(self, tr) -> None:
        f1 = float(np.quantile([e[0] for e in tr.edges.values()], 0.1))
        f2 = float(np.quantile([e[1] for e in tr.edges.values()], 0.9))
        self.events.append(_event(self.times[tr.start], self.times[tr.last], f1, f2))


def _event(t1, t2, f1, f2):
    from .events import Event
    return Event(float(t1), float(t2), float(f1), float(f2))


def auto_boxes(buf: BandBuffer, nfft: int = 1024, average: int = 8, threshold_db: float = 4.0,
               min_s: float = 0.3, hang_s: float = 1.0, min_hz: float | None = None) -> list:
    """Boxes round every signal in the buffer: a noise floor per frequency (the lower quarter over time, from
    which a bin's average power is scaled), bins more than ``threshold_db`` over it, runs of such bins in each row,
    and tracks of runs across rows. A track must last ``min_s``; it ends after ``hang_s`` with nothing."""
    t, f, P = waterfall(buf, nfft, average)
    if len(t) < 3:
        return []
    floor = np.quantile(P, 0.25, axis=0) / 0.85                # the lower quarter of a chi-square(2 average)
    floor = np.convolve(floor, np.ones(9) / 9, "same")         # a smooth floor across frequency
    hot = 10 * np.log10(P / floor[None, :] + 1e-30) > threshold_db
    df = f[1] - f[0]
    min_hz = min_hz if min_hz is not None else 2 * df
    # a pending track gets as long as the hang time to confirm: a sweep visits any one frequency only now and then
    tr = _WideTracker(t, min_up_s=min_s, min_down_s=hang_s, init_timeout_s=max(min_s, hang_s), f_tol_hz=4 * df)
    for k in range(len(t)):
        runs = frame_runs(hot[k], f, gap_bins=3, min_bins=max(1, int(min_hz / df)))
        tr.step(k, runs)
    boxes = []
    for e in tr.finish():
        if e.t2 - e.t1 < min_s:
            continue
        boxes.append(Box(e.t1, e.t2 + (t[1] - t[0]), e.f1 - df, e.f2 + df))
    # a swept signal can leave several tracks: join boxes that overlap in both time and frequency
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if min(a.t1, b.t1) > max(a.t0, b.t0) and min(a.f_hi, b.f_hi) > max(a.f_lo, b.f_lo):
                    boxes[i] = Box(min(a.t0, b.t0), max(a.t1, b.t1), min(a.f_lo, b.f_lo), max(a.f_hi, b.f_hi))
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    # widen each box to where its own long-time average still stands clear of the floor: weak sidebands that no
    # single row shows (AM speech) appear once the whole span is averaged
    taken = [(b.t0, b.t1, b.f_lo, b.f_hi) for b in boxes]
    for bx in boxes:
        rows = (t >= bx.t0) & (t <= bx.t1)
        nav = max(1, int(rows.sum()) * average)
        avg = P[rows].mean(axis=0) / floor
        clear = avg > 1 + max(4 / math.sqrt(nav), 0.25)          # and at least 1 dB: the floor itself is uncertain
        for t0, t1, lo, hi in taken:                               # never into another signal's box
            if (t0, t1, lo, hi) != (bx.t0, bx.t1, bx.f_lo, bx.f_hi) and min(t1, bx.t1) > max(t0, bx.t0):
                clear[(f >= lo) & (f <= hi)] = False
        w = bx.f_hi - bx.f_lo
        i0 = int(np.searchsorted(f, bx.f_lo))
        i1 = int(np.searchsorted(f, bx.f_hi))
        lim0 = int(np.searchsorted(f, bx.f_lo - 1.5 * w - 4 * df))
        lim1 = int(np.searchsorted(f, bx.f_hi + 1.5 * w + 4 * df))
        last0, last1 = i0, i1
        j, gap = i0, 0
        while j > max(lim0, 0) and gap <= 3:
            j -= 1
            if clear[j]:
                last0, gap = j, 0
            else:
                gap += 1
        j, gap = i1, 0
        while j < min(lim1, len(f) - 1) and gap <= 3:
            j += 1
            if clear[j]:
                last1, gap = j, 0
            else:
                gap += 1
        bx.f_lo, bx.f_hi = float(f[last0]) - df / 2, float(f[min(last1, len(f) - 1)]) + df / 2
        # and trim its ends to the first and last rows where the band really holds power: a track can pick up a
        # stray noise run before the signal starts, and the empty stretch would look like keying
        cols = (f >= bx.f_lo) & (f <= bx.f_hi)
        span = (t >= bx.t0 - 1.5 * (t[1] - t[0])) & (t <= bx.t1)
        rp = (P[:, cols] / floor[cols]).mean(axis=1)
        ref = float(np.quantile(rp, 0.25))                  # these columns when idle (the floor is only so good)
        on = span & (rp > ref * (1 + 6 / math.sqrt(average * max(1, cols.sum())) + 0.15))
        if on.any():
            k = np.flatnonzero(on)
            bx.t0, bx.t1 = float(t[k[0]] - 0.5 * (t[1] - t[0])), float(t[k[-1]] + 0.5 * (t[1] - t[0]))
    return sorted(boxes, key=lambda b: b.t0)


def identify_box(buf: BandBuffer, box: Box, pad: float = 0.4, max_s: float = 10.0, others: list | None = None):
    """Identify what's in a box: the box widened by ``pad`` of its width either side (so the identifier sees some
    noise), but not into any of ``others`` that is on the air at the same time, at most ``max_s`` long, cut out of
    the buffer. Fills in the box's label and returns the identification."""
    from ..modclass import identify as I
    w = box.width_hz
    lo, hi = box.f_lo - pad * w, box.f_hi + pad * w
    for o in others or []:
        if o is box or min(o.t1, box.t1) <= max(o.t0, box.t0):
            continue
        if o.f_hi <= box.f_lo:
            lo = max(lo, o.f_hi)
        elif o.f_lo >= box.f_hi:
            hi = min(hi, o.f_lo)
    half = 0.5 * buf.fs
    lo, hi = max(lo, -half), min(hi, half)
    t0, t1 = max(box.t0, buf.oldest_s), min(box.t1, buf.now_s)
    if t1 - t0 > max_s:
        mid = 0.5 * (t0 + t1)
        t0, t1 = mid - max_s / 2, mid + max_s / 2
    x, fs = buf.box(t0, t1, lo, hi)
    r = I.identify(x, fs)
    box.label, box.confidence, box.summary = r.label, r.confidence, r.summary()
    return r


# ------------------------------------------------------------------ a demo band

@dataclass
class Burst:
    cls: str
    t0: float
    t1: float
    f_hz: float
    snr_db: float
    truth: dict


def _resample(x, fs_in, fs_out):
    n = len(x)
    m = int(round(n * fs_out / fs_in))
    spec = np.fft.fft(x)
    out = np.zeros(m, complex)
    h = min(n, m) // 2
    out[:h] = spec[:h]
    out[-h:] = spec[-h:]
    return np.fft.ifft(out) * (m / n)


def demo_band(seconds: float = 60.0, fs: float = 96000.0, seed: int = 1, plan=None) -> tuple:
    """A simulated band: signals of several classes coming and going over ``seconds`` at ``fs``, each at its own
    SNR in its occupied bandwidth. Returns (samples, list of :class:`Burst`)."""
    from ..modclass import signals as S
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64) * np.float32(math.sqrt(0.5))
    plan = plan or [("CW", 2, 22, -40000, 14), ("BPSK", 6, 9, -30000, 12), ("SSB", 8, 20, -20000, 15),
                    ("MFSK", 12, 17, -8000, 12), ("FM", 24, 32, 6000, 15), ("QPSK", 27, 29.5, 15000, 12),
                    ("Chirp", 34, 44, 30000, 10), ("2FSK", 40, 52, -36000, 12), ("Multicarrier", 46, 58, 21000, 12),
                    ("AM", 50, 59, -2000, 15)]
    bursts = []
    for cls, a, b, f0, snr in plan:
        if a >= seconds - 0.5 or abs(f0) >= 0.5 * fs:
            continue
        b = min(b, seconds)
        dur = b - a
        xs, fs_s, tr = S.make(cls, np.inf, rng, seconds=dur)
        bw = tr["bandwidth99_hz"]
        y = _resample(xs, fs_s, fs)
        m = min(len(y), n - int(a * fs))
        y = y[:m]
        ramp = np.ones(m)
        r = min(m // 4, int(0.005 * fs))
        ramp[:r] = np.linspace(0, 1, r)
        ramp[-r:] = np.linspace(1, 0, r)
        y = y * ramp * np.exp(2j * np.pi * f0 / fs * np.arange(m))
        # unit-power noise has density 1/fs: set the signal's power for the SNR in its occupied bandwidth
        p = 10 ** (snr / 10) * bw / fs
        y = y / math.sqrt(np.mean(np.abs(y) ** 2)) * math.sqrt(p)
        i = int(a * fs)
        x[i:i + m] += y.astype(np.complex64)
        # the test signals sit a little off their nominal centre: record where the power really is
        sp = np.abs(np.fft.fft(y)) ** 2
        fc = float(np.sum(np.fft.fftfreq(m, 1 / fs) * sp) / np.sum(sp))
        bursts.append(Burst(tr["class"], a, a + m / fs, fc, snr, tr))
    return x, bursts


def match(boxes: list, bursts: list) -> list:
    """Each burst with the box that overlaps it most in time and holds its centre frequency (None if none)."""
    out = []
    for b in bursts:
        best, ov = None, 0.0
        for bx in boxes:
            o = min(bx.t1, b.t1) - max(bx.t0, b.t0)
            bw = b.truth.get("bandwidth99_hz", 1000.0)
            if o > ov and bx.f_lo - 0.25 * bw <= b.f_hz <= bx.f_hi + 0.25 * bw:
                best, ov = bx, o
        out.append((b, best))
    return out


def figure(buf: BandBuffer, boxes: list, highlight: Box | None = None, now_s: float | None = None):
    """The minute's waterfall with every box and its label, and a marker for the box analysed late."""
    import matplotlib.pyplot as plt
    t, f, P = waterfall(buf, 1024, 16)
    fig, ax = plt.subplots(figsize=(12, 6.4))
    floor = np.median(P)
    ax.imshow(10 * np.log10(P / floor + 1e-6), aspect="auto", origin="lower", cmap="inferno", vmin=-3, vmax=25,
              extent=[f[0] / 1e3, f[-1] / 1e3, t[0], t[-1]])
    colours = {"Unknown": "#adb5bd", "Noise": "#868e96"}
    for bx in boxes:
        c = colours.get(bx.label, "#4dabf7")
        ax.add_patch(plt.Rectangle((bx.f_lo / 1e3, bx.t0), bx.width_hz / 1e3, bx.t1 - bx.t0, fill=False, ec=c,
                                   lw=1.2))
        ax.text(bx.f_lo / 1e3, bx.t1 + 0.4, f"{bx.label} {bx.confidence:.0%}", color=c, fontsize=8,
                bbox={"fc": "black", "ec": "none", "alpha": 0.5, "pad": 1})
    if highlight is not None:
        ax.add_patch(plt.Rectangle((highlight.f_lo / 1e3, highlight.t0), highlight.width_hz / 1e3,
                                   highlight.t1 - highlight.t0, fill=False, ec="#51cf66", lw=2.2, ls="--"))
        if now_s is not None:
            ax.annotate(f"boxed at {now_s:.0f} s, {now_s - highlight.t1:.0f} s after it ended:\n{highlight.label} "
                        f"{highlight.confidence:.0%}", (highlight.f_hi / 1e3, 0.5 * (highlight.t0 + highlight.t1)),
                        xytext=(12, -4), textcoords="offset points", color="#51cf66", fontsize=8,
                        bbox={"fc": "black", "ec": "none", "alpha": 0.6, "pad": 2})
    if now_s is not None:
        ax.axhline(now_s, color="w", lw=0.6, ls=":")
    ax.set_ylim(t[0], t[-1] + 2.5)
    ax.set_xlabel("kHz from the centre")
    ax.set_ylabel("time, s")
    ax.set_title(f"The last {buf.seconds:.0f} s of the band, every box found and named", fontsize=10, loc="left")
    fig.tight_layout()
    return fig


def command(args) -> int:
    import matplotlib.pyplot as plt
    if args.input:
        from .. import recordings
        rec = recordings.read(args.input, fmt=args.fmt, samples=args.samples, offset=args.start)
        fs = rec.sample_rate or args.fs
        if not fs:
            raise SystemExit("the file doesn't say its sample rate: give --fs")
        buf = BandBuffer(fs, args.seconds, rec.center_freq or 0.0)
        x = rec.x[args.channel]
        step = int(0.1 * fs)
        buf.feed(x[i:i + step] for i in range(0, len(x), step))
        bursts = None
    else:
        fs = args.fs or 96000.0
        x, bursts = demo_band(args.seconds, fs, args.seed)
        buf = BandBuffer(fs, args.seconds)
        step = int(0.1 * fs)
        buf.feed(x[i:i + step] for i in range(0, len(x), step))   # as a receiver would deliver it, block by block
    print(f"Held {buf.seconds:.0f} s of {buf.fs / 1e3:.0f} kHz of band ({buf.data.nbytes / 1e6:.0f} MB), "
          f"{buf.oldest_s:.1f} to {buf.now_s:.1f} s")
    hl = None
    if args.box:
        t0, t1, flo, fhi = (float(v) for v in args.box.split(","))
        hl = Box(t0, t1, flo, fhi)
        identify_box(buf, hl, pad=0.0)
        print(f"Your box {t0:.1f}-{t1:.1f} s, {flo / 1e3:.1f} to {fhi / 1e3:.1f} kHz: {hl.summary}")
    boxes = auto_boxes(buf, threshold_db=args.threshold_db)
    for bx in boxes:
        identify_box(buf, bx, others=boxes)
    print(f"\nAuto detect found {len(boxes)} signals:")
    print(f"  {'time, s':>13s} {'kHz':>16s}   answer")
    for bx in boxes:
        print(f"  {bx.t0:5.1f} - {bx.t1:5.1f} {bx.f_lo / 1e3:+7.1f} to {bx.f_hi / 1e3:+6.1f}   {bx.summary[:110]}")
    if bursts is not None:
        pairs = match(boxes, bursts)
        right = sum(1 for b, bx in pairs if bx is not None and bx.label == b.cls)
        print(f"\nAgainst the truth: {sum(bx is not None for _, bx in pairs)} of {len(bursts)} signals boxed, "
              f"{right} named right")
        for b, bx in pairs:
            got = "not boxed" if bx is None else f"{bx.label} {bx.confidence:.0%}"
            print(f"  {b.cls:12s} {b.t0:5.1f}-{b.t1:5.1f} s at {b.f_hz / 1e3:+6.1f} kHz, {b.snr_db:.0f} dB: {got}")
        # the after-the-fact story: the burst that ended longest ago, boxed by hand at the end of the minute
        past = min(bursts, key=lambda b: b.t1)
        bw = past.truth["bandwidth99_hz"]
        hl = hl or Box(past.t0, past.t1, past.f_hz - 0.8 * bw, past.f_hz + 0.8 * bw)
        if not hl.label:
            identify_box(buf, hl, pad=0.0)
        print(f"\nAt {buf.now_s:.0f} s, a box drawn round the {past.cls} burst that went off the air at {past.t1:.0f} s "
              f"({buf.now_s - past.t1:.0f} s ago): {hl.summary[:140]}")
    fig = figure(buf, boxes, hl, buf.now_s)
    fig.savefig(args.out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {args.out}")
    return 0
