"""Reading bits out of a signal nobody has named: symbol rate, symbols, bits, frame length and the character code.

Given a box with one FSK or PSK signal, :func:`read`:

1. **demodulates** it. Two-tone FSK through the instantaneous frequency, filtered over a symbol and cut halfway
   between the two tones; BPSK by squaring out the carrier, then differentially (one symbol against the last), which
   needs no phase reference; QPSK the same with the fourth power. The symbol rate comes from the signal identifier
   unless given, and the symbol clock is the phase that opens the eye widest. The soft values are kept at eight
   samples a bit for start-stop codes, and one a bit for synchronous ones.
2. **looks for a frame** in the bits: the autocorrelation of the bits (as +-1) over lags of up to 400 bits. A frame
   or a repeated sync word shows as peaks at its length and multiples.
3. **tries the character codes**, both polarities and both bit orders, and keeps what reads best:

   * start-stop ITA2 (Baudot, five bits, one start bit, 1, 1.5 or 2 stop bits) with its letters and figures shifts;
   * start-stop ASCII, seven or eight bits, one or two stop bits;
   * CCIR 476 (ITU-R M.476/M.625: SITOR, AMTOR, NAVTEX), seven bits with exactly four marks, synchronous;
   * the ten-bit code of digital selective calling (ITU-R M.493): seven information bits, then three that count
     the zeros among them;
   * synchronous eight-bit ASCII.

   Start-stop codes are scored by the share of characters whose start and stop bits are where they must be;
   synchronous codes by the share of words that are valid code words at the best alignment (random bits give 27 %
   for CCIR 476, 13 % for the DSC code). Text is scored by how much of it is letters, figures and spaces in the
   proportions of English. "Find strings" lists every run of readable characters.

ITA2's table is ITU-T S.1 (international version). CCIR 476's is ITU-R M.476: each of the 35 code words has four
marks among seven bits, in the order of the ITA2 letters. Encryption is not attempted: unknown bits stay bits.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

# ------------------------------------------------------------------ code tables

ITA2_LETTERS = {0x00: "", 0x01: "E", 0x02: "\n", 0x03: "A", 0x04: " ", 0x05: "S", 0x06: "I", 0x07: "U", 0x08: "\r",
                0x09: "D", 0x0A: "R", 0x0B: "J", 0x0C: "N", 0x0D: "F", 0x0E: "C", 0x0F: "K", 0x10: "T", 0x11: "Z",
                0x12: "L", 0x13: "W", 0x14: "H", 0x15: "Y", 0x16: "P", 0x17: "Q", 0x18: "O", 0x19: "B", 0x1A: "G",
                0x1B: "<FIGS>", 0x1C: "M", 0x1D: "X", 0x1E: "V", 0x1F: "<LTRS>"}
_FIG = {"E": "3", "A": "-", "S": "'", "I": "8", "U": "7", "D": "<ENQ>", "R": "4", "J": "<BEL>", "N": ",", "F": "!",
        "C": ":", "K": "(", "T": "5", "Z": "+", "L": ")", "W": "2", "H": "#", "Y": "6", "P": "0", "Q": "1", "O": "9",
        "B": "?", "G": "&", "M": ".", "X": "/", "V": "="}
ITA2_FIGURES = {k: _FIG.get(v, v) for k, v in ITA2_LETTERS.items()}
ITA2_FROM_CHAR = {v: k for k, v in ITA2_LETTERS.items() if len(v) == 1 and v.isalpha() or v == " "}
ITA2_FROM_CHAR.update({"\n": 0x02, "\r": 0x08})
ITA2_FROM_FIG = {v: k for k, v in ITA2_FIGURES.items() if len(v) == 1 and not v.isalpha() and v not in " \n\r"}


def _weight4():
    return [v for v in range(128) if bin(v).count("1") == 4]


# The 35 code words with four marks, in ascending order, carry these signals (ITU-R M.476 Table 1, with the three
# service signals SIA, SIB and RPT of M.476 Table 2): row by row, the ITA2 letters in the table's order.
_CCIR_ORDER = ["<SIA>", "J", "F", "C", "K", "W", "Y", "P", "Q", "<SIB>", "G", "<FIGS>", "M", "X", "V", "A", "S", "I",
               "U", "D", "R", "E", "N", "<LTRS>", " ", "Z", "L", "<RPT>", "H", "<BLK>", "\n", "O", "B", "T", "\r"]
CCIR476 = dict(zip(_weight4(), _CCIR_ORDER))
CCIR476_FIG = {k: _FIG.get(v, v) for k, v in CCIR476.items()}
CCIR476_FROM_CHAR = {v: k for k, v in CCIR476.items()}

ENGLISH = "etaoin shrdlu"


def dsc_word(symbol: int) -> list:
    """The ten bits of DSC symbol 0..127 (ITU-R M.493 Table 1): seven information bits, least significant first, then
    the number of zeros among them in three bits, most significant first (Y = 1, B = 0)."""
    info = [(symbol >> i) & 1 for i in range(7)]
    zeros = 7 - sum(info)
    return info + [(zeros >> 2) & 1, (zeros >> 1) & 1, zeros & 1]


def dsc_valid(word) -> bool:
    w = list(word)
    return (7 - sum(w[:7])) == (w[7] * 4 + w[8] * 2 + w[9])


# ------------------------------------------------------------------ test signals

def fsk_from_bits(levels_per_sample, fs: float, shift_hz: float, rng=None, phase=0.0) -> np.ndarray:
    """Continuous-phase FSK from one value per sample (0 or 1; 1 is the higher tone), centred on 0 Hz."""
    f = (np.asarray(levels_per_sample, float) - 0.5) * shift_hz
    return np.exp(1j * (phase + 2 * np.pi * np.cumsum(f) / fs))


def async_bits(codes, nbits: int, stop: float = 1.5, idle_bits: float = 0.0) -> list:
    """A start-stop stream as (value, length in bits) runs: idle mark, then for each code a start 0, ``nbits`` data
    bits least significant first, and ``stop`` stop bits of 1."""
    runs = [(1, idle_bits)] if idle_bits > 0 else []
    for c in codes:
        runs.append((0, 1.0))
        runs += [((c >> i) & 1, 1.0) for i in range(nbits)]
        runs.append((1, stop))
    return runs


def runs_to_samples(runs, baud: float, fs: float) -> np.ndarray:
    t_edges = np.cumsum([0.0] + [r[1] for r in runs]) / baud
    n = int(t_edges[-1] * fs)
    out = np.empty(n)
    idx = np.searchsorted(t_edges, (np.arange(n) + 0.5) / fs, side="right") - 1
    vals = np.array([r[0] for r in runs] + [1])
    out[:] = vals[np.clip(idx, 0, len(runs) - 1)]
    return out


def ita2_encode(text: str) -> list:
    """ITA2 codes for ``text`` (letters, figures, space, CR, LF), with LTRS and FIGS shifts as needed."""
    out, figs = [0x1F], False
    for ch in text.upper():
        if ch in ITA2_FROM_CHAR and (ch.isalpha() or ch in " \r\n"):
            if figs and ch.isalpha():
                out.append(0x1F)
                figs = False
            out.append(ITA2_FROM_CHAR[ch])
        elif ch in ITA2_FROM_FIG:
            if not figs:
                out.append(0x1B)
                figs = True
            out.append(ITA2_FROM_FIG[ch])
    return out


def ccir476_encode(text: str) -> list:
    """CCIR 476 code words for ``text`` with LTRS/FIGS shifts."""
    fig_from = {v: k for k, v in CCIR476_FIG.items() if len(v) == 1 and not v.isalpha() and v not in " \n\r"}
    out, figs = [CCIR476_FROM_CHAR["<LTRS>"]], False
    for ch in text.upper():
        if ch.isalpha() or ch in " \r\n":
            if figs and ch.isalpha():
                out.append(CCIR476_FROM_CHAR["<LTRS>"])
                figs = False
            out.append(CCIR476_FROM_CHAR[ch])
        elif ch in fig_from:
            if not figs:
                out.append(CCIR476_FROM_CHAR["<FIGS>"])
                figs = True
            out.append(fig_from[ch])
    return out


def make(kind: str, text: str = "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG 0123456789 ", repeats: int = 3,
         snr_db: float = 20.0, rng=None, fs: float = 8000.0) -> tuple:
    """A test signal: ``rtty`` (ITA2, 45.45 Bd, 170 Hz, 1.5 stop bits), ``ascii`` (8N1, 300 Bd FSK, 200 Hz),
    ``sitor`` (CCIR 476, 100 Bd, 170 Hz, synchronous), ``dsc`` (ten-bit words, 100 Bd, 170 Hz) or ``psk``
    (differential BPSK at 300 Bd carrying 8N1 ASCII). Returns (x, fs, truth)."""
    from .signals import add_noise
    rng = np.random.default_rng(rng)
    msg = text * repeats
    if kind == "rtty":
        runs, baud, shift = async_bits(ita2_encode(msg), 5, 1.5, idle_bits=8), 45.45, 170.0
    elif kind == "ascii":
        runs, baud, shift = async_bits([ord(c) for c in msg], 8, 1.0, idle_bits=8), 300.0, 200.0
    elif kind == "sitor":
        words = ccir476_encode(msg)
        bits = [(w >> (6 - i)) & 1 for w in words for i in range(7)]               # most significant first
        runs, baud, shift = [(b, 1.0) for b in bits], 100.0, 170.0
    elif kind == "dsc":
        syms = rng.integers(0, 128, 60 * repeats)
        bits = [1, 0] * 60 + [b for s in syms for b in dsc_word(int(s))]           # dot pattern, then words
        runs, baud, shift = [(b, 1.0) for b in bits], 100.0, 170.0
    elif kind == "psk":
        runs, baud = async_bits([ord(c) for c in msg], 8, 1.0, idle_bits=8), 300.0
        lv = runs_to_samples(runs, baud, baud)                                     # one value a bit
        sym = np.cumsum(1 - lv) % 2                                                # 0 = a phase reversal
        sps = int(fs / baud)
        x = np.repeat(np.where(sym > 0, -1.0, 1.0), sps).astype(complex)
        k = np.hanning(sps)
        x = np.convolve(x, k / k.sum(), "same") * np.exp(2j * np.pi * 37.0 * np.arange(len(x)) / fs)
        return add_noise(x, fs, snr_db, rng, 2 * baud), fs, {"kind": kind, "baud": baud, "text": msg}
    else:
        raise ValueError(kind)
    x = fsk_from_bits(runs_to_samples(runs, baud, fs), fs, shift, rng)
    x = x * np.exp(2j * np.pi * 23.0 * np.arange(len(x)) / fs)                    # a little off the box's centre
    return add_noise(x, fs, snr_db, rng, shift + 2 * baud), fs, {"kind": kind, "baud": baud, "shift": shift,
                                                                  "text": msg}


# ------------------------------------------------------------------ demodulation

@dataclass
class Demod:
    kind: str                    # "fsk", "bpsk", "qpsk"
    baud: float
    fs: float
    soft: np.ndarray             # soft decisions at ``os`` samples a bit (positive = 1)
    os: int
    bits: np.ndarray             # one hard decision a bit, at the best clock phase
    eye: float                   # how open the eye is at that phase, 0..1
    detail: dict = field(default_factory=dict)


def _resample(x, fs, fs_new):
    n = int(len(x) * fs_new / fs)
    t = np.arange(n) * fs / fs_new
    xr = np.interp(t, np.arange(len(x)), x.real)
    return xr + 1j * np.interp(t, np.arange(len(x)), x.imag) if np.iscomplexobj(x) else xr


def _clock(soft, os):
    """The sampling phase (0..os-1) that opens the eye widest, and how open it is."""
    best, eye = 0, 0.0
    scale = np.mean(np.abs(soft)) + 1e-12
    for p in range(os):
        v = soft[p::os]
        e = float(np.mean(np.abs(v)) / scale)
        if e > eye:
            best, eye = p, e
    v = soft[best::os]
    opening = float(np.clip(1 - np.std(np.abs(v)) / (np.mean(np.abs(v)) + 1e-12), 0, 1))
    return best, opening


def demod(x, fs: float, kind: str, baud: float, os: int = 8) -> Demod:
    """Soft and hard bits from a box with one ``fsk``, ``bpsk`` or ``qpsk`` signal at ``baud``."""
    x = np.asarray(x, complex)
    fo = baud * os
    if kind == "fsk":
        z = x / (np.abs(x) + 1e-12)
        fi = np.angle(z[1:] * np.conj(z[:-1])) * fs / (2 * np.pi)
        k = max(1, int(round(0.8 * fs / baud)))
        fi = np.convolve(fi, np.ones(k) / k, "same")
        s = _resample(fi, fs, fo)
        lo, hi = np.quantile(s, [0.1, 0.9])
        mid = 0.5 * (lo + hi)
        soft = (s - mid) / max(hi - lo, 1e-9)
        detail = {"tones_hz": (float(lo), float(hi)), "shift_hz": float(hi - lo)}
        p, eye = _clock(soft, os)
        bits = (soft[p::os] > 0).astype(np.int8)
        return Demod(kind, baud, fs, soft, os, bits, eye, detail)
    m = 2 if kind == "bpsk" else 4
    nfft = 1 << int(math.ceil(math.log2(len(x))))
    sp = np.abs(np.fft.fft(x ** m, nfft))
    f = np.fft.fftfreq(nfft, 1 / fs)
    fc = f[int(np.argmax(sp))] / m
    y = x * np.exp(-2j * np.pi * fc * np.arange(len(x)) / fs)
    k = max(1, int(round(fs / baud)))
    y = np.convolve(y, np.ones(k) / k, "same")                    # integrate over a symbol
    yo = _resample(y, fs, fo)
    d = yo[os:] * np.conj(yo[:-os])                               # one symbol against the last
    if m == 2:
        soft = d.real / (np.mean(np.abs(d)) + 1e-12)               # no change = +1 (a 1), reversal = -1 (a 0)
        p, eye = _clock(soft, os)
        bits = (soft[p::os] > 0).astype(np.int8)
    else:
        ph = np.angle(d)
        soft = np.cos(ph) / 1.0
        p, eye = _clock(np.abs(d) * np.cos(4 * ph) / (np.mean(np.abs(d)) + 1e-12), os)
        q = np.round(ph[p::os] / (np.pi / 2)).astype(int) % 4    # 0, 90, 180, 270 degrees
        gray = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], np.int8)
        bits = gray[q].ravel()
    return Demod(kind, baud, fs, soft, os, bits, eye, {"carrier_hz": float(fc)})


# ------------------------------------------------------------------ frames

def frame_lengths(bits, max_lag: int = 400, top: int = 3) -> list:
    """Bit lags where the bits (as +-1) correlate best with themselves: [(lag, correlation)], strongest first."""
    b = 2.0 * np.asarray(bits, float) - 1
    b = b - b.mean()
    n = len(b)
    max_lag = min(max_lag, n // 3)
    if max_lag < 8:
        return []
    r = np.array([np.dot(b[:-k], b[k:]) / (n - k) for k in range(1, max_lag + 1)]) / (np.dot(b, b) / n + 1e-12)
    out = []
    for i in np.argsort(-r):
        lag = int(i + 1)
        if lag < 4 or any(abs(lag - o) <= 1 for o, _ in out):
            continue
        out.append((lag, float(r[i])))
        if len(out) >= top:
            break
    if out:                                            # a frame's multiples correlate as well: report the frame first
        near = [o for o in out if o[1] >= 0.85 * out[0][1]]
        first = min(near, key=lambda o: o[0])
        out = [first] + [o for o in out if o is not first]
    return out


# ------------------------------------------------------------------ codes

@dataclass
class Decode:
    code: str
    valid: float                 # share of framed characters or valid code words
    english: float               # 0..1, how much the text reads like English
    text: str
    detail: str = ""

    @property
    def score(self) -> float:
        return self.valid * (0.6 + 0.4 * self.english)


def english_score(text: str) -> float:
    """How English the characters look: the share in 'etaoin shrdlu' against the 0.75 of English text and the 0.4 of
    random letters, mapped to 0..1."""
    t = [c for c in text.lower() if c.isalpha() or c == " "]
    if len(t) < 8:
        return 0.0
    share = sum(c in ENGLISH for c in t) / len(t)
    letters = sum(c.isalpha() or c == " " for c in text) / max(len(text), 1)
    return float(np.clip((share - 0.42) / 0.3, 0, 1) * np.clip((letters - 0.4) / 0.4, 0, 1))


def _shifted(seq, letters, figures, ltrs, figs):
    out, fig = [], False
    for c in seq:
        if c == ltrs:
            fig = False
        elif c == figs:
            fig = True
        else:
            ch = (figures if fig else letters).get(c, "")
            if not (ch.startswith("<") and len(ch) > 1):
                out.append(ch)
    return "".join(out)


def _async(soft, os: int, nbits: int, stop: float):
    """Start-stop characters from soft bits at ``os`` samples a bit: (codes, share framed)."""
    h = soft > 0
    n = len(h)
    codes, ok, tried, starts = [], 0, 0, []
    i = 1
    span = int((1 + nbits + stop) * os)
    while i < n - span:
        if h[i - 1] and not h[i]:                                  # a falling edge: a start bit begins
            c0 = i + os // 2
            if h[c0]:
                i += 1
                continue
            data = [int(h[c0 + (k + 1) * os]) for k in range(nbits)]
            stop_ok = h[c0 + (nbits + 1) * os]
            tried += 1
            if stop_ok:
                ok += 1
                codes.append(sum(b << k for k, b in enumerate(data)))
                starts.append(c0)
                i = c0 + int((nbits + 0.5 + min(stop, 1.0)) * os) - os // 4
            else:
                i = c0 + os // 2
        else:
            i += 1
    gaps = np.diff(starts) / os - (1 + nbits) if len(starts) > 4 else np.array([])
    gaps = gaps[(gaps > 0.5) & (gaps < 3.5)]
    stop_seen = float(np.round(np.quantile(gaps, 0.1) * 2) / 2) if len(gaps) > 4 else math.nan
    return codes, (ok / tried if tried else 0.0), stop_seen


def _sync_words(bits, n: int, msb_first: bool):
    best = None
    for off in range(n):
        w = bits[off: off + (len(bits) - off) // n * n].reshape(-1, n)
        yield off, w if msb_first else w[:, ::-1]
    return best


def _pack(words):
    k = words.shape[1]
    return words @ (1 << np.arange(k - 1, -1, -1))


def decodes(dm: Demod) -> list:
    """Every code tried on the bits, best first."""
    out = []
    for pol in (1, -1):
        soft = pol * dm.soft
        bits = (dm.bits if pol > 0 else 1 - dm.bits).astype(np.int64)
        tag = "" if pol > 0 else ", inverted"
        codes, share, stop = _async(soft, dm.os, 5, 1.0)
        if len(codes) >= 8:
            txt = _shifted(codes, ITA2_LETTERS, ITA2_FIGURES, 0x1F, 0x1B)
            st = f", {stop:g} stop bits" if np.isfinite(stop) else ""
            out.append(Decode(f"ITA2 start-stop{st}{tag}", share, english_score(txt), txt,
                              "stop length from the shortest gaps between characters" if st else ""))
        for nb in (7, 8):
            codes, share, _ = _async(soft, dm.os, nb, 1.0)
            if len(codes) >= 8:
                txt = "".join(chr(c & 0x7F) if 32 <= (c & 0x7F) < 127 or (c & 0x7F) in (10, 13) else "\ufffd"
                              for c in codes)
                out.append(Decode(f"ASCII start-stop, {nb} bits{tag}", share, english_score(txt), txt))
        if dm.kind == "fsk" or dm.kind == "bpsk":
            for msb in (True, False):
                order = "most significant bit first" if msb else "least significant bit first"
                best = (0.0, 0, None)
                for off, w in _sync_words(bits, 7, msb):
                    v = _pack(w)
                    share = float(np.mean(np.isin(v, list(CCIR476))))
                    if share > best[0]:
                        best = (share, off, v)
                share, off, v = best
                if v is not None:
                    txt = _shifted([int(c) for c in v if int(c) in CCIR476], CCIR476, CCIR476_FIG,
                                   CCIR476_FROM_CHAR["<LTRS>"], CCIR476_FROM_CHAR["<FIGS>"])
                    out.append(Decode(f"CCIR 476 (SITOR), {order}{tag}", share, english_score(txt), txt,
                                      f"words start at bit {off}"))
            best = (0.0, 0)
            for off in range(10):
                w = bits[off: off + (len(bits) - off) // 10 * 10].reshape(-1, 10)
                if len(w) < 6:
                    continue
                share = float(np.mean([dsc_valid(r) for r in w]))
                if share > best[0]:
                    best = (share, off, w)
            if best[0] > 0:
                share, off, w = best
                syms = [int(sum(int(b) << i for i, b in enumerate(r[:7]))) for r in w if dsc_valid(r)]
                out.append(Decode(f"DSC ten-bit code{tag}", share, 0.0, " ".join(f"{s:03d}" for s in syms[:40]),
                                  f"words start at bit {off}"))
            for msb in (True, False):
                best = (0.0, 0, "")
                for off, w in _sync_words(bits, 8, msb):
                    v = _pack(w)
                    pr = (v >= 32) & (v < 127) | (v == 10) | (v == 13)
                    if pr.mean() > best[0]:
                        best = (float(pr.mean()), off, "".join(chr(c) if p else "\ufffd" for c, p in zip(v, pr)))
                share, off, txt = best
                if txt:
                    order = "most significant bit first" if msb else "least significant bit first"
                    out.append(Decode(f"ASCII synchronous, {order}{tag}", share, english_score(txt), txt,
                                      f"bytes start at bit {off}"))
    out.sort(key=lambda d: -d.score)
    return out


def chance(code: str) -> float:
    """What random bits score on a code: start-stop framing 0.5, CCIR 476 35/128, DSC 16/128 at the best of the
    offsets (a little higher), printable bytes 97/256."""
    if "start-stop" in code:
        return 0.5
    if "CCIR" in code:
        return 35 / 128
    if "DSC" in code:
        return 1 / 8
    return 97 / 256


def strings(text: str, min_len: int = 4) -> list:
    """Runs of readable characters at least ``min_len`` long."""
    return [m.group(0).strip() for m in re.finditer(r"[A-Za-z0-9 .,:;'()?!/=+\-&#\r\n]{%d,}" % min_len, text)
            if len(m.group(0).strip()) >= min_len]


# ------------------------------------------------------------------ the whole read

@dataclass
class Reading:
    kind: str
    baud: float
    demod: Demod
    frames: list
    decodes: list
    best: Decode | None
    strings: list

    def summary(self) -> str:
        lines = [f"{self.kind.upper()} at {self.baud:.2f} Bd, eye {self.demod.eye:.0%} open, {len(self.demod.bits)} bits"]
        if self.demod.kind == "fsk":
            lines[0] += f", shift {self.demod.detail['shift_hz']:.0f} Hz"
        if self.frames:
            lines.append("bits repeat best at " + ", ".join(f"{lag} bits ({r:+.2f})" for lag, r in self.frames))
        if self.best:
            b = self.best
            lines.append(f"code: {b.code}: {b.valid:.0%} valid (chance {chance(b.code):.0%}), English {b.english:.0%}"
                         + (f"; {b.detail}" if b.detail else ""))
            lines.append("text: " + b.text[:200].replace("\r", "").replace("\n", " / "))
        else:
            lines.append("no character code reads better than chance: the bits are below")
            lines.append("bits: " + "".join(map(str, self.demod.bits[:200])))
        return "\n".join(lines)


def refine_baud(x, fs: float, kind: str, baud: float) -> float:
    """Check a symbol rate against the signal's own run lengths. Start-stop codes with 1.5 stop bits put every edge
    on a half-bit grid, so a rate line shows twice the true rate; then almost no run lasts one symbol and many last
    two, and the rate is halved (as often as that holds)."""
    for _ in range(3):
        if kind != "fsk" or baud <= 0:
            return baud
        dm = demod(x, fs, kind, baud, os=8)
        h = (dm.soft > 0).astype(int)
        edges = np.flatnonzero(np.diff(h))
        runs = np.diff(edges) / dm.os
        if len(runs) < 20:
            return baud
        one = np.mean((runs > 0.6) & (runs < 1.4))
        two = np.mean((runs > 1.6) & (runs < 2.4))
        if one < 0.12 and two > 2 * one:
            baud /= 2
        else:
            return baud
    return baud


def read(x, fs: float, kind: str | None = None, baud: float | None = None) -> Reading:
    """Demodulate one signal in a box and read it (see the module notes). ``kind`` is ``fsk``, ``bpsk`` or ``qpsk``
    and ``baud`` the symbol rate; both come from the signal identifier when not given. The box is first narrowed to
    the signal's occupied band, centred."""
    from .identify import _filter, identify
    r = identify(x, fs)
    f = r.features
    y = _filter(np.asarray(x, complex), fs, f.centre_hz, f.bandwidth_hz, margin=1.3)
    if kind is None:
        label = r.label if r.label != "Unknown" else r.guess
        kind = {"2FSK": "fsk", "MSK": "fsk", "BPSK": "bpsk", "QPSK": "qpsk", "OQPSK": "qpsk"}.get(label, "fsk")
    given = baud is not None
    if baud is None:
        baud = (f.fsk_baud or f.msk_sep_hz) if kind == "fsk" else (f.iq_baud or f.psk_baud)
        if not baud or not np.isfinite(baud):
            raise ValueError("no symbol rate found; give one with baud=")
    if not given:
        baud = refine_baud(y, fs, kind, baud)
    if not (0.5 <= baud <= fs / 2):                                 # resampling to 8 samples a bit must stay sane
        raise ValueError(f"a symbol rate of {baud:g} Bd does not fit a box sampled at {fs:g} Hz")
    dm = demod(y, fs, kind, baud)
    ds = decodes(dm)
    best = next((d for d in ds if d.valid > chance(d.code) + 0.25 and d.valid > 0.8), None)
    return Reading(kind, float(baud), dm, frame_lengths(dm.bits), ds, best, strings(best.text) if best else [])


# ------------------------------------------------------------------ demo and command

def run(plots: bool = True, snr_db: float = 15.0, seed: int = 2):
    """Read five test signals with nothing told but the box. Returns (lines, figures, data)."""
    rng = np.random.default_rng(seed)
    lines, data = [], {}
    for kind, label in (("rtty", "RTTY: ITA2, 45.45 Bd, 170 Hz"), ("sitor", "SITOR: CCIR 476, 100 Bd, 170 Hz"),
                        ("dsc", "DSC: ten-bit words, 100 Bd, 170 Hz"), ("ascii", "ASCII 8N1, 300 Bd FSK, 200 Hz"),
                        ("psk", "ASCII 8N1 on differential BPSK, 300 Bd")):
        x, fs, truth = make(kind, snr_db=snr_db, rng=rng)
        r = read(x, fs)
        data[kind] = r
        lines.append(f"{label}, {snr_db:g} dB:")
        lines += ["  " + ln for ln in r.summary().splitlines()]
        lines.append("")
    figs = {}
    if plots:
        figs["bits"] = figure(data)
    return lines, figs, data


def figure(data):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    r = data["sitor"]
    dm = r.demod
    n = min(len(dm.soft), dm.os * 60)
    ax[0].plot(np.arange(n) / dm.os, dm.soft[:n], color="#1c7ed6", lw=0.9)
    p, _ = _clock(dm.soft, dm.os)
    ax[0].plot((np.arange(p, n, dm.os)) / dm.os, dm.soft[p:n:dm.os], "o", color="#e03131", ms=3)
    ax[0].axhline(0, color="0.6", lw=0.6)
    ax[0].set_xlabel("bits")
    ax[0].set_ylabel("frequency, between the tones")
    ax[0].set_title("SITOR: the frequency, and where each bit is read", fontsize=9, loc="left")
    for key, col in (("sitor", "#1c7ed6"), ("dsc", "#e03131"), ("rtty", "0.5")):
        b = 2.0 * data[key].demod.bits - 1
        b = b - b.mean()
        lags = np.arange(1, 120)
        rr = [np.dot(b[:-k], b[k:]) / np.dot(b, b) for k in lags]
        ax[1].plot(lags, rr, color=col, lw=0.9, label=key.upper())
    ax[1].set_xlabel("lag, bits")
    ax[1].set_ylabel("autocorrelation of the bits")
    ax[1].legend(fontsize=7.5)
    ax[1].set_title("Repeats show as peaks: RTTY's 7.5-bit characters", fontsize=9, loc="left")
    names, valid, chances = [], [], []
    for key in ("rtty", "sitor", "dsc", "ascii", "psk"):
        b = data[key].best
        if b:
            names.append(f"{key.upper()}\n{b.code.split(',')[0]}")
            valid.append(100 * b.valid)
            chances.append(100 * chance(b.code))
    y = np.arange(len(names))
    ax[2].barh(y, valid, color="#1c7ed6", label="valid")
    ax[2].scatter(chances, y, color="#e03131", zorder=3, label="random bits")
    ax[2].set_yticks(y, names, fontsize=8)
    ax[2].set_xlim(0, 105)
    ax[2].set_xlabel("characters framed or code words valid, %")
    ax[2].legend(fontsize=7.5)
    ax[2].set_title("The code that reads best, against chance", fontsize=9, loc="left")
    fig.tight_layout()
    return fig


def command(args) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if args.input:
        from .. import recordings
        from .identify import cut
        rec = recordings.read(args.input, fmt=args.fmt, samples=args.samples, offset=args.start)
        fs = rec.sample_rate or args.fs
        if not fs:
            raise SystemExit("the recording does not give its sample rate: pass --fs")
        x = rec.x[args.channel]
        if args.width_hz:
            x, fs = cut(x, fs, args.centre_hz, args.width_hz)
        r = read(x, fs, args.kind, args.baud)
        print(r.summary())
        if r.strings:
            print("strings:\n  " + "\n  ".join(r.strings[:30]))
        return 0
    lines, figs, _ = run(snr_db=args.snr)
    print("\n".join(lines))
    figs["bits"].savefig(args.out, dpi=120, bbox_inches="tight")
    plt.close(figs["bits"])
    print(f"wrote {args.out}")
    return 0
