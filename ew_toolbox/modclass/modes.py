"""Naming the HF mode: from "2FSK, 100 Bd, 170 Hz" to "SITOR-B, proved".

The signal identifier (:mod:`.identify`) names a modulation. This module names the mode, from a library of twenty
HF modes whose parameters come from their published standards, and says how sure it is:

* **proved**: a test for something only that mode has passed: its character code reads (ITA2, CCIR 476, the DSC
  code), its sync pattern is found (FT8's Costas arrays, AX.25's HDLC flags), its frame repeats at the right length
  (STANAG 4285's 106.7 ms, MIL-STD-188-110's 200 or 66.7 ms), its cyclic prefix fits one of its own symbol lengths
  (DRM), its line rate shows (weather fax), its symbol rate and tone grid are exact (PSK31, 2G ALE), its timing
  marks repeat each second (time signals), or its keying is Morse (CW);
* **probable**: the measurements fit the mode and nothing else in the library as well, but no test could prove it
  (or the mode has none here, such as HFDL, SSB voice or a chirp);
* **unknown**: nothing in the library fits; the measurements are given.

The tuned frequency is never used: a box carries none, and a frequency proves nothing. Military and diplomatic modes
are named from their published structure only; their traffic is not read. The approach follows DecSIG (Arclamp,
2026), which names a "proved" mode only after a test for a known sequence, frame or rate; no code is taken from it.

Every mode has a generator of test signals built from the same published parameters, so the namer is measured
against them, in white noise and through the HF fading channels of :mod:`ew_toolbox.hf.fading`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import bits as B
from . import identify as I
from . import signals as S


@dataclass(frozen=True)
class Mode:
    key: str
    name: str
    group: str
    classes: tuple                     # signal-identifier classes it shows as
    baud: tuple = ()                   # symbol rates
    shift_hz: tuple = ()               # FSK shift (2FSK) or tone spacing (MFSK)
    tones: int = 0
    width_hz: tuple = (0.0, 1e9)       # occupied bandwidth range
    proof: str = ""                    # name of the proof test, or "" for none
    source: str = ""
    description: str = ""


LIBRARY = [
    Mode("cw", "CW (Morse)", "General", ("CW",), width_hz=(5, 400), proof="morse",
         source="ITU-R M.1677-1, International Morse code",
         description="A carrier keyed on and off: dahs three dits long, gaps of one, three and seven."),
    Mode("rtty", "RTTY (ITA2 teleprinter)", "General", ("2FSK",), baud=(45.45, 50.0, 75.0, 100.0),
         shift_hz=(85.0, 170.0, 425.0, 450.0, 850.0), width_hz=(100, 1400), proof="ita2",
         source="ITU-T S.1 (ITA2); ITU-R F.246 (shifts)",
         description="Two tones carry five-bit characters, each framed by a start bit and 1 to 2 stop bits."),
    Mode("sitor-b", "SITOR-B / NAVTEX (FEC)", "Marine", ("2FSK",), baud=(100.0,), shift_hz=(170.0,),
         width_hz=(150, 450), proof="ccir476",
         source="ITU-R M.476-5, M.625-4; NAVTEX ITU-R M.540-2",
         description="Continuous 100 Bd FSK in CCIR 476, seven-bit words with four marks, each sent twice."),
    Mode("sitor-a", "SITOR-A (ARQ)", "Marine", ("2FSK", "CW"), baud=(100.0,), shift_hz=(170.0,),
         width_hz=(150, 450), proof="arq_bursts", source="ITU-R M.476-5, M.625-4",
         description="Bursts of three CCIR 476 characters (210 ms) every 450 ms; the other station answers between."),
    Mode("dsc", "DSC (digital selective calling)", "Marine", ("2FSK",), baud=(100.0,), shift_hz=(170.0,),
         width_hz=(150, 450), proof="dsc", source="ITU-R M.493-15",
         description="100 Bd FSK: a dot pattern, then ten-bit words whose last three bits count the zeros."),
    Mode("packet-300", "HF packet radio (AX.25, 300 Bd)", "Amateur", ("2FSK", "MSK"), baud=(300.0,), shift_hz=(200.0,),
         width_hz=(400, 900), proof="hdlc", source="AX.25 Link Access Protocol v2.2 (TAPR, 1998)",
         description="300 Bd FSK carrying NRZI-coded HDLC frames between 01111110 flags."),
    Mode("psk31", "PSK31", "Amateur", ("BPSK",), baud=(31.25,), width_hz=(30, 110), proof="rate",
         source="P. Martinez G3PLX, 'PSK31: a new radio-teletype mode', RadCom, Dec 1998",
         description="Differential BPSK at exactly 31.25 Bd with cosine-shaped reversals, about 60 Hz wide."),
    Mode("ft8", "FT8", "Amateur", ("MFSK",), baud=(6.25,), shift_hz=(6.25,), tones=8, width_hz=(30, 80),
         proof="costas", source="S. Franke, B. Somerville, J. Taylor, 'The FT4 and FT8 communication protocols', "
                                "QEX, Jul/Aug 2020",
         description="8-FSK, 6.25 Bd and 6.25 Hz, 79 symbols in 12.64 s with 7x7 Costas arrays at the start, "
                     "middle and end."),
    Mode("ale-2g", "2G ALE (MIL-STD-188-141)", "Military and government", ("MFSK", "4FSK"), baud=(125.0,),
         shift_hz=(250.0,), tones=8, width_hz=(1700, 2300), proof="tone_grid",
         source="MIL-STD-188-141B, Appendix A (approved for public release)",
         description="8-FSK at 125 Bd on tones 750 to 2500 Hz, 250 Hz apart, for automatic link setup."),
    Mode("mil-110", "MIL-STD-188-110 serial", "Military and government", ("8PSK", "QPSK", "BPSK", "QAM"),
         baud=(2400.0,), width_hz=(2200, 3300), proof="frame",
         source="MIL-STD-188-110C (distribution A, approved for public release)",
         description="2400 Bd scrambled 8PSK; 32 data and 16 known symbols repeat with the 160-symbol scrambler "
                     "every 200 ms (20 and 20 every 66.7 ms at 1200 bps and below)."),
    Mode("stanag-4285", "STANAG 4285", "Military and government", ("8PSK", "QPSK", "BPSK", "QAM"),
         baud=(2400.0,), width_hz=(2200, 3300), proof="frame",
         source="STANAG 4285 (NATO unclassified), 1989",
         description="2400 Bd PSK in 106.7 ms frames of 256 symbols that each begin with the same 80-symbol sync."),
    Mode("hfdl", "HFDL (HF data link)", "Aeronautical", ("8PSK", "QPSK", "BPSK"), baud=(1800.0,),
         width_hz=(1800, 2900), source="ARINC 635; ICAO Doc 9741, Manual on HF Data Link",
         description="1800 Bd PSK bursts in 32 s frames of 13 slots between aircraft and ground stations."),
    Mode("drm", "DRM (Digital Radio Mondiale)", "Broadcast", ("Multicarrier",), width_hz=(4000, 21000),
         proof="cyclic_prefix", source="ETSI ES 201 980",
         description="OFDM with useful symbols of 24, 21.3, 14.7 or 9.3 ms (robustness modes A to D) and a cyclic "
                     "prefix."),
    Mode("wefax", "Weather fax (HF FAX)", "Marine", ("FM", "2FSK", "4FSK", "MFSK"), width_hz=(500, 1500), proof="line_rate",
         source="WMO-No. 386, Manual on the Global Telecommunication System; ITU-T T.15",
         description="Frequency modulation between 1500 Hz (black) and 2300 Hz (white), 120 lines a minute."),
    Mode("time-signal", "Standard time signal (WWV style)", "Broadcast", ("AM", "CW"), width_hz=(20, 12000),
         proof="ticks", source="NIST Special Publication 432 (2002); ITU-R TF.460-6",
         description="AM with a 5 ms tick of 1000 Hz each second, tones and voice announcements."),
    Mode("am-broadcast", "AM broadcast", "Broadcast", ("AM",), width_hz=(1000, 20000),
         source="ITU Radio Regulations; ITU-R BS.560",
         description="Double-sideband AM with full carrier, voice and music up to 4.5 kHz."),
    Mode("ssb-voice", "SSB voice", "General", ("SSB",), width_hz=(1500, 3500), source="ITU-R SM.1138 (J3E)",
         description="Single sideband, suppressed carrier: speech 300 to 2800 Hz."),
    Mode("vdsl2", "VDSL2 leaking from telephone lines", "Interference", ("Multicarrier", "SSB", "AM"),
         width_hz=(40e3, 1e9), proof="dmt_grid", source="ITU-T G.993.2 (VDSL2)",
         description="Discrete multitone 4.3125 kHz apart (8.625 kHz in profile 30a) radiated by unbalanced lines, "
                     "with the amateur bands notched."),
    Mode("chirp", "Chirp sounder or FMCW radar", "Radar and sounders", ("Chirp",), width_hz=(5000, 1e7),
         source="see ew-toolbox hf-radar-analyser",
         description="A linear sweep; hf-radar-analyser measures and names it."),
]
BY_KEY = {m.key: m for m in LIBRARY}
STRUCTURAL = {"ita2", "ccir476", "dsc", "hdlc", "costas", "frame", "tone_grid", "dmt_grid"}   # proofs that read the signal itself

FT8_COSTAS = (3, 1, 4, 0, 6, 5, 2)
COSTAS_MIN = 0.15
DRM_TU_S = {"A": 24e-3, "B": 21.333e-3, "C": 14.667e-3, "D": 9.333e-3}
DRM_TG_S = {"A": 2.667e-3, "B": 5.333e-3, "C": 5.333e-3, "D": 7.333e-3}
WEFAX_LPM = (60, 90, 120, 240)


# ------------------------------------------------------------------ generators

def _psk_frames(rng, seconds, baud, sps, known, rolloff=0.2):
    """8PSK at ``baud``: a frame of symbols where ``known`` gives (start, sequence) blocks that repeat each frame."""
    p = S.constellation("8PSK")
    n = int(seconds * baud)
    sym = p[rng.integers(0, 8, n)]
    for k in range(n):
        v = known(k)
        if v is not None:
            sym[k] = v
    return S._shape(sym, sps, rolloff), baud * sps


def make(key: str, snr_db: float = np.inf, rng=None, channel=None, seconds: float | None = None) -> tuple:
    """One test signal of mode ``key``, at ``snr_db`` in its occupied bandwidth, through an HF fading ``channel``
    first if given. Returns (x, fs, truth)."""
    rng = np.random.default_rng(rng)
    m = BY_KEY[key]
    if key == "cw":
        x, fs, _ = S.cw(rng.uniform(15, 30), seconds=seconds or 8.0, fs=2000.0, rng=rng)
    elif key == "rtty":
        baud = rng.choice([45.45, 50.0, 75.0])
        shift = {45.45: 170.0, 50.0: 450.0, 75.0: 850.0}[baud]
        codes = B.ita2_encode("RYRYRY CQ CQ DE TEST QSL 599 TNX 73 " * 8)
        runs = B.async_bits(codes, 5, 1.5, idle_bits=4)
        fs = 4000.0
        x = B.fsk_from_bits(B.runs_to_samples(runs, baud, fs), fs, shift)
        x = x[: int((seconds or 10.0) * fs)]
    elif key in ("sitor-b", "dsc", "sitor-a"):
        fs = 2000.0
        if key == "dsc":
            syms = rng.integers(0, 128, 200)
            bits = [1, 0] * 60 + [b for s in syms for b in B.dsc_word(int(s))]
        else:
            words = B.ccir476_encode("ZCZC SECURITE NAVIGATIONAL WARNING NR 123 GALE FORCE 8 " * 6)
            bits = [(w >> (6 - i)) & 1 for w in words for i in range(7)]
        lv = B.runs_to_samples([(b, 1.0) for b in bits], 100.0, fs)
        x = B.fsk_from_bits(lv, fs, 170.0)
        if key == "sitor-a":                                   # 210 ms on, 240 ms off
            t = np.arange(len(x)) / fs
            x = x * ((t % 0.45) < 0.21)
        x = x[: int((seconds or 8.0) * fs)]
    elif key == "packet-300":
        fs = 4000.0
        payload = rng.integers(0, 2, 2400)
        stuffed, ones = [], 0
        for b in payload:                                        # bit stuffing: a 0 after five 1s
            stuffed.append(int(b))
            ones = ones + 1 if b else 0
            if ones == 5:
                stuffed.append(0)
                ones = 0
        flag = [0, 1, 1, 1, 1, 1, 1, 0]
        frame = flag * 20 + stuffed[:1200] + flag * 4 + stuffed[1200:] + flag * 10
        nrzi, level = [], 1
        for b in frame:                                          # NRZI: a 0 is a change, a 1 none
            if b == 0:
                level ^= 1
            nrzi.append(level)
        x = B.fsk_from_bits(B.runs_to_samples([(b, 1.0) for b in nrzi], 300.0, fs), fs, 200.0)
        x = x[: int((seconds or 8.0) * fs)]
    elif key == "psk31":
        fs = 1000.0
        sps = 32
        nb = int((seconds or 12.0) * 31.25)
        bits = rng.integers(0, 2, nb)
        bits[:40] = 0                                            # idle: reversals
        ph = np.cumsum(1 - bits) % 2
        amp = np.where(ph > 0, -1.0, 1.0)
        t = np.arange(sps) / sps
        out = []
        for k in range(nb):                                      # cosine-shaped reversals, constant otherwise
            a0, a1 = amp[k - 1] if k else amp[0], amp[k]
            out.append(a0 + (a1 - a0) * (1 - np.cos(np.pi * t)) / 2)
        x = np.concatenate(out).astype(complex)
        fs = 31.25 * sps
    elif key == "ft8":
        fs = 200.0
        sym = rng.integers(0, 8, 79)
        for off in (0, 36, 72):
            sym[off: off + 7] = FT8_COSTAS
        sps = int(fs / 6.25)
        f = np.repeat((sym - 3.5) * 6.25, sps)
        x = np.exp(2j * np.pi * np.cumsum(f) / fs)
        pad = np.zeros(int(1.0 * fs), complex)
        x = np.concatenate([pad, x, pad])
    elif key == "ale-2g":
        fs = 8000.0
        n = int((seconds or 6.0) * 125)
        tones = rng.integers(0, 8, n)
        sps = int(fs / 125)
        f = np.repeat((tones - 3.5) * 250.0, sps)
        x = np.exp(2j * np.pi * np.cumsum(f) / fs)
    elif key in ("mil-110", "stanag-4285"):
        sps = 4
        p = S.constellation("8PSK")
        if key == "mil-110":
            scr = p[np.random.default_rng(110).integers(0, 8, 160)]          # stands for the 160-symbol scrambler

            def known(k):
                return scr[k % 160] if (k % 48) >= 32 else None
        else:
            sync = np.where(np.random.default_rng(4285).integers(0, 2, 80) > 0, 1.0 + 0j, -1.0 + 0j)
            probe = p[np.random.default_rng(4286).integers(0, 8, 16)]

            def known(k):
                j = k % 256
                if j < 80:
                    return sync[j]
                q = (j - 80) % 48
                return probe[q - 32] if q >= 32 else None
        x, fs = _psk_frames(rng, seconds or 3.0, 2400.0, sps, known)
    elif key == "hfdl":
        x, fs, _ = S.psk("8PSK", baud=1800.0, seconds=seconds or 3.0, sps=4, rolloff=0.3, rng=rng)
    elif key == "drm":
        mode = rng.choice(list(DRM_TU_S))
        tu, tg = DRM_TU_S[mode], DRM_TG_S[mode]
        x, fs, _ = S.ofdm(carriers=int(9500 * tu), spacing_hz=1 / tu, guard=tg / tu, seconds=seconds or 3.0, rng=rng)
    elif key == "wefax":
        fs = 6000.0
        lpm = 120
        line = int(fs * 60 / lpm)
        n = int((seconds or 8.0) * fs)
        k = np.arange(n) % line
        row = np.convolve(rng.standard_normal(line + 400), np.hanning(400) / 100, "same")[200:200 + line]
        img = 0.5 + 0.35 * row / (np.abs(row).max() + 1e-9)            # one smooth grey row, much the same each line
        lum = img[k] + 0.05 * np.repeat(rng.standard_normal(n // 30 + 1), 30)[:n]
        lum = np.where(k < 0.05 * line, 0.0, lum)                       # the sync pulse at the start of each line
        f = (np.clip(lum, 0, 1) - 0.5) * 800.0
        x = np.exp(2j * np.pi * np.cumsum(f) / fs)
    elif key == "time-signal":
        fs = 8000.0
        n = int((seconds or 8.0) * fs)
        t = np.arange(n) / fs
        tick = ((t % 1.0) < 0.005) * np.sin(2 * np.pi * 1000 * t)
        tone = 0.5 * np.sin(2 * np.pi * 500 * t) * ((t % 1.0) > 0.04) * ((t % 1.0) < 0.96)
        x = (1 + 0.5 * tick + 0.3 * tone).astype(complex)
    elif key == "am-broadcast":
        x, fs, _ = S.am(rng=rng, seconds=seconds or 3.0)
    elif key == "ssb-voice":
        x, fs, _ = S.ssb(rng.choice(["USB", "LSB"]), seconds=seconds or 5.0, rng=rng)
    elif key == "chirp":
        x, fs, _ = S.chirp(rng=rng, seconds=seconds or 3.0)
    elif key == "vdsl2":
        from .vdsl import make as vdsl_make
        x, fs, _ = vdsl_make(7.1e6, seconds=seconds or 0.25, rng=rng)
    else:
        raise KeyError(key)
    x = np.asarray(x, complex)
    bw = S.occupied_bandwidth(x, fs)
    if channel is not None:
        from ..hf.fading import watterson
        x = watterson(x, fs, channel, rng)
    return S.add_noise(x, fs, snr_db, rng, bw), fs, {"mode": key, "name": m.name, "bandwidth99_hz": bw}


# ------------------------------------------------------------------ proofs

@dataclass
class Proof:
    passed: bool
    detail: str
    value: float = math.nan


def _envelope(x, fs, smooth_s=0.01):
    k = max(1, int(smooth_s * fs))
    return np.sqrt(np.convolve(np.abs(x) ** 2, np.ones(k) / k, "same"))


def _corr_at(v, lag):
    v = v - v.mean()
    if lag <= 0 or lag >= len(v) // 2:
        return 0.0
    return float(np.dot(v[:-lag], v[lag:]) / (np.dot(v, v) + 1e-30))


def proof_morse(x, fs, f, m):
    y = I._filter(np.asarray(x, complex), fs, f.centre_hz, max(f.bandwidth_hz, 50.0))
    env = _envelope(y, fs, 0.008)
    hi = env > 0.5 * np.quantile(env, 0.98)
    edges = np.flatnonzero(np.diff(hi.astype(int)))
    if len(edges) < 12:
        return Proof(False, "too few keyed elements")
    runs = np.diff(edges)
    on = runs[0::2] if hi[edges[0] + 1] else runs[1::2]
    on = on[(on > 0.3 * np.median(on)) & (on > 0.015 * fs)]
    if len(on) < 8:
        return Proof(False, "too few keyed elements")
    dit = np.quantile(on, 0.25)
    u = on / dit
    share = float(np.mean(((u > 0.6) & (u < 1.6)) | ((u > 2.3) & (u < 3.8))))
    dahs = float(np.mean((u > 2.3) & (u < 3.8)))
    ok = share > 0.85 and 0.1 < dahs < 0.8
    return Proof(ok, f"{share:.0%} of the elements are dits or dahs three times as long ({1.2 / (dit / fs):.0f} wpm)",
                 share)


def _read(x, fs, kind, baud):
    try:
        return B.read(x, fs, kind=kind, baud=baud)
    except Exception:                                            # noqa: BLE001 - a failed read proves nothing
        return None


def proof_ita2(x, fs, f, m):
    d, baud = None, m.baud[0]
    meas = f.fsk_baud or 0
    for b in sorted(m.baud, key=lambda b: min(abs(b - meas), abs(2 * b - meas)) / b)[:2]:
        r = _read(x, fs, "fsk", b)
        c = r and next((c for c in r.decodes if c.code.startswith("ITA2")), None)
        if c and (d is None or c.score > d.score):
            d, baud = c, b
    if not d:
        return Proof(False, "no ITA2 characters framed")
    distinct = len(set(d.text) - set(" \r\n"))
    ok = d.valid > 0.9 and distinct >= 8                     # a periodic pattern can frame, but reads as two letters
    return Proof(ok, f"{d.valid:.0%} of the characters framed as ITA2 start-stop at {baud:g} Bd "
                     f"({d.code.split(', ', 1)[-1]}, {distinct} different characters): "
                     f"'{d.text.strip()[:40]}'", d.valid)


def proof_ccir476(x, fs, f, m):
    r = _read(x, fs, "fsk", 100.0)
    d = r and next((d for d in r.decodes if d.code.startswith("CCIR")), None)
    if not d:
        return Proof(False, "no CCIR 476 words")
    env = _envelope(x, fs, 0.02)
    duty = float(np.mean(env > 0.5 * np.quantile(env, 0.95)))
    ok = d.valid > 0.85 and duty > 0.8
    return Proof(ok, f"{d.valid:.0%} of the seven-bit words have four marks (random: 27 %), sent without a break: "
                     f"'{d.text.strip()[:40]}'", d.valid)


def proof_arq_bursts(x, fs, f, m):
    env = _envelope(x, fs, 0.01)
    hi = env > 0.5 * np.quantile(env, 0.95)
    e = hi.astype(float)
    r = _corr_at(e, int(0.45 * fs))
    edges = np.flatnonzero(np.diff(hi.astype(int)))
    runs = np.diff(edges) / fs if len(edges) > 4 else np.array([])
    on = runs[0::2] if len(edges) and hi[edges[0] + 1] else runs[1::2]
    on_t = float(np.median(on)) if len(on) else math.nan
    ok = r > 0.5 and abs(on_t - 0.21) < 0.025
    return Proof(ok, f"bursts of {on_t * 1e3:.0f} ms repeating every 450 ms (correlation {r:.2f})", r)


def proof_dsc(x, fs, f, m):
    r = _read(x, fs, "fsk", 100.0)
    d = r and next((d for d in r.decodes if d.code.startswith("DSC")), None)
    if not d:
        return Proof(False, "no ten-bit words")
    return Proof(d.valid > 0.8, f"{d.valid:.0%} of the ten-bit words count their zeros right (random: 13 %)", d.valid)


def proof_hdlc(x, fs, f, m):
    r = _read(x, fs, "fsk", 300.0)
    if r is None:
        return Proof(False, "no bits")
    b = r.demod.bits.astype(int)
    nrzi = 1 - (b[1:] ^ b[:-1])
    s = "".join(map(str, nrzi))
    flags = s.count("01111110")
    pairs = s.count("0111111001111110")                   # flags back to back, as a frame's opening sends them
    expect = len(s) / 256
    ok = pairs >= 3 and flags > 2 * expect
    return Proof(ok, f"{flags} HDLC flags (01111110) after NRZI decoding, {pairs} of them back to back; random bits "
                     f"would give {expect:.0f} and none back to back", pairs)


def proof_rate(x, fs, f, m):
    baud = f.iq_baud or f.psk_baud
    e = abs(baud - m.baud[0]) / m.baud[0] if baud else 1.0
    return Proof(e < 0.005, f"symbol rate {baud:.3f} Bd against {m.baud[0]:g} ({100 * e:.2f} % off)", e)


def _costas_best(spec, frames):
    nb = spec.shape[1]
    sync = [(off + j, FT8_COSTAS[j]) for off in (0, 36, 72) for j in range(7)]
    tones = np.array([t for _, t in sync])
    ks = np.array([k for k, _ in sync])
    best, where = 0.0, (0, 0)
    for i in range(0, frames - 4 * 78):
        rows = spec[i + 4 * ks]                              # 21 x nb
        total = rows.sum() / 2                               # padding to 2n spreads each tone over two bins
        # against the whole of each symbol's spectrum: the window's sidelobes repeat the tones' pattern far from
        # them, which a ratio over the eight tones alone would take for the arrays
        idx = np.arange(nb - 15)[:, None] + 2 * tones[None, :]
        v = rows[np.arange(21)[None, :], idx].sum(axis=1) / (total + 1e-30)
        j = int(np.argmax(v))
        if v[j] > best:
            best, where = float(v[j]), (i, j)
    return best, where


def proof_costas(x, fs, f, m):
    n = int(round(fs / 6.25))
    hop = max(1, n // 4)
    if len(x) < 80 * n:
        return Proof(False, "shorter than one FT8 transmission (12.64 s)")
    frames = (len(x) - n) // hop
    win = np.hanning(n)
    # padded to twice the symbol, so bins are 3.125 Hz and a tone lands on a bin whatever the base frequency
    spec = np.abs(np.fft.fft(np.stack([x[i * hop: i * hop + n] * win for i in range(frames)]), 2 * n, axis=1)) ** 2
    spec = np.fft.fftshift(spec, axes=1)
    best, where = _costas_best(spec, frames)
    mirror, _ = _costas_best(spec[:, ::-1], frames)          # the arrays run backwards on the other sideband
    ok = best > COSTAS_MIN and best > 1.5 * mirror
    return Proof(ok, f"the three Costas arrays carry {best:.0%} of their symbols' power (noise alone: under "
                     f"{COSTAS_MIN:.0%}; mirrored: {mirror:.0%}), starting {where[0] * hop / fs:.2f} s in", best)


def proof_tone_grid(x, fs, f, m):
    e_b = abs(f.fsk_baud - m.baud[0]) / m.baud[0] if f.fsk_baud else 1.0
    e_s = abs(f.level_spacing_hz - m.shift_hz[0]) / m.shift_hz[0] if f.level_spacing_hz else 1.0
    ok = e_b < 0.02 and e_s < 0.04 and f.levels >= 6
    return Proof(ok, f"{f.levels} tones {f.level_spacing_hz:.0f} Hz apart at {f.fsk_baud:.1f} Bd (the standard: 8, "
                     f"{m.shift_hz[0]:g} Hz, {m.baud[0]:g} Bd)", max(e_b, e_s))


def proof_frame(x, fs, f, m):
    y = I._filter(np.asarray(x, complex), fs, f.centre_hz, f.bandwidth_hz)
    lags = {"mil-110": (0.2, 160 / 2400), "stanag-4285": (256 / 2400,)}[m.key]
    best = (0.0, 0.0, 0.0)
    for lag_s in lags:
        L = int(round(lag_s * fs))
        if L >= len(y) // 2:
            continue
        r = abs(np.vdot(y[:-L], y[L:])) / (np.vdot(y, y).real + 1e-30)
        bg = [abs(np.vdot(y[:-k], y[k:])) / (np.vdot(y, y).real + 1e-30)
              for k in np.linspace(0.6 * L, 1.4 * L, 25).astype(int) if abs(k - L) > 0.05 * L]
        ratio = r / (np.median(bg) + 1e-12)
        if r > best[0]:
            best = (r, lag_s, ratio)
    r, lag_s, ratio = best
    ok = r > 0.12 and ratio > 4
    return Proof(ok, f"the signal repeats itself after {lag_s * 1e3:.1f} ms (correlation {r:.2f}, {ratio:.0f} times "
                     "the lags around it)", r)


def proof_cyclic_prefix(x, fs, f, m):
    tu = f.cp_symbol_s
    if not (tu > 0 and f.cp > 0.03):
        return Proof(False, "no cyclic prefix found")
    mode, ref = min(DRM_TU_S.items(), key=lambda kv: abs(kv[1] - tu))
    e = abs(tu - ref) / ref
    return Proof(e < 0.02, f"cyclic prefix fits a useful symbol of {tu * 1e3:.2f} ms: robustness mode {mode} "
                           f"({ref * 1e3:.2f} ms)", e)


def proof_line_rate(x, fs, f, m):
    z = I._filter(np.asarray(x, complex), fs, f.centre_hz, f.bandwidth_hz)
    z = z / (np.abs(z) + 1e-12)
    fi = np.angle(z[1:] * np.conj(z[:-1]))
    k = max(1, int(0.002 * fs))
    fi = np.convolve(fi, np.ones(k) / k, "same")[::k]
    fsd = fs / k
    best = max(((_corr_at(fi, int(fsd * 60 / lpm)), lpm) for lpm in WEFAX_LPM), key=lambda v: v[0])
    return Proof(best[0] > 0.4, f"the frequency repeats line by line at {best[1]} lines a minute (correlation "
                                f"{best[0]:.2f})", best[0])


def proof_ticks(x, fs, f, m):
    env = np.abs(np.asarray(x, complex))
    if len(env) < 3 * fs or fs < 3000:
        return Proof(False, "shorter than three seconds, or too narrow a box for the 1 kHz ticks")
    env = env - env.mean()
    fr = np.fft.rfftfreq(len(env), 1 / fs)
    band = np.fft.irfft(np.fft.rfft(env) * ((fr > 800) & (fr < 1400)), len(env))   # WWV's 1000 Hz, WWVH's 1200 Hz
    tick = np.convolve(band ** 2, np.ones(int(0.005 * fs)), "same")
    r = _corr_at(tick, int(fs))
    sec = int(fs)
    fold = tick[: len(tick) // sec * sec].reshape(-1, sec).mean(axis=0)
    peak = float(fold.max() / (np.median(fold) + 1e-30))
    return Proof(r > 0.1 and peak > 4.5, f"a mark repeats every 1.000 s (correlation {r:.2f}; the folded second peaks "
                                       f"{peak:.0f} times its median)", r)


def proof_dmt_grid(x, fs, f, m):
    from .vdsl import check
    r = check(x, fs)
    return Proof(bool(r.get("found")), r["detail"], r.get("contrast", math.nan))


PROOFS = {"dmt_grid": proof_dmt_grid, "morse": proof_morse, "ita2": proof_ita2, "ccir476": proof_ccir476, "arq_bursts": proof_arq_bursts,
          "dsc": proof_dsc, "hdlc": proof_hdlc, "rate": proof_rate, "costas": proof_costas,
          "tone_grid": proof_tone_grid, "frame": proof_frame, "cyclic_prefix": proof_cyclic_prefix,
          "line_rate": proof_line_rate, "ticks": proof_ticks}


# ------------------------------------------------------------------ matching

def _near(v, targets, tol):
    if not targets:
        return 1.0, ""
    if not v or not np.isfinite(v):
        return 0.5, "not measured"
    t = min(targets, key=lambda a: abs(v - a) / a)
    e = abs(v - t) / t
    return float(math.exp(-(e / tol) ** 2)), f"{v:.4g} against {t:g}"


def fit(m: Mode, ident) -> tuple:
    """How well the identifier's measurements fit mode ``m``: (score 0..1, reasons)."""
    f = ident.features
    label = ident.label if ident.label != "Unknown" else ident.guess
    reasons = []
    if label not in m.classes:
        # fading fools the identifier's class (an FSK signal whose tones fade unequally looks keyed): a mode whose
        # proof reads the signal's own structure is still tried, at a lower score, when the measurements show its
        # family (discrete tones for FSK, a symbol clock for PSK)
        fsk_seen = f.levels >= 2 and f.level_sharpness > 0.5 and f.fsk_line > 9
        fam = {"2FSK", "4FSK", "MFSK", "MSK"} & set(m.classes) and fsk_seen
        lo, hi = m.width_hz
        fam = fam or ({"BPSK", "QPSK", "8PSK", "QAM"} & set(m.classes) and lo <= f.bandwidth_hz <= hi)
        if not (m.proof in STRUCTURAL and fam):
            return 0.0, [f"shows as {label}, the mode as {' or '.join(m.classes)}"]
        s = 0.4
        reasons.append(f"shows as {label}, but its {'tones' if fsk_seen else 'symbols'} fit; left to the proof")
        label = m.classes[0]
    else:
        s = 1.0 if ident.label != "Unknown" else 0.6
        reasons.append(f"{label}" + ("" if ident.label != "Unknown" else " (the identifier's best guess)"))
    if m.baud:
        tol = 0.04
        if label in ("2FSK", "4FSK", "MFSK"):
            baud = f.fsk_baud
        elif label == "MSK":
            baud, tol = f.msk_sep_hz, 0.15                   # the line pair measures the rate only roughly
        elif label == "CW":
            baud = None
        else:
            baud = f.iq_baud or f.psk_baud
        if baud is not None:
            sb, why = _near(baud, m.baud, tol)
            # start-stop codes with 1.5 stop bits show twice their rate
            if m.proof == "ita2" and baud:
                sb2, why2 = _near(baud / 2, m.baud, 0.04)
                if sb2 > sb:
                    sb, why = sb2, f"{baud:.4g} = twice {baud / 2:.4g}, the half bits of 1.5 stop bits"
            if m.proof and sb < 0.3:
                sb = 0.3                                     # a rate measured wrong should not stop a proof
                why += " (off, left to the proof)"
            s *= sb
            reasons.append(f"rate {why} Bd")
    if m.shift_hz and label in ("2FSK", "4FSK", "MFSK"):
        ss, why = _near(f.level_spacing_hz, m.shift_hz, 0.12)
        s *= ss
        reasons.append(f"{'shift' if label == '2FSK' else 'spacing'} {why} Hz")
    if m.tones and label in ("MFSK", "4FSK"):
        st = math.exp(-((f.levels - m.tones) / 2.0) ** 2)
        s *= st
        reasons.append(f"{f.levels} tones against {m.tones}")
    lo, hi = m.width_hz
    bw = f.bandwidth_hz
    sw = 1.0 if lo <= bw <= hi else math.exp(-(math.log(bw / (lo if bw < lo else hi)) / 0.35) ** 2)
    s *= sw
    reasons.append(f"{bw:.0f} Hz wide ({lo:g} to {hi:g})")
    return float(s), reasons


# How often a name was right, by what the namer said, over the test signals of tools/build_recognition.py (19 modes,
# 0 to 30 dB, white noise and the good, moderate and poor F.1487 channels; docs/recognition). The namer's own
# confidence undersells "probable" (it says 75 %, and such names were right 97 % of the time) and oversells the
# weakest probable names. Held out (fitted on even trials, scored on odd ones) this correction cut the expected
# calibration error from 0.061 to 0.014. It holds for signals like the test signals; a real band is not that mix.
CHANCE_RIGHT = {"proved": 0.974, "probable": 0.973, "probable_weak": 0.361}
PROBABLE_WEAK = 0.55                   # probable names below this confidence


def chance_right(status: str, confidence: float) -> float | None:
    """How often a name given with this status and confidence was right in the tests (None for unknown)."""
    if status == "proved":
        return CHANCE_RIGHT["proved"]
    if status == "probable":
        return CHANCE_RIGHT["probable" if confidence >= PROBABLE_WEAK else "probable_weak"]
    return None


@dataclass
class Naming:
    name: str
    key: str | None
    status: str                         # "proved", "probable" or "unknown"
    confidence: float
    reasons: list
    proof: Proof | None
    identification: object
    others: list = field(default_factory=list)   # [(name, status, score, reason)]

    @property
    def chance_right(self) -> float | None:
        """How often names given like this one were right in the tests (see :data:`CHANCE_RIGHT`)."""
        return chance_right(self.status, self.confidence)

    def summary(self) -> str:
        head = f"{self.name}: {self.status}"
        if self.status != "unknown":
            head += f" ({self.confidence:.0%}; names like this were right {self.chance_right:.0%} of the time in tests)"
        lines = [head]
        if self.proof is not None:
            lines.append(("proof: " if self.proof.passed else "proof not passed: ") + self.proof.detail)
        lines.append("fit: " + "; ".join(self.reasons))
        for n, st, sc, why in self.others[:4]:
            lines.append(f"  also {n}: {st}, {sc:.0%} ({why})")
        return "\n".join(lines)


def name(x, fs: float, top: int = 4, try_mirror: bool = True) -> Naming:
    """Name the HF mode of the signal in a box (see the module notes). When nothing is proved, the box mirrored about
    its centre (the other sideband) is tried too, and a mode proved only that way is reported as received inverted."""
    r = _name(x, fs, top)
    if r.status == "proved" or not try_mirror:
        return r
    m = _name(np.conj(np.asarray(x, complex)), fs, top)
    if m.status == "proved":
        m.name += " (inverted sideband)"
        m.reasons.insert(0, "proved only once mirrored: received on the other sideband")
        return m
    return r


def _name(x, fs: float, top: int = 4) -> Naming:
    ident = I.identify(x, fs)
    fits = sorted(((fit(m, ident), m) for m in LIBRARY), key=lambda v: -v[0][0])
    ranked = []
    for (score, reasons), m in fits:
        if score < 0.15:
            continue
        pr = PROOFS[m.proof](x, fs, ident.features, m) if m.proof else None
        if pr is not None and pr.passed:
            status, conf = "proved", 0.9 + 0.1 * score
        elif pr is None:
            status, conf = "probable", 0.75 * score
        else:
            status, conf = "probable", 0.3 * score            # a proof that fails counts against the mode
        ranked.append((conf, status, m, reasons, pr))
        if len(ranked) >= top + 1:
            break
    ranked.sort(key=lambda v: (v[1] != "proved", -v[0]))
    if not ranked or (ranked[0][1] != "proved" and ranked[0][0] < 0.35):
        p = ", ".join(f"{k} {v}" for k, v in ident.params.items())
        label = ident.label if ident.label != "Unknown" else f"Unknown (best guess {ident.guess})"
        others = [(m.name, st, c, r[-1] if r else "") for c, st, m, r, _ in ranked[:top]]
        return Naming("Unknown", None, "unknown", 0.0, [f"{label}: {p}" if p else label], None, ident, others)
    conf, status, m, reasons, pr = ranked[0]
    others = [(mm.name, st, c, (pp.detail if pp is not None else rr[-1])) for c, st, mm, rr, pp in ranked[1:top + 1]]
    return Naming(m.name, m.key, status, float(conf), reasons, pr, ident, others)


# ------------------------------------------------------------------ curves, demo, command

def curves(keys=None, snrs=(5, 10, 15, 20, 30), trials: int = 5, channel=None, seed: int = 1) -> dict:
    """For each mode and SNR: (proved right, probable right, wrong name, unknown) out of ``trials``."""
    keys = keys or [m.key for m in LIBRARY]
    out = {}
    for ki, k in enumerate(keys):
        out[k] = {}
        for si, snr in enumerate(snrs):
            pr = pb = wr = un = 0
            for t in range(trials):
                x, fs, truth = make(k, snr, np.random.default_rng([seed, ki, si, t]), channel=channel)
                r = name(x, fs)
                if r.key == k:
                    if r.status == "proved":
                        pr += 1
                    else:
                        pb += 1
                elif r.key is None:
                    un += 1
                else:
                    wr += 1
            out[k][snr] = (pr, pb, wr, un)
    return out


def trials(keys=None, snrs=(0, 5, 10, 15, 20, 30), n: int = 10, channels=(None,), seed: int = 1):
    """One record per test signal named: the mode sent, the SNR, the channel, the trial number, and what came back.

    Each record is ``(key, snr, channel, trial, named_key, status, confidence)``, with ``named_key`` None for
    unknown. The random draws are those of :func:`curves` for the same seed, so the counts agree with it.
    """
    keys = keys or [m.key for m in LIBRARY]
    index = {m.key: i for i, m in enumerate(LIBRARY)}
    out = []
    for ch in channels:
        for k in keys:
            ki = index[k]
            for si, snr in enumerate(snrs):
                for t in range(n):
                    x, fs, _ = make(k, snr, np.random.default_rng([seed, ki, si, t]), channel=ch)
                    r = name(x, fs)
                    out.append((k, snr, ch or "awgn", t, r.key, r.status, round(float(r.confidence), 4)))
    return out


def run(plots: bool = True, snr_db: float = 15.0, seed: int = 3):
    """Name one test signal of every mode. Returns (lines, figures, data)."""
    rng = np.random.default_rng(seed)
    lines, rows = [], []
    for m in LIBRARY:
        x, fs, truth = make(m.key, snr_db, rng)
        r = name(x, fs)
        right = r.key == m.key
        rows.append((m, r))
        lines.append(f"{m.name} ({'right' if right else 'WRONG'}):")
        lines += ["  " + ln for ln in r.summary().splitlines()[:3]]
    n_proved = sum(r.key == m.key and r.status == "proved" for m, r in rows)
    n_right = sum(r.key == m.key for m, r in rows)
    lines.insert(0, f"{len(LIBRARY)} modes, one test signal each at {snr_db:g} dB: {n_right} named right, {n_proved} of "
                    f"them proved\n")
    figs = {}
    if plots:
        figs["modes"] = figure(seed)
    return lines, figs, {"rows": rows}


def figure(seed: int = 3):
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    x, fs, _ = make("ft8", 3.0, rng)
    n = int(fs / 6.25)
    hop = n // 4
    frames = (len(x) - n) // hop
    spec = np.abs(np.fft.fftshift(np.fft.fft(np.stack([x[i * hop: i * hop + n] * np.hanning(n)
                                                        for i in range(frames)]), axis=1), axes=1)) ** 2
    fr = np.fft.fftshift(np.fft.fftfreq(n, 1 / fs))
    ax[0].imshow(10 * np.log10(spec.T + 1e-9), origin="lower", aspect="auto",
                 extent=[0, frames * hop / fs, fr[0], fr[-1]], cmap="magma", vmin=np.percentile(10 * np.log10(spec), 30))
    ax[0].set_ylim(-40, 40)
    for off in (0, 36, 72):
        ax[0].axvspan(1.0 + off * 0.16, 1.0 + (off + 7) * 0.16, facecolor="none", edgecolor="white", lw=1.2, ls="--")
    ax[0].set_xlabel("time, s")
    ax[0].set_ylabel("Hz")
    ax[0].set_title("FT8 at 3 dB: the three Costas arrays (dashed) prove it", fontsize=9, loc="left")
    for key, col, lags in (("stanag-4285", "#1c7ed6", (256 / 2400,)), ("mil-110", "#e03131", (0.2, 160 / 2400))):
        x, fs, _ = make(key, 10.0, rng, seconds=3.0)
        Ls = np.arange(int(0.02 * fs), int(0.25 * fs), 2)
        e = np.vdot(x, x).real
        r = [abs(np.vdot(x[:-L], x[L:])) / e for L in Ls]
        ax[1].plot(Ls / fs * 1e3, r, color=col, lw=0.9, label=BY_KEY[key].name)
        for lg in lags:
            ax[1].axvline(lg * 1e3, color=col, ls=":", lw=0.8)
    ax[1].set_xlabel("lag, ms")
    ax[1].set_ylabel("|autocorrelation|")
    ax[1].legend(fontsize=7.5)
    ax[1].set_title("2400 Bd PSK at 10 dB: the frame tells the two apart", fontsize=9, loc="left")
    names = [m.name.split(" (")[0] for m in LIBRARY]
    proof = ["yes" if m.proof else "no" for m in LIBRARY]
    groups = [m.group for m in LIBRARY]
    ax[2].axis("off")
    tab = ax[2].table(cellText=list(zip(names, groups, proof)), colLabels=["Mode", "Group", "Proof test"],
                      loc="center", cellLoc="left", colLoc="left")
    tab.auto_set_font_size(False)
    tab.set_fontsize(7)
    tab.scale(1, 0.95)
    ax[2].set_title("The library", fontsize=9, loc="left")
    fig.tight_layout()
    return fig


def command(args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if args.input:
        from .. import recordings
        rec = recordings.read(args.input, fmt=args.fmt, samples=args.samples, offset=args.start)
        fs = rec.sample_rate or args.fs
        if not fs:
            raise SystemExit("the recording does not give its sample rate: pass --fs")
        x = rec.x[args.channel]
        if args.width_hz:
            x, fs = I.cut(x, fs, args.centre_hz, args.width_hz)
        print(name(x, fs).summary())
        return
    if args.list:
        for m in LIBRARY:
            print(f"{m.name:36s} {m.group:24s} {'proof: ' + m.proof if m.proof else 'no proof test':24s} {m.source}")
        return
    lines, figs, _ = run(snr_db=args.snr)
    print("\n".join(lines))
    if args.curves:
        snrs = tuple(float(v) for v in args.snrs.split(","))
        cv = curves(snrs=snrs, trials=args.trials, channel=args.fading)
        print(f"\nNamed right (proved + probable), wrong, unknown; {args.trials} trials a point"
              + (f", through the {args.fading} channel" if args.fading else "") + ":")
        for k, row in cv.items():
            print(f"  {BY_KEY[k].name[:34]:34s} " + "  ".join(f"{int(s)}:{v[0]}+{v[1]}/{v[2]}/{v[3]}"
                                                           for s, v in row.items()))
    figs["modes"].savefig(args.out, dpi=120, bbox_inches="tight")
    plt.close(figs["modes"])
    print(f"wrote {args.out}")
