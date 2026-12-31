"""VDSL2 leaking from telephone lines, recognised by its tone grid; and the inverted-sideband check.

**VDSL2** (ITU-T G.993.2) sends discrete multitone on telephone pairs up to 17.7 MHz (30 MHz in profile 30a), and an
unbalanced line radiates it across the HF band as a raised noise floor that is, looked at closely, a comb of
carriers exactly 4.3125 kHz apart (8.625 kHz in profile 30a), with gaps where the band plan changes direction and
notches where the modem is told to spare the amateur bands. :func:`check` finds the comb in a wide box: the power
summed over every 4.3125 kHz against the same sum at other offsets. With the box's real centre frequency it also
checks that the tones sit on the grid itself (tone ``n`` at ``n x 4.3125`` kHz), names the band of band plan 998
(G.993.2 Annex B) each lies in, and lists which tones are on, which are off, and which of the off ones fall in an
amateur band (a notch, G.993.2's RFI bands).

**Inverted sideband.** A signal received on the other sideband comes out mirrored: an FSK signal's tones swap, FT8's
Costas arrays run backwards, an SSB voice reads as the other sideband. Mirroring a box about its centre is taking the
complex conjugate. :func:`sideband` names a box both ways round with the mode namer and says which way its proof
passes, and the mode namer itself tries the mirror image when no proof passes the right way round.

References
----------
* ITU-T G.993.2, *Very high speed digital subscriber line transceivers 2 (VDSL2)*, 2019: subcarrier spacing
  4.3125 kHz (8.625 kHz in profile 30a), 4000 DMT symbols a second, band plan 998 (Annex B), RFI bands.
* ITU-T G.997.1 (line state and the per-tone bit table that the "tone state" stands for).
"""

from __future__ import annotations

import math

import numpy as np

SPACING_HZ = 4312.5
SPACING_30A_HZ = 8625.0
SYMBOL_RATE = 4000.0
# band plan 998 (G.993.2 Annex B, 998ADE17), Hz: (name, start, stop, direction)
PLAN_998 = [("US0", 25e3, 138e3, "up"), ("DS1", 138e3, 3.0e6, "down"), ("US1", 3.0e6, 5.1e6, "up"),
            ("DS2", 5.1e6, 7.05e6, "down"), ("US2", 7.05e6, 12.0e6, "up"), ("DS3", 12.0e6, 17.664e6, "down")]
# amateur bands a VDSL2 modem notches (G.993.2 RFI bands), Hz
AMATEUR = [(1.81e6, 2.0e6), (3.5e6, 4.0e6), (7.0e6, 7.3e6), (10.1e6, 10.15e6), (14.0e6, 14.35e6),
           (18.068e6, 18.168e6), (21.0e6, 21.45e6), (24.89e6, 24.99e6), (28.0e6, 29.7e6)]


def band_of(f_hz: float) -> str:
    for name, a, b, d in PLAN_998:
        if a <= f_hz < b:
            return f"{name} ({d}stream)"
    return "outside band plan 998"


def in_amateur(f_hz: float) -> bool:
    return any(a <= f_hz <= b for a, b in AMATEUR)


def make(centre_hz: float = 7.1e6, fs: float = 500e3, seconds: float = 0.25, notch: bool = True, inr_db: float = 15.0,
         rng=None) -> tuple:
    """A box of VDSL2 leakage around ``centre_hz``: every tone of the band plan in the box, with a random level for
    the line's coupling, random QAM each DMT symbol (4000 a second, with the cyclic extension), the amateur bands
    notched if ``notch``, and white noise ``inr_db`` below the tones' mean. Returns (x, fs, truth)."""
    rng = np.random.default_rng(rng)
    nsym = int(seconds * SYMBOL_RATE)
    n_fft = int(round(fs / SPACING_HZ))                      # samples in one DMT symbol's useful part
    fs = n_fft * SPACING_HZ                                   # so that the tones fall on the FFT's bins
    n_sym = int(round(fs / SYMBOL_RATE))                      # with the cyclic extension
    k_lo = int(math.ceil((centre_hz - 0.45 * fs) / SPACING_HZ))
    k_hi = int(math.floor((centre_hz + 0.45 * fs) / SPACING_HZ))
    ks = np.arange(k_lo, k_hi + 1)
    f_abs = ks * SPACING_HZ
    on = np.array([band_of(f) != "outside band plan 998" and not (notch and in_amateur(f)) for f in f_abs])
    level = 10 ** (rng.normal(0, 2.0, len(ks)) / 20) * on
    out = []
    t = np.arange(n_sym) / fs
    base = f_abs - centre_hz
    for _ in range(nsym):
        qam = (rng.choice([-3, -1, 1, 3], len(ks)) + 1j * rng.choice([-3, -1, 1, 3], len(ks))) / math.sqrt(10)
        ph = np.exp(2j * np.pi * np.outer(t - (n_sym - n_fft) / fs, base))
        out.append(ph @ (level * qam))
    x = np.concatenate(out)
    p = np.mean(np.abs(x) ** 2)
    noise = math.sqrt(p / 10 ** (inr_db / 10) / 2)
    x = x + noise * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))
    return x, fs, {"tones": ks[on], "notched": ks[(~on) & np.array([in_amateur(f) for f in f_abs])],
                   "centre_hz": centre_hz}


def _psd(x, fs, res_hz):
    n = 1 << int(round(math.log2(fs / res_hz)))
    n = min(n, len(x))
    win = np.hanning(n)
    k = len(x) // n
    p = np.zeros(n)
    for i in range(k):
        p += np.abs(np.fft.fft(x[i * n:(i + 1) * n] * win)) ** 2
    return np.fft.fftshift(np.fft.fftfreq(n, 1 / fs)), np.fft.fftshift(p / max(k, 1))


def _cyclic_extension(x, fs, spacing, rate):
    """How strongly the box repeats itself one useful symbol (1 / spacing) later, folded over the DMT symbol period
    (1 / rate): (contrast of the fold's peak over its median, the symbol start in samples, the useful length L and the
    period P in samples)."""
    L = int(round(fs / spacing))
    P = int(round(fs / rate))
    if P <= L or len(x) < 20 * P:
        return 0.0, 0, L, P
    c = x[:-L] * np.conj(x[L:])
    g = P - L                                                    # the extension's length
    run = np.convolve(c, np.ones(g), "valid")
    nsym = len(run) // P
    fold = np.abs(run[: nsym * P].reshape(nsym, P).sum(axis=0))
    i = int(np.argmax(fold))
    return float(fold[i] / (np.median(fold) + 1e-30)), i, L, P


def check(x, fs: float, centre_hz: float | None = None) -> dict:
    """Look for VDSL2 in a box (see the module notes). A DMT symbol is a useful part of ``1 / 4312.5`` s plus a cyclic
    extension, 4000 of them a second, so the signal repeats itself one useful part later, at the same point of every
    symbol: that is the test. Each tone's state then comes from an FFT of each symbol's useful part, aligned on the
    extension. Returns a dict with ``found``, the profile, the contrast, the tones, their states and, with
    ``centre_hz``, their indices on the 4.3125 kHz grid, the band of each and the notched amateur bands."""
    x = np.asarray(x, complex)
    if fs < 8 * SPACING_HZ:
        return {"found": False, "detail": f"a box {fs / 1e3:.0f} kHz wide holds too few 4.3125 kHz tones"}
    best = max(((_cyclic_extension(x, fs, sp, rt), sp, rt) for sp, rt in ((SPACING_HZ, SYMBOL_RATE),
                                                                          (SPACING_30A_HZ, 2 * SYMBOL_RATE))),
               key=lambda v: v[0][0])
    (contrast, start, L, P), spacing, rate = best
    found = contrast > 8.0                                      # noise alone: 2 to 3.5
    out = {"found": found, "spacing_hz": spacing, "contrast": contrast,
           "profile": "30a" if spacing == SPACING_30A_HZ else "8a to 17a",
           "detail": (f"the box repeats itself {1e6 / spacing:.1f} us later at the same point of every {1e6 / rate:.0f} "
                      f"us symbol ({contrast:.0f} times the fold's median): DMT with VDSL2's {spacing / 1e3:.4g} kHz "
                      "tones" if found else f"no VDSL2 cyclic extension (fold contrast {contrast:.1f})")}
    if not found:
        return out
    # align on the symbols, take off the grid's offset from the box's centre, and read each tone
    nsym = (len(x) - start - L) // P
    if centre_hz is not None:
        frac = -((centre_hz / spacing) % 1.0)                   # tones sit at n x spacing, not at the box's centre
        frac = frac + 1 if frac < -0.5 else frac
        t = np.arange(len(x)) / fs
        x = x * np.exp(-2j * np.pi * frac * spacing * t)
    else:
        frac = 0.0
    # the extension is the useful part's last samples copied in front, so the useful part starts after it
    seg0 = start + (P - L)
    blocks = np.stack([x[seg0 + k * P: seg0 + k * P + L] for k in range(nsym) if seg0 + k * P + L <= len(x)])
    pw = np.mean(np.abs(np.fft.fft(blocks, axis=1)) ** 2, axis=0)
    fb = np.fft.fftfreq(L, 1 / fs)
    keep = np.abs(fb) < 0.45 * fs
    fb, pw = np.fft.fftshift(fb), np.fft.fftshift(pw)
    keep = np.fft.fftshift(keep)
    fb, pw = fb[keep], pw[keep]
    lev = 10 * np.log10(pw + 1e-30)
    floor = float(np.percentile(lev, 10))
    top = float(np.percentile(lev, 90))
    active = lev > floor + 0.5 * (top - floor) if top - floor > 6 else np.zeros(len(lev), bool)
    out.update({"tone_freqs_hz": fb + frac * spacing, "tone_db": lev, "active": active,
                "n_active": int(active.sum()), "n_tones": int(len(lev))})
    if centre_hz is not None:
        fabs = centre_hz + fb + frac * spacing
        idx = np.round(fabs / spacing).astype(int)
        out["tone_index"] = idx
        bands = {}
        for fa, a in zip(fabs, active):
            bands.setdefault(band_of(fa), [0, 0])[0 if a else 1] += 1
        out["bands"] = bands
        out["notched_bands"] = [(lo, hi) for lo, hi in AMATEUR
                                if any(lo <= fa <= hi for fa in fabs)
                                and not any(a for fa, a in zip(fabs, active) if lo <= fa <= hi)]
        out["detail"] += f"; tones {idx[0]} to {idx[-1]} of the grid, {out['n_active']} of {len(idx)} on"
    return out


def sideband(x, fs: float) -> dict:
    """Name a box both ways round (as received, and mirrored about its centre) and say which way the mode namer's
    proof passes."""
    from . import modes
    a = modes.name(x, fs, try_mirror=False)
    b = modes.name(np.conj(np.asarray(x, complex)), fs, try_mirror=False)
    if a.status == "proved" and b.status != "proved":
        verdict = "as received"
    elif b.status == "proved" and a.status != "proved":
        verdict = "inverted: the signal was received on the other sideband"
    elif a.status == "proved":
        verdict = "either way (the mode is symmetric)"
    else:
        verdict = "neither way proves a mode"
    return {"verdict": verdict, "as_received": a, "mirrored": b}


# ------------------------------------------------------------------ demo

def run(plots: bool = True, seed: int = 4):
    """VDSL2 leakage on 40 m with the amateur band notched, and a mirrored FT8 and SITOR. Returns (lines, figures,
    data)."""
    from . import modes
    rng = np.random.default_rng(seed)
    x, fs, truth = make(7.1e6, rng=rng)
    r = check(x, fs, 7.1e6)
    lines = [f"VDSL2 leakage in a {fs / 1e3:.0f} kHz box at 7.1 MHz: " + r["detail"],
             f"  {r['n_active']} of {r['n_tones']} tones on; by band: "
             + "; ".join(f"{k}: {v[0]} on, {v[1]} off" for k, v in r["bands"].items()),
             "  notched amateur bands: " + (", ".join(f"{lo / 1e6:g}-{hi / 1e6:g} MHz" for lo, hi in r["notched_bands"])
                                            or "none")]
    rng2 = np.random.default_rng(seed + 1)
    noise = rng2.standard_normal(len(x)) + 1j * rng2.standard_normal(len(x))
    rn = check(noise, fs, 7.1e6)
    lines.append(f"White noise in the same box: {rn['detail']}")
    data = {"vdsl": r, "noise": rn}
    for key in ("ft8", "sitor-b"):
        y, fsy, _ = modes.make(key, 15, rng)
        s = sideband(np.conj(y), fsy)
        lines.append(f"{modes.BY_KEY[key].name} received on the other sideband: {s['verdict']}; named "
                     f"{s['mirrored'].name} ({s['mirrored'].status}) once mirrored")
        data[key] = s
    figs = {}
    if plots:
        figs["vdsl"] = figure(x, fs, r)
    return lines, figs, data


def figure(x, fs, r):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
    f, p = _psd(x, fs, SPACING_HZ / 24)
    ax[0].plot((7.1e6 + f) / 1e6, 10 * np.log10(p + 1e-30), color="#1c7ed6", lw=0.6)
    for lo, hi in AMATEUR:
        ax[0].axvspan(lo / 1e6, hi / 1e6, color="#f08c00", alpha=0.12)
    ax[0].set_xlim((7.1e6 + f[0]) / 1e6, (7.1e6 + f[-1]) / 1e6)
    ax[0].set_xlabel("MHz")
    ax[0].set_ylabel("dB")
    ax[0].set_title("VDSL2 leakage at 7.1 MHz: a flat floor to the eye, the 40 m band notched (shaded)", fontsize=9,
                    loc="left")
    tf = (7.1e6 + r["tone_freqs_hz"]) / 1e6
    ax[1].scatter(tf[r["active"]], r["tone_db"][r["active"]], s=6, color="#1c7ed6", label="on")
    ax[1].scatter(tf[~r["active"]], r["tone_db"][~r["active"]], s=6, color="#e03131", label="off")
    for lo, hi in AMATEUR:
        ax[1].axvspan(lo / 1e6, hi / 1e6, color="#f08c00", alpha=0.12)
    ax[1].set_xlim(tf[0], tf[-1])
    ax[1].set_xlabel("MHz")
    ax[1].set_ylabel("tone level, dB")
    ax[1].legend(fontsize=7.5)
    ax[1].set_title("Each tone, read from the symbols' useful parts", fontsize=9, loc="left")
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
        r = check(rec.x[args.channel], fs, args.centre_mhz * 1e6 if args.centre_mhz else None)
        print(r["detail"])
        if r.get("found"):
            print(f"{r['n_active']} of {r['n_tones']} tones on")
            for k, v in r.get("bands", {}).items():
                print(f"  {k}: {v[0]} on, {v[1]} off")
            for lo, hi in r.get("notched_bands", []):
                print(f"  notched: {lo / 1e6:g} to {hi / 1e6:g} MHz")
        return
    lines, figs, _ = run()
    print("\n".join(lines))
    figs["vdsl"].savefig(args.out, dpi=120, bbox_inches="tight")
    plt.close(figs["vdsl"])
    print(f"wrote {args.out}")
