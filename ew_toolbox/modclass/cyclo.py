"""The cyclic spectrum: spectral correlation and coherence by the FFT accumulation method.

A stationary signal's spectrum says how much power sits at each frequency. A cyclostationary one, which is what
every digital modulation is, also correlates its spectrum with itself shifted by certain *cycle frequencies*
alpha: the symbol rate and its multiples, twice the carrier, the carrier plus and minus the symbol rate. Noise
correlates at no alpha but zero. So the plane of frequency against cycle frequency shows a modulation's skeleton:
where its features sit, and how strong, tells its kind and measures its rate and carrier, even where the power
spectrum shows only a hump.

Two functions of the plane (Gardner, *Statistical Spectral Analysis*, 1988; Gardner, Napolitano and Paura,
"Cyclostationarity: half a century of research," Signal Processing 86, 2006):

- the **non-conjugate** spectral correlation S_x^alpha(f), of X(f + alpha/2) with X*(f - alpha/2): features at the
  symbol rate (any linear modulation with excess bandwidth), at the hop rate of FSK, at the chip rate of DSSS;
- the **conjugate** one S_{xx*}^alpha(f), of X(f + alpha/2) with X(alpha/2 - f): features only for signals whose
  constellation is not circular, at twice the carrier (BPSK, AM, ASK, OOK and CW), at twice the carrier plus and
  minus the symbol rate (BPSK) and at the two tones' sum (FSK); none for QPSK, 8PSK, square QAM or FM.

Each is shown as the *spectral coherence*, the correlation divided by the power at the two frequencies it joins:
a number from 0 to 1 whatever the signal's level, so noise and weak features can be compared across a box.

The estimate is the FFT accumulation method (Roberts, Brown and Loomis, "Computationally efficient algorithms for
cyclic spectral analysis," IEEE SP Magazine, April 1991): short transforms channelise the signal, each pair of
channels is multiplied and a second, long transform over time resolves alpha within the pair's cell. To stand up to
fading the coherence is averaged in magnitude over successive blocks (``blocks``), so a feature whose phase wanders
with the channel still adds up.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FEATURE_MIN = 3.5          # a feature this many times the profile's median is there (noise: 1.5 to 1.8)


@dataclass
class Cyclic:
    """A spectral-coherence plane and what it shows."""

    f: np.ndarray                 # frequency axis, Hz (from the box's centre)
    alpha: np.ndarray             # cycle-frequency axis, Hz
    plane: np.ndarray             # coherence magnitude, (len(alpha), len(f)); NaN where the method puts no point
    conj: bool
    fs: float
    blocks: int

    def profile(self) -> np.ndarray:
        """The cycle-frequency profile: the strongest coherence at each alpha, over all f."""
        with np.errstate(all="ignore"):
            p = np.nanmax(np.where(np.isnan(self.plane), -1.0, self.plane), axis=1)
        return np.clip(p, 0.0, None)

    def floor(self) -> float:
        """What noise gives in this plane: the median of the profile."""
        return float(np.median(self.profile()))

    def peak(self, lo_hz: float = 0.0, hi_hz: float | None = None, two_sided: bool = True):
        """The strongest alpha between ``lo_hz`` and ``hi_hz`` (in absolute value if ``two_sided``):
        (alpha in Hz, coherence, coherence over the profile's median)."""
        p, a = self.profile(), self.alpha
        hi = np.inf if hi_hz is None else hi_hz
        aa = np.abs(a) if two_sided else a
        sel = (aa >= lo_hz) & (aa <= hi)
        if not sel.any():
            return 0.0, 0.0, 0.0
        i = np.flatnonzero(sel)[int(np.argmax(p[sel]))]
        fl = max(self.floor(), 1e-6)
        return float(a[i]), float(p[i]), float(p[i] / fl)


def _frames(x, nfft, hop, count, start):
    idx = start + np.arange(count) * hop
    return idx, x[idx[:, None] + np.arange(nfft)[None, :]]


def fam(x, fs: float, nfft: int = 64, frames: int = 256, blocks: int | None = None, conj: bool = False) -> Cyclic:
    """Spectral coherence of ``x`` (complex baseband, sample rate ``fs``) by the FFT accumulation method.

    ``nfft`` sets the frequency resolution (fs / nfft); ``frames`` short transforms, a quarter of ``nfft`` apart,
    make one block and set the cycle resolution, fs / (frames * nfft / 4). Successive blocks are averaged in
    magnitude; by default as many as the signal holds, up to 16.
    """
    x = np.asarray(x, dtype=complex)
    x = x - x.mean()
    hop = nfft // 4
    need = (frames - 1) * hop + nfft
    if len(x) < need:
        frames = max(8, 2 ** int(np.floor(np.log2(max((len(x) - nfft) // hop + 1, 8)))))
        need = (frames - 1) * hop + nfft
        if len(x) < need:
            raise ValueError(f"too short for a cyclic spectrum: {len(x)} samples, at least {need} needed")
    nblk = max(1, min(16, len(x) // need)) if blocks is None else max(1, min(blocks, len(x) // need))
    win = np.hamming(nfft)
    win2 = np.hamming(frames)
    fk = (np.arange(nfft) - nfft // 2) * fs / nfft
    dq = (np.arange(frames) - frames // 2) * fs / (frames * hop)
    keep = np.abs(dq) <= fs / (2 * nfft) + 1e-9
    dq = dq[keep]

    acc = None
    for b in range(nblk):
        idx, fr = _frames(x, nfft, hop, frames, b * need)
        X = np.fft.fftshift(np.fft.fft(fr * win, axis=1), axes=1)
        X *= np.exp(-2j * np.pi * fk[None, :] * idx[:, None] / fs)       # each channel to its own baseband
        pk = np.mean(np.abs(X) ** 2, axis=0) + 1e-30
        if conj:
            Z = X[:, :, None] * X[:, None, :]
        else:
            Z = X[:, :, None] * np.conj(X[:, None, :])
        Y = np.fft.fftshift(np.fft.fft(Z * win2[:, None, None], axis=0), axes=0)[keep] / win2.sum()
        C = np.abs(Y) / np.sqrt(pk[:, None] * pk[None, :])[None]
        acc = C ** 2 if acc is None else acc + C ** 2
    C = np.sqrt(acc / nblk)                                              # (q, k, l)

    # where each point lands: non-conjugate alpha = fk - fl + dq, f = (fk + fl)/2; conjugate alpha = fk + fl + dq,
    # f = (fk - fl)/2
    df, da = fs / (2 * nfft), fs / (frames * hop)
    k, l = np.meshgrid(np.arange(nfft), np.arange(nfft), indexing="ij")
    if conj:
        a0, f0 = fk[k] + fk[l], (fk[k] - fk[l]) / 2
    else:
        a0, f0 = fk[k] - fk[l], (fk[k] + fk[l]) / 2
    na = int(round(fs / da))
    alpha = np.arange(-na, na + 1) * da
    f = np.arange(-nfft, nfft) * df
    ai = np.rint((a0[None] + dq[:, None, None]) / da).astype(int) + na
    fi = np.broadcast_to(np.rint(f0 / df).astype(int) + nfft, ai.shape)
    ok = (ai >= 0) & (ai < len(alpha)) & (fi >= 0) & (fi < len(f))
    plane = np.full((len(alpha), len(f)), -1.0)
    np.maximum.at(plane, (ai[ok], fi[ok]), C[ok])
    plane[plane < 0] = np.nan
    return Cyclic(f, alpha, plane, conj, fs, nblk)


@dataclass
class Features:
    """What the two planes show, for a box believed to hold one signal."""

    rate_hz: float                # strongest non-conjugate alpha away from zero: the symbol (or hop) rate
    rate_coh: float
    rate_snr: float               # that coherence over the profile's median
    conj_hz: float                # strongest conjugate alpha: twice the carrier offset
    conj_coh: float
    conj_snr: float
    conj_sides: float             # conjugate features at conj_hz +- rate_hz (BPSK), over the median
    floor: float                  # the non-conjugate profile's median (what noise gives)

    @property
    def carrier_hz(self) -> float:
        return self.conj_hz / 2

    def summary(self) -> str:
        s = (f"non-conjugate: strongest cycle frequency {abs(self.rate_hz):.1f} Hz, coherence {self.rate_coh:.2f} "
             f"({self.rate_snr:.1f} times the floor); conjugate: ")
        if self.conj_snr > FEATURE_MIN:
            s += (f"a feature at {self.conj_hz:.1f} Hz, coherence {self.conj_coh:.2f} ({self.conj_snr:.1f} times): "
                  f"a constellation that is not circular, carrier at {self.carrier_hz:+.1f} Hz")
            if self.conj_sides > FEATURE_MIN:
                s += f", with side features a symbol rate either side ({self.conj_sides:.1f} times): BPSK-like"
        else:
            s += f"none above the floor ({self.conj_snr:.1f} times): a circular constellation (QPSK, 8PSK, QAM, FM, FSK)"
        return s


def features(x, fs: float, nfft: int = 64, frames: int = 256, min_rate_hz: float | None = None) -> Features:
    """The cyclic features of one signal in a box: its strongest non-conjugate and conjugate cycle frequencies."""
    nc = fam(x, fs, nfft, frames)
    cj = fam(x, fs, nfft, frames, conj=True)
    lo = min_rate_hz if min_rate_hz is not None else 3 * fs / (frames * nfft / 4)
    ra, rc, rs = nc.peak(lo, fs / 2)
    ca, cc, cs = cj.peak(0.0, fs)
    side = 0.0
    if abs(ra) > 0:
        fl = max(cj.floor(), 1e-6)
        for s in (ca - abs(ra), ca + abs(ra)):
            j = int(np.argmin(np.abs(cj.alpha - s)))
            w = max(1, int(round(2 * abs(ra) * 0.01 / (cj.alpha[1] - cj.alpha[0]))))
            side = max(side, float(np.max(cj.profile()[max(0, j - w): j + w + 1])) / fl)
    return Features(ra, rc, rs, ca, cc, cs, side, nc.floor())


def _picture(c: Cyclic, amax: float, rows: int = 600) -> np.ndarray:
    """The plane binned for a picture: ``rows`` cycle-frequency rows over +-``amax``, each the strongest of the
    cells it covers, and the half-step frequency columns merged in pairs (the method puts each pair of channels on
    one or the other, by the parity of their distance)."""
    sel = np.abs(c.alpha) <= amax
    vals = np.nan_to_num(c.plane[sel], nan=0.0)
    bins = np.clip(((c.alpha[sel] + amax) / (2 * amax) * rows).astype(int), 0, rows - 1)
    img = np.zeros((rows, vals.shape[1]))
    np.maximum.at(img, bins, vals)
    return np.repeat(img.reshape(rows, -1, 2).max(axis=2), 2, axis=1)


def figure(x, fs: float, title: str = "", nfft: int = 64, frames: int = 256, alpha_max_hz: float | None = None,
           f_max_hz: float | None = None):
    """The two coherence planes and their cycle-frequency profiles."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(11, 7), gridspec_kw={"height_ratios": [2.2, 1]}, constrained_layout=True)
    for col, conj in enumerate((False, True)):
        c = fam(x, fs, nfft, frames, conj=conj)
        amax = alpha_max_hz or fs
        sel = np.abs(c.alpha) <= amax
        img = _picture(c, amax)
        a_ = ax[0, col].imshow(img.T, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=1,
                               extent=[-amax, amax, c.f[0], c.f[-1] + (c.f[1] - c.f[0])])
        if f_max_hz:
            ax[0, col].set_ylim(-f_max_hz, f_max_hz)
        ax[0, col].set_xlabel("cycle frequency alpha (Hz)")
        ax[0, col].set_ylabel("frequency f (Hz)")
        ax[0, col].set_title(("conjugate" if conj else "non-conjugate") + " spectral coherence")
        p = c.profile()
        ax[1, col].plot(c.alpha[sel], p[sel], lw=0.8, color="#1f5fa6")
        ax[1, col].axhline(c.floor(), color="0.5", lw=0.8, ls="--")
        ax[1, col].set_xlim(-amax, amax)
        ax[1, col].set_ylim(0, 1.05)
        ax[1, col].set_xlabel("cycle frequency alpha (Hz)")
        ax[1, col].set_ylabel("strongest coherence")
        ax[1, col].grid(alpha=0.3)
    fig.colorbar(a_, ax=ax[0, :], label="coherence", shrink=0.9)
    if title:
        fig.suptitle(title)
    return fig


DEMO = ("BPSK", "QPSK", "MSK", "2FSK", "AM")


def run(plots: bool = True, snr_db: float = 20.0, seed: int = 3, channel: str = "poor"):
    """The cyclic features of five test signals in white noise and through an HF fading channel, and the
    identifier's answer with and without the cyclic check. Returns (lines, figures, data)."""
    from . import identify as I
    from . import signals as S
    lines = [f"Cyclic features at {snr_db:g} dB, in white noise and through the {channel} channel (conjugate "
             f"features count from {I.CYCLIC_MIN:g} times the floor; noise gives 1.5 to 1.8):"]
    rows = []
    for ch in (None, channel):
        for i, cls in enumerate(DEMO):
            x, fs, truth = S.make(cls, snr_db, np.random.default_rng([seed, i]), channel=ch)
            cf = features(x, fs)
            before = I.identify(x, fs, cyclic=False).label
            after = I.identify(x, fs).label
            rows.append((ch or "white noise", cls, cf, before, after))
            lines.append(f"  {ch or 'white noise':11s} {cls:5s} rate {abs(cf.rate_hz):6.0f} Hz ({cf.rate_snr:3.1f}x), "
                         f"conjugate {cf.conj_snr:3.1f}x, sides {cf.conj_sides:3.1f}x; identifier: {before}"
                         + (f" -> {after}" if after != before else ""))
    figs = {}
    if plots:
        x, fs, _ = S.make("BPSK", snr_db, np.random.default_rng([seed, 0]))
        figs["bpsk"] = figure(x, fs, f"BPSK, 1200 Bd, {snr_db:g} dB: features at the symbol rate, and at twice the "
                                     "carrier and a symbol rate either side", alpha_max_hz=3000, f_max_hz=1500)
        x, fs, _ = S.make("QPSK", snr_db, np.random.default_rng([seed, 1]))
        figs["qpsk"] = figure(x, fs, f"QPSK, 1200 Bd, {snr_db:g} dB: the symbol rate, and a flat conjugate plane",
                              alpha_max_hz=3000, f_max_hz=1500)
    return lines, figs, rows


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
        print(features(x, fs, nfft=args.nfft).summary())
        fig = figure(x, fs, f"{args.input}", nfft=args.nfft,
                     alpha_max_hz=args.alpha_max_hz)
        fig.savefig(args.out, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {args.out}")
        return
    lines, figs, _ = run(channel=args.channel_model)
    print("\n".join(lines))
    stem = args.out[:-4] if args.out.lower().endswith(".png") else args.out
    for k, f in figs.items():
        path = f"{stem}_{k}.png"
        f.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(f)
        print(f"wrote {path}")
