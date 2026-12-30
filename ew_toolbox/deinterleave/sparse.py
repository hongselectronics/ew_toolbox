"""Fine deinterleaving of staggered pulse trains by sparse representation of the pulse train's autocovariance.

When several emitters share frequency and pulse width, only their times of arrival tell them apart, and staggered
PRIs (a fixed cycle of intervals, repeated) defeat methods built on the gap between neighbouring pulses: the gaps
of one emitter are several values, and misses and false pulses scramble them. What a staggered emitter does keep is
its frame: the sum of its cycle, after which everything repeats. Feng et al. (2026) use that:

1. The pulse times become a uniformly sampled impulse train, each pulse split between its two nearest samples so
   its mass and mean time are kept (:func:`to_uniform`).
2. Its autocovariance (:func:`acvf`) has a comb of peaks at multiples of every emitter's frame.
3. A dictionary holds one comb per candidate frame (:func:`dictionary`): peaks at every multiple, each spread over
   neighbouring lags the way the two-sample split spreads it, zero-mean, and tapered for the shorter overlap at
   long lags. The autocovariance is a sparse sum of a few columns: a non-negative LASSO, solved by FISTA with a
   continuation on the penalty (:func:`fista`), picks them.
4. Strong groups of coefficients are candidate frames; whole multiples of a stronger frame are dropped, and a
   frame whose pulses fit a submultiple of it just as well is replaced by that submultiple.
5. Each pulse is scored against each frame: of the times one frame before and after it (up to ``W`` frames) that
   fall inside the record, the share with a pulse there (:func:`periodicity_score`). A pulse goes to the frame it
   fits best, if it fits well enough; false pulses fit none.
6. Each emitter's frame is refined to the value that folds its pulses most tightly (:func:`refine_frame`), and its
   pulses folded on it give its stagger pattern (:func:`stagger_pattern`).

No training and no knowledge of the patterns, only a coarse range for the frame. The peak-spreading kernel here is
computed numerically from the two-sample split rather than in the paper's closed form; the assignment is the
per-pulse best score rather than the paper's chain tracking.

Reference: K. Feng, M. Wang, X. Yu, Y. Huang, W. Yi and L. Kong, "TOA-based fine deinterleaving of periodic
staggered PRI sequences via dictionary sparse representation," *IEEE Trans. Aerospace and Electronic Systems*,
62, 2026.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class DSRConfig:
    frame_min_s: float = 100e-6
    frame_max_s: float = 1e-3
    dt_s: float | None = None             # uniform grid; default frame_min / 100
    atom_step_s: float | None = None      # dictionary spacing; default dt
    max_lag_s: float | None = None        # autocovariance length; default 4 frame_max
    eta: float = 0.08                     # final penalty as a share of the smallest penalty that zeros everything
    k_alpha: float = 0.2                  # candidate threshold as a share of the largest group of coefficients
    iterations: int = 300
    tol_s: float | None = None            # TOA gate; default 2 dt, at least 0.5 us
    window: int = 3                       # frames each way in the periodicity score
    min_score: float = 0.6
    harmonic_tol: float = 0.004           # relative, for dropping harmonics of a stronger frame
    min_per_frame: float = 0.6            # pulses per frame an emitter must have kept


# ------------------------------------------------------------------------------------------- the pieces
def to_uniform(toa, dt: float, t0: float | None = None) -> np.ndarray:
    """Pulse times as a uniformly sampled impulse train: each pulse split between its two nearest samples in
    proportion, so each keeps unit mass and its mean time."""
    toa = np.asarray(toa, float)
    t0 = toa.min() if t0 is None else t0
    x = (toa - t0) / dt
    n = np.floor(x).astype(int)
    e = x - n
    s = np.zeros(int(n.max()) + 3)
    np.add.at(s, n, 1 - e)
    np.add.at(s, n + 1, e)
    return s


def acvf(s, max_lag: int) -> np.ndarray:
    """Autocovariance of ``s`` at lags 1..``max_lag`` (mean removed, divided by the length)."""
    x = np.asarray(s, float) - np.mean(s)
    L = 1 << int(np.ceil(np.log2(2 * len(x))))
    X = np.fft.rfft(x, L)
    r = np.fft.irfft(np.abs(X) ** 2, L)[: max_lag + 1] / len(x)
    return r[1:]


def _kernel(psi: float, grid: int = 64) -> np.ndarray:
    """Expected spread of one autocovariance peak over lags (K-1, K, K+1, K+2), where the true lag is
    ``(K + psi) dt``: average over where the first pulse falls between samples."""
    ei = (np.arange(grid) + 0.5) / grid
    ej = (ei + psi) % 1.0
    carry = (ei + psi >= 1.0).astype(int)
    out = np.zeros(4)
    for c in (0, 1):
        m = carry == c
        if not m.any():
            continue
        w = m.mean()
        a, b = ei[m], ej[m]
        # (first sample, first sample): K + c; (first, second): K + c + 1; (second, first): K + c - 1; (second, second): K + c
        out[c + 1] += w * np.mean((1 - a) * (1 - b) + a * b)
        out[c + 2] += w * np.mean((1 - a) * b)
        out[c + 0] += w * np.mean(a * (1 - b))
    return out


_KERNEL_PSI = np.linspace(0.0, 1.0, 257)
_KERNEL_TABLE = None


def _kernels(psi) -> np.ndarray:
    """:func:`_kernel` for many offsets at once, from a table (linear interpolation in ``psi``)."""
    global _KERNEL_TABLE
    if _KERNEL_TABLE is None:
        _KERNEL_TABLE = np.array([_kernel(p) for p in _KERNEL_PSI])
    x = np.asarray(psi) * (len(_KERNEL_PSI) - 1)
    i = np.clip(np.floor(x).astype(int), 0, len(_KERNEL_PSI) - 2)
    w = (x - i)[:, None]
    return _KERNEL_TABLE[i] * (1 - w) + _KERNEL_TABLE[i + 1] * w


def dictionary(frames_s, dt: float, max_lag: int) -> np.ndarray:
    """One column per candidate frame: its comb of peaks over lags 1..``max_lag``, spread as the two-sample split
    spreads it, zero-mean, tapered by ``(M - k) / M`` and scaled to unit norm."""
    M = max_lag
    lag = np.arange(1, M + 1)
    taper = (M - lag) / M
    D = np.zeros((M, len(frames_s)))
    for j, f in enumerate(frames_s):
        x = np.arange(1, int(M * dt / f) + 1) * f / dt
        x = x[x < M]
        K = np.floor(x).astype(int)
        k4 = _kernels(x - K)
        col = np.zeros(M + 4)
        for o in range(4):
            idx = K - 1 + o
            ok = (idx >= 1) & (idx <= M)
            np.add.at(col, idx[ok] - 1, k4[ok, o])
        d = col[:M]
        d = (d - d.mean()) * taper
        nrm = np.linalg.norm(d)
        D[:, j] = d / nrm if nrm > 0 else d
    return D


def fista(D, y, eta: float = 0.08, iterations: int = 300) -> np.ndarray:
    """Non-negative LASSO ``min 1/2 |y - D a|^2 + lam |a|_1, a >= 0`` by FISTA, starting from a penalty that only
    lets in the most correlated columns and lowering it geometrically to ``eta`` times that."""
    Dt = D.T
    lam_max = float(np.max(Dt @ y))
    if lam_max <= 0:
        return np.zeros(D.shape[1])
    v = np.ones(D.shape[1]) / np.sqrt(D.shape[1])      # largest eigenvalue of D'D by power iteration
    for _ in range(30):
        w = Dt @ (D @ v)
        v = w / (np.linalg.norm(w) or 1.0)
    Lf = float(v @ (Dt @ (D @ v))) * 1.01
    a = np.zeros(D.shape[1])
    z = a.copy()
    q = 1.0
    lam = 0.95 * lam_max
    target = eta * lam_max
    for _ in range(iterations):
        grad = Dt @ (D @ z - y)
        a_new = np.maximum(z - grad / Lf - lam / Lf, 0.0)
        q_new = (1 + np.sqrt(1 + 4 * q * q)) / 2
        z = a_new + (q - 1) / q_new * (a_new - a)
        a, q = a_new, q_new
        lam = max(target, lam * 0.95)
    return a


def candidate_frames(alpha, frames_s, k_alpha: float = 0.2, harmonic_tol: float = 0.004) -> list:
    """Frames whose coefficients stand out (a group of neighbouring atoms gives one frame, its weighted centre,
    kept if its total is at least ``k_alpha`` of the largest group's), strongest first, with whole multiples of a
    stronger frame dropped."""
    a = np.asarray(alpha)
    if a.max() <= 0:
        return []
    on = a > 0.05 * a.max()                         # neighbouring atoms share an off-grid frame: group them
    groups, cur = [], []
    for j in range(len(a)):
        if on[j]:
            cur.append(j)
        elif cur:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    cands = []
    for g in groups:
        w = a[g]
        cands.append((float(np.sum(w * np.asarray(frames_s)[g]) / w.sum()), float(w.sum())))
    wmax = max(c[1] for c in cands)
    cands = [c for c in cands if c[1] >= k_alpha * wmax]
    cands.sort(key=lambda c: -c[1])
    kept = []
    for f, w in cands:
        harmonic = False
        for g, _ in kept:
            A = round(f / g)
            if A >= 2 and abs(f - A * g) <= harmonic_tol * f:          # a whole multiple of a stronger frame
                harmonic = True
        if not harmonic:
            kept.append((f, w))
    return kept


def periodicity_score(toa, frame_s: float, window: int = 3, tol_s: float = 1e-6) -> np.ndarray:
    """For each pulse: of the times ``k`` frames before and after it (``k = 1..window``) that lie inside the
    record, the share that have a pulse within ``tol_s``."""
    toa = np.sort(np.asarray(toa, float))
    t0, t1 = toa[0], toa[-1]
    hit = np.zeros(len(toa))
    inside = np.zeros(len(toa))
    for k in list(range(-window, 0)) + list(range(1, window + 1)):
        t = toa + k * frame_s
        ok = (t >= t0 - tol_s) & (t <= t1 + tol_s)
        i = np.clip(np.searchsorted(toa, t), 1, len(toa) - 1)
        near = np.minimum(np.abs(toa[i] - t), np.abs(toa[i - 1] - t)) <= tol_s
        inside += ok
        hit += ok & near
    return np.where(inside > 0, hit / np.maximum(inside, 1), 0.0)


def refine_frame(toa, frame_s: float, tol_s: float = 1e-6, span: float | None = None) -> float:
    """The frame that folds one emitter's pulses most tightly: over a record of ``N`` frames a frame error of
    ``e`` smears each stagger level by ``N e``, so search near the estimate for the sharpest folded histogram."""
    toa = np.sort(np.asarray(toa, float))
    T = toa[-1] - toa[0]
    nf = max(T / frame_s, 1.0)
    half = span if span is not None else 2 * tol_s
    step = max(tol_s / (4 * nf), frame_s * 1e-9)
    cand = np.arange(frame_s - half, frame_s + half + step / 2, step)
    best, best_f = -1.0, frame_s
    nb = max(8, int(round(frame_s / (tol_s / 2))))
    for f in cand:
        h = np.bincount(np.floor(((toa - toa[0]) % f) / f * nb).astype(int) % nb, minlength=nb)
        sc = float(np.sum(h.astype(float) ** 2))
        if sc > best:
            best, best_f = sc, float(f)
    return best_f


def stagger_pattern(toa, frame_s: float, tol_s: float = 1e-6) -> list:
    """The intervals of one emitter's cycle, in order, from its pulses folded modulo its frame."""
    toa = np.sort(np.asarray(toa, float))
    ph = np.sort((toa - toa[0]) % frame_s)
    levels, cur = [], [ph[0]]
    for p in ph[1:]:
        if p - cur[-1] <= 2 * tol_s:
            cur.append(p)
        else:
            levels.append(cur)
            cur = [p]
    levels.append(cur)
    if len(levels) > 1 and levels[-1][-1] > frame_s - 2 * tol_s:   # the last group wraps onto the first
        levels[0] = [p - frame_s for p in levels[-1]] + levels[0]
        levels.pop()
    big = [float(np.median(lv)) for lv in levels if len(lv) >= max(2, 0.15 * len(toa) / len(levels))]
    big = sorted(b % frame_s for b in big)
    if not big:
        return [frame_s]
    return [float(v) for v in np.diff(big + [big[0] + frame_s])]


# ------------------------------------------------------------------------------------------- the whole
@dataclass
class DSRResult:
    labels: np.ndarray                       # per pulse (input order), -1 unassigned
    frames_s: list                           # per emitter
    patterns_s: list                         # per emitter: its cycle of intervals
    alpha: np.ndarray = field(repr=False, default=None)
    atoms_s: np.ndarray = field(repr=False, default=None)
    acvf: np.ndarray = field(repr=False, default=None)
    dt_s: float = 0.0

    @property
    def n_emitters(self) -> int:
        return len(self.frames_s)


def deinterleave_dsr(toa, cfg: DSRConfig | None = None) -> DSRResult:
    """Separate staggered emitters by their frames (see the module notes). ``toa`` in seconds, any order."""
    cfg = cfg or DSRConfig()
    toa = np.asarray(toa, float)
    order = np.argsort(toa, kind="stable")
    ts = toa[order]
    dt = cfg.dt_s or cfg.frame_min_s / 100
    step = cfg.atom_step_s or dt
    M = int((cfg.max_lag_s or 4 * cfg.frame_max_s) / dt)
    M = min(M, int((ts[-1] - ts[0]) / dt) - 1)
    tol = cfg.tol_s or max(2 * dt, 0.5e-6)
    s = to_uniform(ts, dt)
    y = acvf(s, M)
    atoms = np.arange(cfg.frame_min_s, cfg.frame_max_s + step / 2, step)
    D = dictionary(atoms, dt, M)
    alpha = fista(D, y / (np.linalg.norm(y) or 1.0), cfg.eta, cfg.iterations)
    cands = candidate_frames(alpha, atoms, cfg.k_alpha, cfg.harmonic_tol)
    labels_sorted = np.full(len(ts), -1)
    # each candidate down to its fundamental: if the pulses that fit it fit a submultiple as well, take that
    fund = []
    for f, _ in cands:
        sc = periodicity_score(ts, f, cfg.window, tol)
        supp = sc >= cfg.min_score
        if supp.sum() < max(4, 2 * cfg.window):
            continue
        base = sc[supp].mean()
        for A in (4, 3, 2):
            if f / A >= cfg.frame_min_s * 0.5 and \
                    periodicity_score(ts, f / A, cfg.window, tol)[supp].mean() >= base - 0.1:
                f = f / A
                break
        if all(abs(f - g) > max(2 * tol, 0.002 * g) for g in fund):
            fund.append(f)
    frames_out, patterns_out = [], []
    if fund:
        fr = np.array(fund)
        scores = np.array([periodicity_score(ts, f, cfg.window, tol) for f in fr])
        top = scores.max(axis=0)
        # among the frames a pulse fits about as well as its best (one miss either way), the shortest
        eligible = scores >= top - 0.2
        best = np.argmin(np.where(eligible, fr[:, None], np.inf), axis=0)
        good = top >= cfg.min_score
        for c in np.argsort(fr):
            mine = good & (best == c)
            # an emitter has at least one pulse per frame, less what was missed; fewer is a chance fit
            if mine.sum() < max(4, 2 * cfg.window, cfg.min_per_frame * (ts[-1] - ts[0]) / fr[c]):
                continue
            t = ts[mine]
            j = np.searchsorted(t, t + fr[c])
            ok = j < len(t)
            d = t[j[ok]] - t[ok]
            d = d[np.abs(d - fr[c]) <= tol]
            f_ref = float(np.median(d)) if d.size else float(fr[c])
            f_ref = refine_frame(t, f_ref, tol)
            labels_sorted[mine] = len(frames_out)
            frames_out.append(f_ref)
            patterns_out.append(stagger_pattern(t, f_ref, tol))
    labels = np.empty_like(labels_sorted)
    labels[order] = labels_sorted
    return DSRResult(labels, frames_out, patterns_out, alpha, atoms, y, dt)


# ------------------------------------------------------------------------------------------- scenarios
@dataclass
class StaggerScene:
    toa: np.ndarray
    labels: np.ndarray                       # -1 for spurious pulses
    patterns_s: list
    frames_s: list


def staggered_scene(n_emitters: int = 3, duration_s: float = 0.06, pri_range_s=(40e-6, 160e-6), levels=(2, 6),
                    frame_range_s=(150e-6, 800e-6), miss: float = 0.1, spurious: float = 0.1,
                    jitter_s: float = 0.1e-6, seed: int = 0) -> StaggerScene:
    """Emitters with periodic staggered PRIs (each its own cycle of 2 to 6 intervals, frames in a range), all on
    the same frequency and pulse width, interleaved; then misses, spurious pulses and timing jitter."""
    rng = np.random.default_rng(seed)
    toa, lab, pats, frames = [], [], [], []
    for k in range(n_emitters):
        for _ in range(1000):
            q = int(rng.integers(levels[0], levels[1] + 1))
            pat = rng.uniform(*pri_range_s, q)
            F = pat.sum()
            if frame_range_s[0] <= F <= frame_range_s[1] and \
                    all(abs(max(F, f) / min(F, f) - round(max(F, f) / min(F, f))) > 0.03 for f in frames):
                break
        t0 = rng.uniform(0, pat.sum())
        t = [t0]
        i = 0
        while t[-1] < duration_s:
            t.append(t[-1] + pat[i % q])
            i += 1
        t = np.array(t[:-1])
        keep = rng.random(len(t)) >= miss
        toa.append(t[keep])
        lab.append(np.full(keep.sum(), k))
        pats.append([float(v) for v in pat])
        frames.append(float(pat.sum()))
    toa = np.concatenate(toa)
    lab = np.concatenate(lab)
    ns = int(round(spurious * len(toa)))
    toa = np.concatenate([toa, rng.uniform(0, duration_s, ns)])
    lab = np.concatenate([lab, np.full(ns, -1)])
    toa = toa + rng.normal(0, jitter_s, len(toa))
    o = np.argsort(toa)
    return StaggerScene(toa[o], lab[o], pats, frames)


def score_labels(truth, pred) -> dict:
    """Adjusted Rand index (spurious pulses as singletons), and per emitter the best-matching predicted group's
    F1; an emitter counts as recovered at F1 >= 0.8."""
    from .metrics import adjusted_rand_index
    truth = np.asarray(truth)
    pred = np.asarray(pred)
    ari = adjusted_rand_index(truth, pred)
    f1s = []
    for k in sorted(set(truth[truth >= 0])):
        t = truth == k
        best = 0.0
        for g in sorted(set(pred[pred >= 0])):
            p = pred == g
            tp = (t & p).sum()
            if tp:
                best = max(best, 2 * tp / (t.sum() + p.sum()))
        f1s.append(best)
    return {"ari": float(ari), "f1": f1s, "recovered": int(sum(f >= 0.8 for f in f1s)), "emitters": len(f1s)}


# ------------------------------------------------------------------------------------------- comparison
def compare(n_emitters: int = 3, miss: float = 0.1, spurious: float = 0.1, trials: int = 8, seed: int = 0,
            cfg: DSRConfig | None = None) -> dict:
    """Emitters recovered (F1 >= 0.8) and adjusted Rand index for this method and the toolbox's SDIF and PRI
    transform deinterleavers (no presort: every emitter shares frequency and pulse width), over random scenes."""
    from .algorithms import DeinterleaveConfig, deinterleave
    from .pdw import PDWs
    out = {m: {"recovered": 0, "emitters": 0, "ari": []} for m in ("dsr", "sdif", "pri_transform")}
    for t in range(trials):
        sc = staggered_scene(n_emitters, miss=miss, spurious=spurious, seed=seed + 1000 * t + 17)
        n = len(sc.toa)
        preds = {"dsr": deinterleave_dsr(sc.toa, cfg).labels}
        pd = PDWs(sc.toa, np.full(n, 9.4e9), np.full(n, 1e-6), np.zeros(n), sc.labels)
        for m in ("sdif", "pri_transform"):
            preds[m] = deinterleave(pd, m, DeinterleaveConfig(presort=False)).labels
        for m, p in preds.items():
            sc_ = score_labels(sc.labels, p)
            out[m]["recovered"] += sc_["recovered"]
            out[m]["emitters"] += sc_["emitters"]
            out[m]["ari"].append(sc_["ari"])
    for m in out:
        out[m]["share"] = out[m]["recovered"] / max(out[m]["emitters"], 1)
        out[m]["ari"] = float(np.mean(out[m]["ari"]))
    return out


def figure(scene: StaggerScene, res: DSRResult, sweep: dict | None = None):
    """The autocovariance and its sparse fit, the coefficients over candidate frames, each emitter's pulses folded
    on its frame, and (if given) the recovery comparison against miss rate."""
    import matplotlib.pyplot as plt

    n = 4 if sweep else 3
    fig, ax = plt.subplots(1, n, figsize=(5.2 * n, 4.4))
    lags = np.arange(1, len(res.acvf) + 1) * res.dt_s * 1e6
    D = dictionary(res.atoms_s, res.dt_s, len(res.acvf))
    y = res.acvf / (np.linalg.norm(res.acvf) or 1)
    a = ax[0]
    a.plot(lags, y, color="0.6", lw=0.6, label="autocovariance of the pulse train")
    a.plot(lags, D @ res.alpha, color="#1f5fa8", lw=0.9, label="sparse fit")
    for f in scene.frames_s:
        a.axvline(f * 1e6, color="#c62828", lw=0.6, ls=":")
    a.set_xlim(0, min(lags[-1], 4 * max(scene.frames_s) * 1e6))
    a.set_xlabel("lag (us)")
    a.legend(fontsize=7, loc="upper right")
    a.set_title("Autocovariance and its fit (red: true frames)", fontsize=10, loc="left")
    a = ax[1]
    a.plot(res.atoms_s * 1e6, res.alpha, color="#1f5fa8", lw=0.9)
    for f in scene.frames_s:
        a.axvline(f * 1e6, color="#c62828", lw=0.6, ls=":")
    for f in res.frames_s:
        a.plot(f * 1e6, res.alpha.max() * 1.05, "v", color="#2e7d32", ms=7)
    a.set_xlabel("candidate frame (us)")
    a.set_ylabel("coefficient")
    a.set_title("Sparse coefficients (green: frames kept)", fontsize=10, loc="left")
    a = ax[2]
    cols = plt.cm.tab10.colors
    for k, f in enumerate(res.frames_s):
        t = np.sort(scene.toa[res.labels == k])
        a.plot(t * 1e3, ((t - t[0]) % f) / f, ".", ms=2, color=cols[k % 10],
               label=f"{f * 1e6:.1f} us: " + ", ".join(f"{p * 1e6:.0f}" for p in res.patterns_s[k]))
    a.set_xlabel("time (ms)")
    a.set_ylabel("position in the frame")
    a.legend(fontsize=7, loc="upper right", title="frame: cycle (us)", title_fontsize=7)
    a.set_title("Each emitter folded on its frame: the stagger levels", fontsize=10, loc="left")
    if sweep:
        a = ax[3]
        miss = sorted(sweep)
        for m, lab, col in (("dsr", "sparse frames (this)", "#2e7d32"), ("pri_transform", "PRI transform", "#1f5fa8"),
                            ("sdif", "SDIF", "#d2287a")):
            a.plot(miss, [sweep[x][m]["share"] for x in miss], "-o", ms=4, color=col, label=lab)
        a.set_ylim(-0.03, 1.03)
        a.set_xlabel("share of pulses missed")
        a.set_ylabel("emitters recovered (F1 >= 0.8)")
        a.legend(fontsize=7)
        a.set_title("Three staggered emitters, 10 % false pulses", fontsize=10, loc="left")
    fig.tight_layout()
    return fig


def command(args) -> int:
    import matplotlib.pyplot as plt

    fmin, fmax = (float(v) * 1e-6 for v in args.frame_us.split(","))
    cfg = DSRConfig(frame_min_s=fmin, frame_max_s=fmax)
    if args.input:
        from .pdw import PDWs
        pd = PDWs.from_csv(args.input)
        res = deinterleave_dsr(pd.toa, cfg)
        print(f"{len(pd)} pulses: {res.n_emitters} staggered emitters, {(res.labels < 0).sum()} pulses unassigned")
        for k, (f, p) in enumerate(zip(res.frames_s, res.patterns_s)):
            print(f"  {k}: frame {f * 1e6:9.2f} us, {(res.labels == k).sum():5d} pulses, cycle "
                  + ", ".join(f"{v * 1e6:.2f}" for v in p) + " us")
        return 0
    sc = staggered_scene(args.emitters, miss=args.miss, spurious=args.spurious, jitter_s=args.jitter_us * 1e-6,
                         seed=args.seed, frame_range_s=(max(fmin, 150e-6), min(fmax, 800e-6)))
    res = deinterleave_dsr(sc.toa, cfg)
    sco = score_labels(sc.labels, res.labels)
    print(f"{len(sc.toa)} pulses from {args.emitters} staggered emitters on one frequency, {args.miss:.0%} missed, "
          f"{args.spurious:.0%} false")
    for f, p in zip(sc.frames_s, sc.patterns_s):
        print(f"  true:  frame {f * 1e6:8.2f} us, cycle " + ", ".join(f"{v * 1e6:.2f}" for v in p))
    for k, (f, p) in enumerate(zip(res.frames_s, res.patterns_s)):
        print(f"  found: frame {f * 1e6:8.2f} us, cycle " + ", ".join(f"{v * 1e6:.2f}" for v in p)
              + f"  ({(res.labels == k).sum()} pulses)")
    print(f"  emitters recovered {sco['recovered']} of {sco['emitters']}, adjusted Rand index {sco['ari']:.3f}")
    sweep = None
    if args.sweep:
        sweep = {}
        for m in (0.0, 0.1, 0.2, 0.3):
            sweep[m] = compare(3, m, 0.1, args.trials, seed=args.seed)
            print(f"  miss {m:.0%}: " + ", ".join(f"{k} {v['share']:.0%} (ARI {v['ari']:.2f})" for k, v in sweep[m].items()))
    fig = figure(sc, res, sweep)
    fig.savefig(args.out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {args.out}")
    return 0
