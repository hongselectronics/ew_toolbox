"""What a radar is for, from its pulses: fuzzy membership, grey relational grades and evidence fusion.

Radars of one usage spread over wide, overlapping parameter ranges (an S-band and an X-band weather radar), and
radars of different usages overlap (a fire-control radar and a seeker both at X band and high PRF), so a plain
lookup is often ambiguous. Guo et al. (2026) combine three ideas, followed here:

1. **Features** of the deinterleaved emitter (:func:`features`): its RF band and mean, PRF and pulse-width ranges
   and typical values (values seen in under 2 % of pulses dropped), the inter-pulse modulation of each (fixed,
   agile or in dwells for RF; the toolbox's PRI classifier for PRF; one or several pulse widths) and the scan
   (mechanical: a smooth beam pass in the amplitude; electronic: steps; steady: neither).
2. **Fuzzy membership** of the emitter in each library sample (:func:`memberships`): 1 inside the sample's range,
   falling off as a Gaussian outside it (width: half the nearer bound), for seven quantities (RF band, RF mean,
   PRF range, typical PRF, PW range, typical PW, and the modes and scan together).
3. **Grey relational grade** of each sample (:func:`grey_grades`): memberships normalised across the samples,
   grey relational coefficients with resolution 0.5, weighted by how well each quantity separates the usages in
   the library (overlapping ranges weigh less).
4. **Evidence fusion** (:func:`fuse`): each usage is represented by its best-matching sample; each quantity's
   grey coefficients are a piece of evidence over the usages, the rest of its mass on "unknown"; the pieces are
   averaged with the weights and combined by Dempster's rule (Murphy's way of taming conflicting evidence), giving
   a belief per usage.

Simplifications against the paper: the feature weights come from the overlap of the library's ranges rather than
from interval weight tables; the evidence pieces are the quantities of each usage's best sample, rather than the
samples themselves, so a usage with several unlike radars is not penalised for the ones the emitter is not; and
the fusion uses Murphy's averaged combination rather than the paper's weighted correction term.

Reference: K. Guo, W. Huo, B. Lei, Y. Zhang, Y. Luo, J. Pei and Y. Huang, "Radar usage inference algorithm based
on the fuzzy grey correlation and fusion of evidence theory," *IEEE Trans. Aerospace and Electronic Systems*, 62,
2026.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DATA = Path(__file__).with_name("data") / "radar_usages.json"
QUANTITIES = ("RF band", "RF mean", "PRF range", "typical PRF", "PW range", "typical PW", "modes and scan")


@dataclass
class Features:
    rf_ghz: tuple                    # (low, high) after dropping rare values
    rf_mean_ghz: float
    prf_khz: tuple
    prf_typical_khz: list
    pw_us: tuple
    pw_typical_us: list
    rf_mode: str                     # fixed, agile, dwell
    prf_mode: str                    # constant, jitter, stagger, dwell_switch, sliding, unknown
    pw_mode: str                     # fixed, multiple
    scan: str                        # mechanical, electronic, steady

    def lines(self) -> list:
        return [f"  RF {self.rf_ghz[0]:.3f}-{self.rf_ghz[1]:.3f} GHz ({self.rf_mode}), mean {self.rf_mean_ghz:.3f}",
                f"  PRF {self.prf_khz[0]:.3g}-{self.prf_khz[1]:.3g} kHz ({self.prf_mode}), typical "
                + ", ".join(f"{v:.3g}" for v in self.prf_typical_khz),
                f"  PW {self.pw_us[0]:.3g}-{self.pw_us[1]:.3g} us ({self.pw_mode}), typical "
                + ", ".join(f"{v:.3g}" for v in self.pw_typical_us),
                f"  scan: {self.scan}"]


def _common(values, rel_tol: float, min_share: float = 0.02) -> tuple:
    """Distinct values (merged within ``rel_tol``), each with its share; those under ``min_share`` dropped."""
    v = np.sort(np.asarray(values, float))
    groups, cur = [], [v[0]]
    for x in v[1:]:
        if x - cur[-1] <= rel_tol * max(abs(cur[-1]), 1e-30):
            cur.append(x)
        else:
            groups.append(cur)
            cur = [x]
    groups.append(cur)
    vals = np.array([np.median(g) for g in groups])
    share = np.array([len(g) for g in groups]) / len(v)
    keep = share >= min_share
    return vals[keep], share[keep]


def features(pdws, toa_noise_s: float = 50e-9) -> Features:
    """The features of one emitter's pulses (:class:`ew_toolbox.deinterleave.pdw.PDWs`)."""
    from ..deinterleave.analysis import analyze_scan, classify_pri
    o = np.argsort(pdws.toa, kind="stable")
    toa, f, pw, amp = pdws.toa[o], pdws.freq[o], pdws.pw[o], pdws.amp[o]
    fv, _ = _common(f, 2e-4)
    if len(fv) == 0:
        fv = np.array([np.median(f)])
    rf_mode = "fixed"
    if np.ptp(fv) > 2e-3 * np.median(f):
        steps = np.abs(np.diff(f)) > 1e-3 * np.median(f)
        rf_mode = "agile" if steps.mean() > 0.3 else "dwell"
    pri = classify_pri(toa, toa_noise_s)
    d = np.diff(toa)
    if pri.values_s:
        prf = 1e-3 / np.asarray(pri.values_s)
    else:
        prf, _ = _common(1e-3 / d[d > 0], 0.01, 0.05)
    prf_mode = pri.kind if pri.kind in ("constant", "jitter", "stagger", "dwell_switch", "sliding") else "unknown"
    if prf_mode == "stagger":                        # the stagger's frame is not a PRF; its intervals are
        prf = 1e-3 / np.asarray(pri.values_s)
    pv, psh = _common(pw * 1e6, 0.03)
    pw_mode = "multiple" if len(pv) > 1 else "fixed"
    sc = analyze_scan(toa, amp)
    if sc.kind == "scanning":
        scan = "mechanical"
    else:
        da = np.abs(np.diff(amp))
        scan = "electronic" if (da > 3.0).mean() > 0.002 and len(_common(amp, 0.0, 0.05)[0]) <= 12 and \
            np.ptp(amp) > 6 else "steady"
    top = list(pv[np.argsort(-psh)][:3])
    prf_sorted = np.sort(prf)
    return Features((float(fv.min() / 1e9), float(fv.max() / 1e9)), float(np.mean(f) / 1e9),
                    (float(prf_sorted[0]), float(prf_sorted[-1])), [float(v) for v in prf_sorted[:6]],
                    (float(pv.min()), float(pv.max())), [float(v) for v in top], rf_mode, prf_mode, pw_mode, scan)


# ------------------------------------------------------------------------------------------- library
@dataclass
class Sample:
    usage: str
    rf_ghz: tuple
    prf_khz: tuple
    pw_us: tuple
    rf_mode: tuple
    prf_mode: tuple
    pw_mode: tuple
    scan: tuple


def load(path=None) -> list:
    """Library samples: ``path``, else ``EW_TOOLBOX_USAGES``, else ``~/.ew_toolbox/radar_usages.json``, else the
    package's generic list."""
    for p in (path, os.environ.get("EW_TOOLBOX_USAGES"), Path.home() / ".ew_toolbox" / "radar_usages.json", DATA):
        if p and Path(p).exists():
            d = json.loads(Path(p).read_text())
            break
    as_t = lambda v: tuple(v) if isinstance(v, list) else (v,)       # noqa: E731
    out = []
    for u in d["usages"]:
        for s in u["samples"]:
            out.append(Sample(u["name"], tuple(s["rf_ghz"]), tuple(s["prf_khz"]), tuple(s["pw_us"]),
                              as_t(s["rf_mode"]), as_t(s["prf_mode"]), as_t(s["pw_mode"]), as_t(s["scan"])))
    return out


# ------------------------------------------------------------------------------------------- inference
def _mu(x: float, lo: float, hi: float) -> float:
    """1 inside [lo, hi]; outside, a Gaussian of width half the nearer bound."""
    if lo <= x <= hi:
        return 1.0
    b = hi if x > hi else lo
    s = max(abs(b) / 2, 1e-12)
    return float(np.exp(-((x - b) ** 2) / (2 * s * s)))


def memberships(f: Features, lib: list) -> np.ndarray:
    """(samples, 7): the emitter's membership in each sample for each quantity."""
    m = np.zeros((len(lib), 7))
    for i, s in enumerate(lib):
        m[i, 0] = _mu(0.5 * (f.rf_ghz[0] + f.rf_ghz[1]), *s.rf_ghz)
        m[i, 1] = _mu(f.rf_mean_ghz, *s.rf_ghz)
        m[i, 2] = 0.5 * (_mu(f.prf_khz[0], *s.prf_khz) + _mu(f.prf_khz[1], *s.prf_khz))
        m[i, 3] = float(np.mean([_mu(v, *s.prf_khz) for v in f.prf_typical_khz]))
        m[i, 4] = 0.5 * (_mu(f.pw_us[0], *s.pw_us) + _mu(f.pw_us[1], *s.pw_us))
        m[i, 5] = float(np.mean([_mu(v, *s.pw_us) for v in f.pw_typical_us]))
        m[i, 6] = float(np.mean([f.rf_mode in s.rf_mode, f.prf_mode in s.prf_mode, f.pw_mode in s.pw_mode,
                                 f.scan in s.scan]))
    return m


def _overlap(a, b) -> float:
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    if hi <= lo:
        return 0.0
    return (np.log(hi) - np.log(lo)) / max(min(np.log(a[1] / a[0]), np.log(b[1] / b[0])), 1e-9)


def weights(lib: list) -> np.ndarray:
    """How much each quantity counts: one minus the mean overlap (in log scale) of its ranges between samples of
    different usages; the modes weigh the mean of the rest."""
    w = np.zeros(7)
    for k, attr in ((0, "rf_ghz"), (2, "prf_khz"), (4, "pw_us")):
        ov = [min(1.0, _overlap(getattr(a, attr), getattr(b, attr))) for i, a in enumerate(lib) for b in lib[i + 1:]
              if a.usage != b.usage]
        w[k] = w[k + 1] = 1.0 - float(np.mean(ov)) if ov else 1.0
    w[6] = w[:6].mean()
    w = np.maximum(w, 0.05)
    return w / w.sum()


def grey_grades(m: np.ndarray, w: np.ndarray, rho: float = 0.5) -> np.ndarray:
    """Weighted grey relational grade of each sample against the ideal (full membership in every quantity)."""
    return grey_coefficients(m, rho) @ w


def _dempster(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Combine two mass vectors over (usage_1 .. usage_K, unknown) with singleton hypotheses."""
    K = len(a) - 1
    out = np.zeros_like(a)
    out[:K] = a[:K] * b[:K] + a[:K] * b[K] + a[K] * b[:K]
    out[K] = a[K] * b[K]
    conflict = 1.0 - out.sum()
    return out / max(1.0 - conflict, 1e-12)


def grey_coefficients(m: np.ndarray, rho: float = 0.5) -> np.ndarray:
    """(samples, 7) grey relational coefficients against the ideal (full membership in every quantity)."""
    lo, hi = m.min(axis=0), m.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    norm = np.where(hi > lo, (m - lo) / span, m)          # a quantity every sample shares stays as it is
    delta = np.abs(1.0 - norm)
    dmin, dmax = delta.min(), max(delta.max(), 1e-12)
    return (dmin + rho * dmax) / (delta + rho * dmax)


def fuse(xi: np.ndarray, w: np.ndarray, lib: list) -> tuple:
    """Belief per usage and the mass left on unknown. A usage is represented by its best sample (the highest
    weighted grade: an emitter need only match one radar of that usage). Each of the seven quantities is a piece
    of evidence: its grey coefficient for each usage's best sample, scaled to leave ``1 - max`` on unknown. The
    pieces are averaged with the quantity weights and the average combined with itself once per piece (Murphy's
    rule for conflicting evidence)."""
    names = list(dict.fromkeys(s.usage for s in lib))
    grades = xi @ w
    best = [max((i for i, s in enumerate(lib) if s.usage == n), key=lambda i: grades[i]) for n in names]
    X = xi[best]                                              # (usages, 7)
    bpas = []
    for k in range(X.shape[1]):
        r = X[:, k]
        unk = 1.0 - r.max()
        bpas.append(np.r_[r / max(r.sum(), 1e-12) * (1 - unk), unk])
    avg = np.average(bpas, axis=0, weights=w)
    out = avg.copy()
    for _ in range(len(bpas) - 1):
        out = _dempster(out, avg)
    bel = out[:-1] / max(out[:-1].sum(), 1e-12)
    return names, bel, float(out[-1])


@dataclass
class Inference:
    features: Features
    usages: list
    belief: np.ndarray
    unknown: float
    grades: np.ndarray = field(repr=False, default=None)
    memberships: np.ndarray = field(repr=False, default=None)

    @property
    def best(self) -> str:
        return self.usages[int(np.argmax(self.belief))]

    def ranked(self, n: int = 3) -> list:
        o = np.argsort(-self.belief)[:n]
        return [(self.usages[i], float(self.belief[i])) for i in o]

    def lines(self, n: int = 3) -> list:
        return ["  " + "; ".join(f"{u} {100 * b:.0f} %" for u, b in self.ranked(n))
                + f"  (unlike the whole library: {100 * self.unknown:.0f} %)"]


def infer(pdws, lib: list | None = None, toa_noise_s: float = 50e-9, feats: Features | None = None) -> Inference:
    """Usage beliefs for one emitter's pulses (or ready-made ``feats``)."""
    lib = lib or load()
    f = feats or features(pdws, toa_noise_s)
    m = memberships(f, lib)
    w = weights(lib)
    xi = grey_coefficients(m)
    names, bel, _ = fuse(xi, w, lib)
    # the grey coefficients are relative (normalised across the library), so how unlike the whole library the
    # emitter is comes from the raw memberships: one minus the best sample's weighted membership
    unk = float(1.0 - np.max(m @ w))
    return Inference(f, names, bel, unk, xi @ w, m)


def nearest(f: Features, lib: list) -> str:
    """A plain lookup for comparison: the usage of the sample with the most quantities inside its ranges."""
    m = memberships(f, lib)
    hits = (m >= 0.999).sum(axis=1) + m[:, 6]
    return lib[int(np.argmax(hits))].usage


# ------------------------------------------------------------------------------------------- demo
def demo_emitters(seed: int = 0) -> list:
    """Generic emitters of several usages as pulse words, with what each is: ``[(name, PDWs), ...]``."""
    from ..deinterleave.pdw import PDWs
    from ..deinterleave.scenario import Emitter, Receiver, Scenario
    from ..pdradar import core as pdc
    from ..pdradar import sim as pds
    rx = Receiver(band_hz=(0.5e9, 40e9), sensitivity_db=-200, amp_noise_db=0.5, toa_noise_s=20e-9)
    specs = [
        ("maritime navigation", Emitter("nav", "constant", [1 / 1500], 9.41e9, 0.25e-6, scan_period_s=2.4,
                                         beamwidth_deg=1.2), 5.5),
        ("air traffic control (terminal)", Emitter("atc", "stagger", [1 / 1000, 1 / 1080, 1 / 1150, 1 / 1210],
                                                   2.8e9, 1.0e-6, scan_period_s=4.8, beamwidth_deg=1.4), 10.5),
        ("weather", Emitter("wx", "dwell_switch", [1 / 1000, 1 / 750], 5.6e9, 0.8e-6, pulses_per_dwell=40,
                            scan_period_s=5.0, beamwidth_deg=1.0), 11.0),
        ("airborne ground mapping (SAR)", Emitter("sar", "constant", [1 / 2500], 9.6e9, 20e-6), 0.6),
        ("missile seeker (terminal)", Emitter("seeker", "dwell_switch", [1 / 40e3, 1 / 55e3], 15.2e9, 0.4e-6,
                                              pulses_per_dwell=200), 0.08),
    ]
    out = []
    for k, (name, em, dur) in enumerate(specs):
        out.append((name, Scenario([em], rx, dur, seed + k).generate()))
    # an airborne pulse-Doppler radar, from the toolbox's own model: eight PRFs, hopping carrier, beam steps
    r, prfs, _ = pdc.preset("medium")
    p = pds.pulse_train(r.but(freq_hz=9.7e9), prfs, dwells=6, freqs_hz=list(9.7e9 + 40e6 * np.arange(-3, 4)),
                        seed=seed)
    rng = np.random.default_rng(seed)
    beams = np.repeat(rng.choice([0.0, -4.0, -9.0, -15.0], len(prfs) * 6), r.pulses + 4)[:len(p)]
    amp = p.amp + np.r_[beams, np.zeros(max(0, len(p) - len(beams)))]
    out.append(("airborne fire control (pulse-Doppler)", PDWs(p.toa, p.freq, p.pw, amp, p.label)))
    return out


def accuracy(trials: int = 300, spill: float = 0.15, seed: int = 0, lib: list | None = None) -> dict:
    """Draw emitters from the library's own samples (values inside a sample's ranges, or spilling up to ``spill``
    beyond them, modes from the sample, the scan wrong one time in five) and see how often each method names the
    usage: the fuzzy grey evidence fusion, and a plain lookup of the sample with the most quantities in range."""
    lib = lib or load()
    rng = np.random.default_rng(seed)
    w = weights(lib)
    good = {"fusion": 0, "lookup": 0}
    for _ in range(trials):
        s = lib[int(rng.integers(len(lib)))]
        def draw(lo, hi):                                      # noqa: E306
            a, b = np.log(lo) - np.log1p(spill), np.log(hi) + np.log1p(spill)
            return float(np.exp(rng.uniform(a, b)))
        rf = draw(*s.rf_ghz)
        prf = sorted(draw(*s.prf_khz) for _ in range(int(rng.integers(1, 4))))
        pw = sorted(draw(*s.pw_us) for _ in range(int(rng.integers(1, 3))))
        scans = ("mechanical", "electronic", "steady")
        scan = s.scan[int(rng.integers(len(s.scan)))] if rng.random() > 0.2 else scans[int(rng.integers(3))]
        f = Features((rf * 0.999, rf * 1.001), rf, (prf[0], prf[-1]), prf, (pw[0], pw[-1]), pw,
                     s.rf_mode[int(rng.integers(len(s.rf_mode)))], s.prf_mode[int(rng.integers(len(s.prf_mode)))],
                     s.pw_mode[int(rng.integers(len(s.pw_mode)))], scan)
        names, bel, _ = fuse(grey_coefficients(memberships(f, lib)), w, lib)
        good["fusion"] += names[int(np.argmax(bel))] == s.usage
        good["lookup"] += nearest(f, lib) == s.usage
    return {k: v / trials for k, v in good.items()}


def figure(results: list):
    """Belief bars for each demo emitter."""
    import matplotlib.pyplot as plt

    names = results[0][2].usages
    fig, ax = plt.subplots(figsize=(12, 0.65 * len(results) + 2.2))
    y = np.arange(len(results))
    left = np.zeros(len(results))
    cols = plt.cm.tab10.colors
    for j, u in enumerate(names):
        v = np.array([r[2].belief[j] for r in results])
        ax.barh(y, v, left=left, color=cols[j % 10], edgecolor="white", lw=0.5, label=u)
        left += v
    ax.set_yticks(y, [f"true: {r[1]}\nnamed: {r[0]}" for r in results], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("belief")
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12 - 0.02 * len(results) / 6))
    ax.set_title("What is it for? Belief in each usage from the pulses alone", fontsize=10, loc="left")
    fig.tight_layout()
    return fig


def command(args) -> int:
    import matplotlib.pyplot as plt

    lib = load(args.library)
    if args.input:
        from ..deinterleave.pdw import PDWs
        pd = PDWs.from_csv(args.input)
        groups = [np.arange(len(pd))]
        if args.split:
            from ..deinterleave.analysis import emitter_report
            groups = [r.indices for r in emitter_report(pd)]
        for k, g in enumerate(groups):
            sub = pd.subset(g) if hasattr(pd, "subset") else pd[g]
            inf = infer(sub, lib)
            print(f"emitter {k} ({len(g)} pulses):")
            print("\n".join(inf.features.lines()))
            print("\n".join(inf.lines(args.top)))
        return 0
    results = []
    for name, pd in demo_emitters(args.seed):
        inf = infer(pd, lib, toa_noise_s=20e-9)
        results.append((inf.best, name, inf))
        print(f"{name} ({len(pd)} pulses):")
        print("\n".join(inf.features.lines()))
        print("\n".join(inf.lines(args.top)))
    right = sum(r[0] == r[1] for r in results)
    print(f"\n{right} of {len(results)} named right")
    if args.accuracy:
        a = accuracy(args.accuracy, seed=args.seed, lib=lib)
        print(f"On {args.accuracy} emitters drawn from the library (ranges spilling 15 %, scan wrong 1 in 5): "
              f"fusion {100 * a['fusion']:.0f} % right, plain lookup {100 * a['lookup']:.0f} %")
    fig = figure(results)
    fig.savefig(args.out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {args.out}")
    return 0
