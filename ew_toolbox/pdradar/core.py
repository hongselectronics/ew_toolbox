"""An airborne pulse-Doppler radar seen from its own side: PRFs, blind zones, clutter and detection.

The radar flies at ``speed_ms`` and ``alt_m`` and looks along its beam. It sends bursts of pulses at one PRF (a
coherent processing interval, CPI), forms range gates and Doppler filters, and moves to the next PRF. Every PRF has
two ambiguities:

* range folds every ``c / (2 PRF)``, the unambiguous range;
* Doppler folds every PRF, so closing speed folds every ``wavelength * PRF / 2``, the blind speed.

Low PRFs see range plainly and fold speed many times; high PRFs see speed plainly and fold range many times; medium
PRFs fold both, and use several PRFs to sort them out. A target is blind in one PRF when its echo comes back while
the radar is transmitting (eclipsing), or when its folded Doppler lands in the band where the main beam's ground
echo sits (main-lobe clutter). A radar with several PRFs declares a target when it is seen in at least ``m`` of
them.

The clutter model (:func:`clutter_map`) puts the ground under the radar as rings of patches, each with the Doppler
of its direction, the two-way antenna gain of its angle off the beam, the backscatter of its grazing angle (constant
gamma, ``sigma0 = gamma * sin(grazing)``, plus a specular term near vertical for the altitude return) and the radar
equation, then folds them into the range gates and Doppler filters of one PRF. :func:`detection` turns that into
the probability of detecting a target of a given size at each range and closing speed, per PRF and for the m-of-n
rule.

Standard models, as in Stimson's *Introduction to Airborne Radar*, Morris and Harkness's *Airborne Pulsed Doppler
Radar*, Alabaster's *Pulse Doppler Radar* and Richards's *Fundamentals of Radar Signal Processing*. Simplified:
uniform ground of one type over a smooth Earth (4/3 radius); a Gaussian beam with a flat sidelobe floor; eclipsing
is all or nothing; Swerling 1 targets with an ideal threshold (no CFAR loss, no straddle loss); no jamming.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

C = 299_792_458.0
K_BOLTZMANN = 1.380649e-23
T0 = 290.0
EARTH_M = 6_371_000.0 * 4.0 / 3.0


@dataclass
class PDRadar:
    """An airborne pulse-Doppler radar and its platform. Generic values in the range textbooks give for a fighter
    radar; none is a particular radar's."""

    freq_hz: float = 10e9
    peak_w: float = 15e3
    pw_s: float = 1e-6                 # transmitted pulse length
    bandwidth_hz: float | None = None  # after compression; None: 1 / pw (no compression)
    recovery_s: float = 0.3e-6         # receiver blanking after each pulse
    gain_db: float = 34.0
    beam_az_deg: float = 3.5
    beam_el_deg: float = 3.5
    sidelobe_db: float = -30.0         # one-way, the average floor away from the main beam
    backlobe_db: float = -40.0         # one-way, more than 90 degrees off the beam
    noise_figure_db: float = 4.0
    losses_db: float = 6.0
    pulses: int = 64                   # pulses integrated in each CPI (the Doppler filter count)
    doppler_sidelobe_db: float = -60.0  # Doppler filter sidelobes: how much of a gate's clutter leaks into every filter
    notch_margin_hz: float = 150.0     # added to each side of the main-lobe clutter notch
    speed_ms: float = 250.0
    alt_m: float = 6000.0
    look_az_deg: float = 0.0           # beam azimuth from the velocity vector
    look_el_deg: float = -4.0          # beam elevation (negative down): the beam reaches the ground near 86 km
    gamma_db: float = -15.0            # ground backscatter: farmland about -15, desert -20, towns -5
    max_range_m: float = 150e3

    @property
    def wavelength(self) -> float:
        return C / self.freq_hz

    @property
    def bw(self) -> float:
        return self.bandwidth_hz or 1.0 / self.pw_s

    @property
    def gate_m(self) -> float:
        """Range resolution, c / (2 B)."""
        return C / (2.0 * self.bw)

    @property
    def noise_w(self) -> float:
        return K_BOLTZMANN * T0 * 10 ** (self.noise_figure_db / 10) * self.bw

    def but(self, **kw) -> "PDRadar":
        return replace(self, **kw)


# ------------------------------------------------------------------------------------------- one PRF
def unambiguous_range(prf) -> np.ndarray:
    return C / (2.0 * np.asarray(prf, float))


def blind_speed(radar: PDRadar, prf) -> np.ndarray:
    """Closing speed at which Doppler folds once: ``wavelength * PRF / 2``."""
    return radar.wavelength * np.asarray(prf, float) / 2.0


def doppler(radar: PDRadar, closing_ms) -> np.ndarray:
    return 2.0 * np.asarray(closing_ms, float) / radar.wavelength


def prf_class(radar: PDRadar, prf: float, max_closing_ms: float = 1000.0, max_opening_ms: float = 400.0) -> str:
    """'low' if range is unambiguous to ``max_range_m``, 'high' if Doppler is unambiguous over every closing and
    opening speed of interest, else 'medium'."""
    if unambiguous_range(prf) >= radar.max_range_m:
        return "low"
    if prf >= doppler(radar, max_closing_ms + max_opening_ms):
        return "high"
    return "medium"


def mainlobe_clutter(radar: PDRadar) -> tuple:
    """Doppler of the ground in the beam centre and the half-width of the notch around it (beam spread plus
    ``notch_margin_hz``)."""
    az, el = np.radians(radar.look_az_deg), np.radians(radar.look_el_deg)
    fd = 2.0 * radar.speed_ms / radar.wavelength
    centre = fd * np.cos(az) * np.cos(el)
    spread = fd * (abs(np.sin(az)) * np.cos(el) * np.radians(radar.beam_az_deg) / 2
                   + abs(np.cos(az) * np.sin(el)) * np.radians(radar.beam_el_deg) / 2)
    # a beam looking near the velocity vector still spreads by the curvature of cos over the beam
    spread = max(spread, fd * (1 - np.cos(np.radians(radar.beam_az_deg) / 2)))
    return float(centre), float(spread + radar.notch_margin_hz)


def _wrap(x, period):
    return (np.asarray(x, float) + period / 2) % period - period / 2


def visible(radar: PDRadar, prf: float, range_m, closing_ms) -> np.ndarray:
    """True where a target is clear of eclipsing and of the main-lobe clutter notch in this PRF. ``range_m`` and
    ``closing_ms`` broadcast."""
    r = np.asarray(range_m, float)
    v = np.asarray(closing_ms, float)
    pri = 1.0 / prf
    tau = (2.0 * r / C) % pri
    clear_range = (tau >= radar.pw_s + radar.recovery_s) & (tau <= pri - radar.pw_s)
    f_mlc, half = mainlobe_clutter(radar)
    clear_dop = np.abs(_wrap(doppler(radar, v) - f_mlc, prf)) > half
    return clear_range & clear_dop


def visibility(radar: PDRadar, prfs, range_m, closing_ms) -> np.ndarray:
    """How many of the PRFs see a target at each (range, closing speed): shape (ranges, speeds)."""
    R, V = np.meshgrid(np.asarray(range_m, float), np.asarray(closing_ms, float), indexing="ij")
    return sum(visible(radar, p, R, V).astype(int) for p in prfs)


def design_prfs(radar: PDRadar, n: int = 8, m: int = 3, band=(8e3, 20e3), range_m=(5e3, 120e3),
                closing_ms=(-300.0, 900.0), step_hz: float = 50.0, rounds: int = 6, seed: int = 0) -> tuple:
    """A set of ``n`` PRFs in ``band`` that leaves the least of a range/closing-speed box blind under the m-of-n
    rule (eclipsing and the main-lobe notch only), by coordinate search from a spread start. Returns
    ``(prfs, visible fraction)``."""
    rng = np.random.default_rng(seed)
    R = np.linspace(*range_m, 360)
    V = np.linspace(*closing_ms, 240)
    grid = np.arange(band[0], band[1] + step_hz / 2, step_hz)
    vis = {}

    def table(p):
        if p not in vis:
            vis[p] = visible(radar, p, R[:, None], V[None, :])
        return vis[p]

    def score(ps):
        return float((sum(table(p).astype(np.int16) for p in ps) >= m).mean())

    best, best_s = None, -1.0
    for _ in range(4):
        ps = list(np.sort(rng.choice(grid, n, replace=False)))
        s = score(ps)
        for _ in range(rounds):
            improved = False
            for i in range(n):
                cand = rng.choice(grid, min(60, grid.size), replace=False)
                for c in cand:
                    if c in ps:
                        continue
                    trial = ps[:i] + [c] + ps[i + 1:]
                    t = score(trial)
                    if t > s + 1e-9:
                        ps, s, improved = trial, t, True
            if not improved:
                break
        if s > best_s:
            best, best_s = sorted(float(p) for p in ps), s
    return best, best_s


# ------------------------------------------------------------------------------------------- antenna
def pattern(radar: PDRadar, daz_rad, del_rad) -> np.ndarray:
    """One-way power gain relative to the peak: a Gaussian main beam over a sidelobe floor, lower behind."""
    daz = np.asarray(daz_rad, float)
    de = np.asarray(del_rad, float)
    k = 4 * np.log(2)
    main = np.exp(-k * ((daz / np.radians(radar.beam_az_deg)) ** 2 + (de / np.radians(radar.beam_el_deg)) ** 2))
    off = np.arccos(np.clip(np.cos(daz) * np.cos(de), -1, 1))
    floor = np.where(off > np.pi / 2, 10 ** (radar.backlobe_db / 10), 10 ** (radar.sidelobe_db / 10))
    return np.maximum(main, floor)


def _geometry(radar: PDRadar, slant_m):
    """Depression and grazing angles (radians) and ground range for slant ranges over a smooth Earth; NaN past the
    horizon or inside the altitude."""
    a, h = EARTH_M, radar.alt_m
    R = np.asarray(slant_m, float)
    sin_dep = ((a + h) ** 2 + R ** 2 - a ** 2) / (2 * (a + h) * R)
    sin_graze = ((a + h) ** 2 - a ** 2 - R ** 2) / (2 * a * R)
    ok = (R >= h) & (sin_graze > 0) & (sin_dep <= 1)
    dep = np.where(ok, np.arcsin(np.clip(sin_dep, -1, 1)), np.nan)
    graze = np.where(ok, np.arcsin(np.clip(sin_graze, -1, 1)), np.nan)
    ground = np.where(ok, a * np.arccos(np.clip(((a + h) ** 2 + a ** 2 - R ** 2) / (2 * a * (a + h)), -1, 1)), np.nan)
    return dep, graze, ground


def sigma0(radar: PDRadar, graze_rad) -> np.ndarray:
    """Ground backscatter per unit area: constant gamma, plus a specular lobe near vertical (the altitude return)."""
    g = np.asarray(graze_rad, float)
    gamma = 10 ** (radar.gamma_db / 10)
    beta = 0.15                                    # rms surface slope
    cot2 = 1.0 / np.maximum(np.tan(g), 1e-6) ** 2
    return gamma * np.sin(g) + 0.1 / beta ** 2 * np.exp(-cot2 / beta ** 2)


def target_snr(radar: PDRadar, range_m, rcs_m2: float = 5.0, gain: float = 1.0) -> np.ndarray:
    """Signal-to-noise of one pulse from a target in the beam (``gain`` the two-way pattern, 1 on the axis)."""
    R = np.asarray(range_m, float)
    g = 10 ** (radar.gain_db / 10)
    lam = radar.wavelength
    s = radar.peak_w * g ** 2 * lam ** 2 * rcs_m2 * gain / ((4 * np.pi) ** 3 * R ** 4 * 10 ** (radar.losses_db / 10))
    return s / radar.noise_w


@dataclass
class ClutterPatches:
    """The ground as patches: slant range (m), Doppler (Hz), clutter-to-noise of one pulse."""

    range_m: np.ndarray
    doppler_hz: np.ndarray
    cnr: np.ndarray


def clutter_patches(radar: PDRadar, n_az: int = 720, ring_m: float | None = None) -> ClutterPatches:
    """The ground under the radar, as rings of patches out to ``max_range_m`` or the horizon."""
    ring = ring_m or max(radar.gate_m, radar.max_range_m / 3000)
    R = np.arange(radar.alt_m + ring / 2, radar.max_range_m, ring)
    dep, graze, ground = _geometry(radar, R)
    ok = np.isfinite(dep)
    R, dep, graze, ground = R[ok], dep[ok], graze[ok], ground[ok]
    phi = (np.arange(n_az) + 0.5) * 2 * np.pi / n_az - np.pi
    dphi = 2 * np.pi / n_az
    # ring width on the ground and patch area; near vertical the ring is a disc
    area = np.maximum(ground, ring) * dphi * ring / np.maximum(np.cos(graze), 0.05)
    s0 = sigma0(radar, graze)
    az0, el0 = np.radians(radar.look_az_deg), np.radians(radar.look_el_deg)
    daz = _wrap(phi[None, :] - az0, 2 * np.pi)
    de = -dep[:, None] - el0
    g2 = pattern(radar, daz, de) ** 2
    cnr = target_snr(radar, R[:, None], 1.0, g2) * (s0 * area)[:, None]
    fd = 2 * radar.speed_ms / radar.wavelength * np.cos(dep)[:, None] * np.cos(phi)[None, :]
    return ClutterPatches(np.broadcast_to(R[:, None], cnr.shape).ravel(), fd.ravel(), cnr.ravel())


@dataclass
class FoldedMap:
    """One PRF's range gates x Doppler filters: clutter-to-noise per cell after integration, and which gates are
    eclipsed."""

    prf: float
    gate_m: float
    bin_hz: float
    cnr: np.ndarray                    # (gates, filters), after coherent integration
    eclipsed: np.ndarray               # (gates,)

    def cell(self, range_m, doppler_hz):
        g = np.floor((np.asarray(range_m, float) % unambiguous_range(self.prf)) / self.gate_m).astype(int)
        g = np.clip(g, 0, self.cnr.shape[0] - 1)
        b = np.floor((np.asarray(doppler_hz, float) % self.prf) / self.bin_hz).astype(int) % self.cnr.shape[1]
        return g, b


def clutter_map(radar: PDRadar, prf: float, patches: ClutterPatches | None = None) -> FoldedMap:
    """Fold the ground into one PRF's range gates and Doppler filters. Per cell: ``N * clutter power in that
    filter / noise`` (the clutter-to-noise a Doppler filter sees after integrating N pulses), plus every filter's
    share of its gate's clutter through the Doppler sidelobes."""
    p = patches or clutter_patches(radar)
    ru = float(unambiguous_range(prf))
    ng = max(1, int(ru // radar.gate_m))
    nb = radar.pulses
    gate = np.floor((p.range_m % ru) / radar.gate_m).astype(int)
    keep = gate < ng
    b = np.floor((p.doppler_hz % prf) / (prf / nb)).astype(int) % nb
    m = np.zeros(ng * nb)
    np.add.at(m, gate[keep] * nb + b[keep], p.cnr[keep])
    m = m.reshape(ng, nb)
    m += m.sum(axis=1, keepdims=True) * 10 ** (radar.doppler_sidelobe_db / 10)
    tau = (np.arange(ng) + 0.5) * radar.gate_m * 2 / C
    eclipsed = (tau < radar.pw_s + radar.recovery_s) | (tau > 1 / prf - radar.pw_s)
    return FoldedMap(prf, radar.gate_m, prf / nb, radar.pulses * m, eclipsed)


# ------------------------------------------------------------------------------------------- detection
def pd_swerling1(sinr, pfa: float = 1e-6) -> np.ndarray:
    """Probability of detecting a Swerling 1 target at signal-to-interference ``sinr`` (linear) with a fixed
    threshold set for ``pfa``: ``pfa ** (1 / (1 + sinr))``."""
    return pfa ** (1.0 / (1.0 + np.asarray(sinr, float)))


def m_of_n(pds, m: int) -> np.ndarray:
    """Probability of at least ``m`` detections from independent chances with probabilities ``pds`` (first
    axis)."""
    pds = np.asarray(pds, float)
    dist = np.zeros((pds.shape[0] + 1,) + pds.shape[1:])
    dist[0] = 1.0
    for p in pds:
        dist[1:] = dist[1:] * (1 - p) + dist[:-1] * p
        dist[0] = dist[0] * (1 - p)
    return dist[m:].sum(axis=0)


@dataclass
class Detection:
    range_m: np.ndarray
    closing_ms: np.ndarray
    pd_each: np.ndarray                # (prfs, ranges, speeds)
    pd: np.ndarray                     # (ranges, speeds), m-of-n
    sinr_db: np.ndarray                # (prfs, ranges, speeds)
    maps: list


def detection(radar: PDRadar, prfs, range_m, closing_ms, rcs_m2: float = 5.0, m: int = 3, pfa: float = 1e-6,
              patches: ClutterPatches | None = None) -> Detection:
    """Probability of detecting a target of ``rcs_m2`` in the beam centre at each range and closing speed, in each
    PRF and under the m-of-n rule."""
    p = patches or clutter_patches(radar)
    R, V = np.meshgrid(np.asarray(range_m, float), np.asarray(closing_ms, float), indexing="ij")
    snr = radar.pulses * target_snr(radar, R, rcs_m2)
    pds, sinrs, maps = [], [], []
    for prf in prfs:
        fm = clutter_map(radar, prf, p)
        g, b = fm.cell(R, doppler(radar, V))
        sinr = snr / (1.0 + fm.cnr[g, b])
        sinr = np.where(fm.eclipsed[g] | ~visible(radar, prf, R, V) & (fm.cnr[g, b] > 1e3), 0.0, sinr)
        pds.append(pd_swerling1(sinr, pfa) * ~fm.eclipsed[g])
        sinrs.append(10 * np.log10(np.maximum(sinr, 1e-12)))
        maps.append(fm)
    pds = np.array(pds)
    return Detection(np.asarray(range_m, float), np.asarray(closing_ms, float), pds, m_of_n(pds, m),
                     np.array(sinrs), maps)


# ------------------------------------------------------------------------------------------- presets
PRESETS = {
    # generic sets for the default radar (X band, 250 m/s); 'medium' from design_prfs(n=8, m=3, seed=0) with a
    # 4 us pulse compressed to 1 MHz
    "low": dict(prfs=[750.0, 850.0, 950.0], m=2, pw_s=4e-6, bandwidth_hz=2.5e6),
    "medium": dict(prfs=[8150.0, 8450.0, 8900.0, 11150.0, 11650.0, 14000.0, 15450.0, 17950.0], m=3, pw_s=4e-6,
                   bandwidth_hz=1e6),
    "high": dict(prfs=[180e3, 195e3, 210e3], m=2, pw_s=1.3e-6, bandwidth_hz=None),
}


def preset(name: str, radar: PDRadar | None = None) -> tuple:
    """``(radar, prfs, m)`` for 'low', 'medium' or 'high' PRF."""
    d = PRESETS[name]
    r = (radar or PDRadar()).but(pw_s=d["pw_s"], bandwidth_hz=d["bandwidth_hz"])
    return r, list(d["prfs"]), d["m"]
