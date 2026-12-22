"""HF surface-wave radar (HFSWR): a calibrated radar equation and range-Doppler signal environment.

This module turns the published physics of coastal HF surface-wave radar into
numbers you can plot and test:

* **Sea clutter strength.** First-order Bragg scatter from a fully developed
  (Phillips-saturated) sea gives a cross section per unit area of about
  sigma0 = -17 dB near grazing for vertical polarization (Barrick, 1972,
  confirmed against NRL measurements at 10 MHz). Barrick also shows that
  the propagation loss over the imperfect sea separates out as the Norton
  attenuation factor F of the field, once each way: received clutter power
  ~ F^4 * sigma0 * A, which is 2 * (20 log10 F) in dB.
* **Bragg Doppler.** f_B = sqrt(g f / (pi c)); Barrick's measured examples
  (Crombie et al.) are +/-0.174 Hz at 2.90 MHz and +/-0.296 Hz at 8.37 MHz.
* **Ship cross section.** Skolnik's empirical HF rule,
  sigma ~ 52 sqrt(f_MHz) * D_kt^(3/2) m^2, D = displacement in kilotons.
* **System constant.** Instead of guessing transmitter power, antenna gains
  and external noise, ``calibrate_system_db`` fixes the lumped constant from
  one measured detection. The default reproduces the operational Canadian
  HFSWR result (Ponsford, Sevgi & Chan, 2001): a 4,200 grt supply vessel at
  150 nmi seen at about 28 dB SNR with the 164 s ship-mode integration.
  Treating 4,200 grt as ~4.2 kt and 3.6 MHz as the operating frequency are
  this module's assumptions.
* **Signal environment.** The range-Doppler map adds what limits real
  HFSWRs (same paper): the second-order sea continuum, Doppler-spread echoes
  of the radar's own signal reflected straight down from the ionosphere
  (near-vertical incidence, NVI) at the layer's virtual height, brief
  wide-Doppler meteor-trail echoes, and range-independent co-channel
  interference. Targets beyond the Doppler extent set by the sweep
  repetition alias back into it (Khan & Power, 1995).

* **Path loss.** The surface-wave attenuation over the sea is the residue
  series for a smooth spherical Earth of 4/3 radius (``surface.py``), applied
  once each way.

Limits: the sea is smooth, so the extra path loss of a rough sea is left out
(Barrick, 1971; it grows with frequency, range and sea state, and at 10 MHz
is put at more than 17 dB two-way at 370 km in sea state 4 and above by
Fabrizio, 2013, sec. 5.2.3); the path is all sea; the second-order continuum
is a shaped approximation, not Barrick's second-order integral; the external
noise follows frequency and local time for one site and season only.

References
----------
Barrick, D. E., "First-order theory and analysis of MF/HF/VHF scatter from
the sea," IEEE Trans. Antennas Propag., AP-20(1), 2-10, 1972.
doi:10.1109/TAP.1972.1140123

Barrick, D. E., "Theory of HF and VHF propagation across the rough sea, 2,
Application to HF and VHF propagation above the sea," Radio Science, 6(5),
527-533, 1971.

Barrick, D. E., "Remote sensing of sea state by radar," Ocean 72, IEEE Int.
Conf. on Engineering in the Ocean Environment, 1972.
doi:10.1109/OCEANS.1972.1161190

Ponsford, A. M., Sevgi, L., Chan, H. C., "An integrated maritime surveillance
system based on high-frequency surface-wave radars, Part 2: Operational
status and system performance," IEEE Antennas Propag. Mag., 43(5), 52-63,
2001.

Khan, R. H., Power, D., "Aircraft detection and tracking with high frequency
radar," IEEE International Radar Conference, 1995, 44-48.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .noise import external_noise_fa_db
from .surface import SEA, C, bragg_frequency_hz, ground_wave_field_dbuv

SIGMA0_SEA_DB = -17.0
"""Barrick (1972): first-order sea cross section per unit area, saturated sea, vertical pol, near grazing."""

NMI_KM = 1.852
REF_F_MHZ, REF_HOUR = 3.6, 12.0   # calibration detection: assumed daytime, 3.6 MHz


# ---------------------------------------------------------------------------
# radar equation pieces
# ---------------------------------------------------------------------------

def norton_factor_db(range_km, f_mhz: float, eps_r: float = SEA["eps_r"], sigma: float = SEA["sigma"],
                     curved: bool = True):
    """One-way surface-wave attenuation, 20 log10 |W| (dB, <= 0), relative to a perfectly conducting plane.

    Over the spherical Earth by default (``surface.ground_wave_attenuation``); ``curved=False`` gives
    Norton's plane-Earth fit. The echo power of a radar carries it twice, once each way.
    """
    r = np.maximum(np.asarray(range_km, dtype=float), 1e-3)
    return ground_wave_field_dbuv(r, f_mhz, eps_r, sigma, curved=curved) - (109.5 - 20.0 * np.log10(r))


def aircraft_rcs_m2(f_mhz: float, wingspan_m: float = 35.0, median: bool = True) -> float:
    """Resonant-region HF aircraft RCS (Kolosov et al. 1987, sec. 4.6).

    Peak (nose-on, horizontal pol) ~ that of a half-wave dipole resonant on the wing:
    0.86 (2 l_w)^2 at f_r = c / (2 l_w). Below resonance the RCS falls toward the
    Rayleigh region (~f^4); above it the airframe is several wavelengths long and the RCS
    levels off (taken here as ~5 dB under the peak). The lobed pattern's median sits
    10-20 dB below the peak; ``median`` takes -15 dB. A shaped approximation, not a model.
    """
    fr = C / (2 * wingspan_m) / 1e6
    u = f_mhz / fr
    peak = 0.86 * (2 * wingspan_m) ** 2
    shape = u ** 4 / (1 + u ** 4) * 2 if u < 1 else 0.32 + 0.68 * np.exp(-2.0 * (u - 1))
    return float(peak * shape * (10 ** (-1.5) if median else 1.0))


def ship_rcs_m2(f_mhz: float, displacement_kt: float) -> float:
    """Skolnik's empirical HF ship RCS rule: 52 * sqrt(f_MHz) * D_kt^1.5 (m^2)."""
    return float(52.0 * np.sqrt(f_mhz) * displacement_kt ** 1.5)


def doppler_hz(radial_ms: float, f_mhz: float) -> float:
    """Monostatic Doppler, positive for an approaching target."""
    return 2.0 * radial_ms * f_mhz * 1e6 / C


def _geom_db(f_mhz, rcs_m2, range_km, cit_s, eps_r, sigma):
    lam = C / (f_mhz * 1e6)
    r_m = np.asarray(range_km, dtype=float) * 1e3
    return (10 * np.log10(lam ** 2 * np.asarray(rcs_m2, dtype=float) * cit_s / r_m ** 4)
            + 2.0 * norton_factor_db(range_km, f_mhz, eps_r, sigma))


def calibrate_system_db(snr_db: float = 28.0, f_mhz: float = 3.6,
                        rcs_m2: float | None = None, range_km: float = 150 * NMI_KM, cit_s: float = 164.0,
                        eps_r: float = SEA["eps_r"], sigma: float = SEA["sigma"]) -> float:
    """System constant K (dB) such that SNR = K + 10log(lambda^2 sigma T / R^4) + 2 F_dB,
    where F_dB = 20 log10 |W| is the one-way surface-wave attenuation (``norton_factor_db``).

    K lumps P_avg G_t G_r / ((4 pi)^3 k T0 F_a) and losses. The defaults are the
    Ponsford/Sevgi/Chan (2001) 4,200 grt vessel at 150 nmi, 28 dB SNR.
    """
    if rcs_m2 is None:
        rcs_m2 = ship_rcs_m2(f_mhz, 4.2)
    return float(snr_db - _geom_db(f_mhz, rcs_m2, range_km, cit_s, eps_r, sigma))


@dataclass
class HFSWR:
    """A generic coastal HFSWR. Defaults sit in the 3-6 MHz band such radars use."""

    f_mhz: float = 4.5
    bandwidth_khz: float = 25.0       # range cell c / 2B = 6 km
    beamwidth_deg: float = 9.0        # 16-element receive array (Ponsford et al. 2001)
    sweep_period_s: float = 0.25      # ship mode sweep repetition -> Doppler extent +/- 1/(2T)
    sweep_period_air_s: float = 0.1   # air mode repeats faster to widen the Doppler extent (Khan & Power 1995)
    cit_ship_s: float = 164.0
    cit_air_s: float = 20.0
    system_db: float = field(default_factory=calibrate_system_db)
    eps_r: float = SEA["eps_r"]
    sigma: float = SEA["sigma"]
    sigma0_db: float = SIGMA0_SEA_DB
    adv_rec_db: float = 6.0           # approaching / receding Bragg ratio (wind toward the radar)
    hour: float = 12.0                # local time, sets the external noise
    noise_env: str = "quiet rural"    # ITU-R P.372 man-made noise environment
    site: tuple | None = None         # (lat, lon): ITU-R P.372 noise for that place and ``month`` instead
    month: int = 6
    second_order_db: float = -30.0    # second-order peaks relative to the stronger Bragg line

    @property
    def range_cell_km(self) -> float:
        return C / (2 * self.bandwidth_khz * 1e3) / 1e3

    @property
    def doppler_extent_hz(self) -> float:
        return 1.0 / (2.0 * self.sweep_period_s)

    def extent_hz(self, mode: str = "ship") -> float:
        return 1.0 / (2.0 * (self.sweep_period_s if mode == "ship" else self.sweep_period_air_s))

    @property
    def bragg_hz(self) -> float:
        return bragg_frequency_hz(self.f_mhz)

    @property
    def noise_offset_db(self) -> float:
        """External noise relative to the calibration (3.6 MHz, midday, the one-site curves), same environment."""
        return self.fa_db - external_noise_fa_db(REF_F_MHZ, REF_HOUR, self.noise_env)

    @property
    def fa_db(self) -> float:
        """External noise factor at the radar, dB above k T0 B (P.372's maps when ``site`` is set)."""
        if self.site is None:
            return float(external_noise_fa_db(self.f_mhz, self.hour, self.noise_env))
        return float(external_noise_fa_db(self.f_mhz, self.hour, self.noise_env, lat_deg=self.site[0],
                                          lon_deg=self.site[1], month=self.month))

    def target_snr_db(self, rcs_m2, range_km, cit_s: float | None = None):
        cit = self.cit_ship_s if cit_s is None else cit_s
        return (self.system_db - self.noise_offset_db
                + _geom_db(self.f_mhz, rcs_m2, range_km, cit, self.eps_r, self.sigma))

    def detection_range_km(self, rcs_m2: float, threshold_db: float = 13.0, cit_s: float | None = None,
                           max_km: float = 800.0) -> float:
        """Farthest range where the target's SNR reaches ``threshold_db`` (noise-limited)."""
        r = np.linspace(5.0, max_km, 1600)
        ok = np.nonzero(self.target_snr_db(rcs_m2, r, cit_s) >= threshold_db)[0]
        return float(r[ok[-1]]) if ok.size else 0.0

    def sea_cnr_db(self, range_km, cit_s: float | None = None):
        """Total first-order sea echo (both Bragg lines) per range cell, dB above noise in one Doppler bin."""
        r = np.asarray(range_km, dtype=float)
        area = r * 1e3 * np.radians(self.beamwidth_deg) * self.range_cell_km * 1e3
        return self.target_snr_db(10 ** (self.sigma0_db / 10) * area, r, cit_s)


# ---------------------------------------------------------------------------
# range-Doppler signal environment
# ---------------------------------------------------------------------------

@dataclass
class SWRTarget:
    name: str
    range_km: float
    radial_ms: float          # + toward the radar
    rcs_m2: float


@dataclass
class SWRMap:
    range_km: np.ndarray
    doppler_hz: np.ndarray
    power_db: np.ndarray      # (n_range, n_doppler), dB above the noise floor in one Doppler bin
    cit_s: float
    mode: str
    radar: HFSWR
    nvi_km: list = field(default_factory=list)
    targets: list = field(default_factory=list)   # dicts: name, range_km, doppler_hz, aliased, snr_db
    interferer_hz: float | None = None


def nvi_virtual_heights_km(iono, f_mhz: float) -> list[float]:
    """Ranges where the radar's own signal returns from straight overhead: h' and its 2-hop echo at 2h'."""
    from .raytrace import vertical_ionogram
    h = float(vertical_ionogram(iono, [f_mhz])[0])
    return [] if not np.isfinite(h) else [h, 2 * h]


def _alias(fd: float, extent: float) -> float:
    return (fd + extent) % (2 * extent) - extent


def second_order_shape(fd, fb):
    """Shaped second-order continuum (peak 1 at +/-sqrt(2) f_B), a stand-in for Barrick's second-order integral."""
    a = np.abs(np.asarray(fd, dtype=float))
    peaks = np.exp(-0.5 * ((a - np.sqrt(2) * fb) / (0.06 * fb)) ** 2)
    floor = 10 ** (-0.8) * np.where(a < 2.2 * fb, 1.0, np.exp(-(a - 2.2 * fb) / (0.12 * fb)))
    notch = 1 - 0.7 * np.exp(-0.5 * ((a - fb) / (0.05 * fb)) ** 2)
    return (peaks + floor) * notch


def range_doppler_environment(radar: HFSWR, mode: str = "ship", max_range_km: float = 400.0,
                              targets: list[SWRTarget] | None = None, iono=None, n_meteors: int = 2,
                              interference: bool = True, iono_reflect_db: float = -55.0,
                              seed: int = 0) -> SWRMap:
    """Simulated HFSWR range-Doppler map, in dB above noise per Doppler bin.

    mode "ship" uses the long CIT (fine Doppler, Bragg lines resolved);
    mode "air" uses the short CIT and the full Doppler extent. ``iono``
    (an Ionosphere or ProfileTable) adds near-vertical-incidence clutter at
    the virtual height for the radar frequency; ``iono_reflect_db`` lumps the
    ionospheric reflection loss and the antennas' weak response straight up.
    """
    rng = np.random.default_rng(seed)
    cit = radar.cit_ship_s if mode == "ship" else radar.cit_air_s
    ext = radar.extent_hz(mode)
    span = min(ext, 2.5 * radar.bragg_hz if mode == "ship" else ext)
    df = 1.0 / cit
    fd = np.arange(-span, span, df)
    dr = radar.range_cell_km
    rr = np.arange(dr, max_range_km + dr / 2, dr)
    fb = radar.bragg_hz
    bin_w = max(df, 0.004)

    def line(f0, width=bin_w):
        return np.exp(-0.5 * ((fd - f0) / width) ** 2)

    p = np.ones((rr.size, fd.size))                                 # noise floor = 1 (0 dB)
    sea = 10 ** (radar.sea_cnr_db(rr, cit) / 10)                    # total first-order power per cell
    adv = 10 ** (radar.adv_rec_db / 10)
    first = (adv * line(fb) + line(-fb)) / (adv + 1)
    second = 10 ** (radar.second_order_db / 10) * adv / (adv + 1) * second_order_shape(fd, fb)
    second *= np.where(fd > 0, 1.0, 1 / np.sqrt(adv))
    p += np.outer(sea, first + second)

    nvi = []
    if iono is not None:
        nvi = [h for h in nvi_virtual_heights_km(iono, radar.f_mhz) if h <= max_range_km + 3 * dr]
        lam = C / (radar.f_mhz * 1e6)
        for k, h in enumerate(nvi):
            snr = radar.system_db + 10 * np.log10(4 * np.pi * lam ** 2 * cit / (2 * h * 1e3) ** 2) \
                + iono_reflect_db - 12.0 * k
            # Doppler-spread by ionospheric motion: the energy of one coherent line spread over ~0.4 Hz
            dop = np.exp(-0.5 * ((fd - rng.normal(0, 0.03)) / 0.17) ** 2)
            dop *= df / (dop.sum() * df)
            rshape = np.exp(-0.5 * ((rr - h) / (dr + 0.02 * h)) ** 2)
            p += 10 ** (snr / 10) * np.outer(rshape, dop)

    for _ in range(n_meteors):
        r0, f0 = rng.uniform(90, min(max_range_km, 450)), rng.uniform(-0.8, 0.8) * min(ext, 4.0)
        lvl = 10 ** (rng.uniform(25, 35) / 10)
        p += lvl * np.outer(np.exp(-0.5 * ((rr - r0) / dr) ** 2), np.exp(-0.5 * ((fd - f0) / 1.2) ** 2))

    interferer_hz = None
    if interference:
        interferer_hz = f0 = rng.uniform(-0.9, 0.9) * span
        p += 10 ** (rng.uniform(15, 22) / 10) * np.outer(np.ones_like(rr), line(f0, 2 * df))

    tinfo = []
    for t in targets or []:
        f_true = doppler_hz(t.radial_ms, radar.f_mhz)
        f_al = _alias(f_true, ext)
        snr = float(radar.target_snr_db(t.rcs_m2, t.range_km, cit))
        visible = abs(f_al) < span
        # range migration: a fast target crosses several cells during the CIT, so a plain
        # range-Doppler transform smears it in range and Doppler (velocity-matched filtering fixes this)
        walk_km = abs(t.radial_ms) * cit / 1e3
        n_cells = max(1.0, walk_km / dr)
        if visible:
            r_mid = t.range_km - np.sign(t.radial_ms) * walk_km / 2
            rprof = np.exp(-0.5 * ((rr - r_mid) / (0.5 * dr + walk_km / 2.5)) ** 2)
            rprof /= rprof.max()
            p += 10 ** (snr / 10) / n_cells ** 2 * np.outer(rprof, line(f_al, bin_w * n_cells))
        tinfo.append(dict(name=t.name, range_km=t.range_km, doppler_hz=f_al, true_doppler_hz=f_true,
                          aliased=abs(f_true) > ext, smeared=n_cells > 1.5, snr_db=snr, in_display=visible))

    p *= rng.exponential(1.0, p.shape)                               # periodogram fluctuation
    return SWRMap(rr, fd, 10 * np.log10(p), cit, mode, radar, nvi, tinfo, interferer_hz)


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------

def _rd_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("swr", ["#0b1020", "#1d3b6e", "#2f7fc1", "#8fd0c8", "#f2e8b0", "#ffffff"])


def plot_swr_map(m: SWRMap, ax, vmax_db: float = 70.0, annotate: bool = True, title: str | None = None):
    import matplotlib.patheffects as pe

    from .plots import INK, _style
    mesh = ax.pcolormesh(m.doppler_hz, m.range_km, np.clip(m.power_db, 0, None), cmap=_rd_cmap(), vmin=0,
                         vmax=vmax_db, shading="auto", rasterized=True)
    ax.set_xlabel("Doppler (Hz)")
    ax.set_ylabel("range (km)")
    _style(ax)
    ax.set_title(title or f"{m.mode} mode: CIT {m.cit_s:g} s", fontsize=10, loc="left", color=INK)
    if annotate:
        fb = m.radar.bragg_hz
        if fb < m.doppler_hz.max():
            for s in (-1, 1):
                ax.axvline(s * fb, color="white", lw=0.5, ls=":", alpha=0.7)
        for h in m.nvi_km:
            txt = ax.annotate("ionosphere overhead (h')" if h == m.nvi_km[0] else "2 × h'", (m.doppler_hz.min(), h),
                              (4, 3), textcoords="offset points", color="white", fontsize=7.5)
            txt.set_path_effects([pe.withStroke(linewidth=2.0, foreground="#0b1020")])
        if m.interferer_hz is not None:
            txt = ax.annotate("co-channel interference", (m.interferer_hz, m.range_km.max()), (3, -12),
                              textcoords="offset points", color="white", fontsize=7.5, rotation=90, va="top")
            txt.set_path_effects([pe.withStroke(linewidth=2.0, foreground="#0b1020")])
        for t in m.targets:
            if t["in_display"]:
                tags = [w for w, on in (("aliased", t["aliased"]), ("smeared", t.get("smeared"))) if on]
                lab = t["name"] + (f" ({', '.join(tags)})" if tags else "")
                right = t["doppler_hz"] > 0.3 * m.doppler_hz.max()
                txt = ax.annotate(lab, (t["doppler_hz"], t["range_km"]), (-10 if right else 10, 8),
                                  textcoords="offset points", ha="right" if right else "left",
                                  color="white", fontsize=8, weight="bold",
                                  arrowprops=dict(arrowstyle="-", color="white", lw=0.7))
                txt.set_path_effects([pe.withStroke(linewidth=2.2, foreground="#0b1020")])
    return mesh


def plot_swr_environment(radar: HFSWR | None = None, iono=None, targets: list[SWRTarget] | None = None,
                         max_range_km: float = 400.0, seed: int = 3, width_in: float = 13.0):
    """Three panels: ship-mode map, air-mode map, and the Doppler spectrum through the ship's range cell."""
    import matplotlib.pyplot as plt

    from .plots import INK, INK2, _style
    radar = radar or HFSWR()
    if iono is None:
        from .ionosphere import Ionosphere
        iono = Ionosphere.simple()
    if targets is None:
        targets = [SWRTarget("ship 4.2 kt", 180.0, -6.0, ship_rcs_m2(radar.f_mhz, 4.2)),
                   SWRTarget("trawler 0.5 kt", 95.0, 3.0, ship_rcs_m2(radar.f_mhz, 0.5)),
                   SWRTarget("aircraft", 120.0, 150.0, aircraft_rcs_m2(radar.f_mhz))]
    ms = range_doppler_environment(radar, "ship", max_range_km, targets, iono, seed=seed)
    ma = range_doppler_environment(radar, "air", max_range_km, targets, iono, seed=seed + 1)
    fig = plt.figure(figsize=(width_in, width_in * 0.42), facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.15, 0.9], wspace=0.32, left=0.05, right=0.985, top=0.80,
                          bottom=0.13)
    ax1, ax2, ax3 = (fig.add_subplot(gs[0, i]) for i in range(3))
    m1 = plot_swr_map(ms, ax1, title=f"Ship mode: CIT {ms.cit_s:g} s, Bragg lines ±{radar.bragg_hz:.3f} Hz")
    plot_swr_map(ma, ax2, title=f"Air mode: CIT {ma.cit_s:g} s, Doppler extent ±{radar.extent_hz('air'):.1f} Hz")
    cb = fig.colorbar(m1, ax=[ax1, ax2], fraction=0.025, pad=0.01)
    cb.set_label("dB above noise", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    ship = targets[0]
    k = int(np.argmin(np.abs(ms.range_km - ship.range_km)))
    ax3.plot(ms.doppler_hz, ms.power_db[k], color="#2f7fc1", lw=0.8)
    ax3.set_xlabel("Doppler (Hz)")
    ax3.set_ylabel("dB above noise")
    ax3.set_title(f"Doppler spectrum at {ms.range_km[k]:.0f} km (ship's cell)", fontsize=10, loc="left", color=INK)
    t = ms.targets[0]
    ax3.annotate(f"ship, SNR {t['snr_db']:.0f} dB", (t["doppler_hz"], ms.power_db[k].max() * 0 + t["snr_db"]),
                 (10, 10), textcoords="offset points", fontsize=8, color=INK,
                 arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    for s, lab in ((1, "approaching\nBragg"), (-1, "receding\nBragg")):
        ax3.annotate(lab, (s * radar.bragg_hz, ms.power_db[k][np.argmin(np.abs(ms.doppler_hz - s * radar.bragg_hz))]),
                     (0, 6), textcoords="offset points", ha="center", fontsize=7.5, color=INK2)
    ax3.set_ylim(-5, max(80, ms.power_db[k].max() + 8))
    _style(ax3)
    fig.suptitle(f"HF surface-wave radar signal environment, {radar.f_mhz:g} MHz "
                 f"({radar.range_cell_km:.0f} km cells, {radar.beamwidth_deg:g}° beam)",
                 x=0.05, ha="left", fontsize=13, color=INK, weight="bold")
    fig.text(0.05, 0.875, "Sea clutter from Barrick's σ0 = −17 dB with the two-way loss over a spherical sea; system constant "
             "calibrated to an operational HFSWR detection (4,200 grt at 150 nmi, 28 dB SNR).\n"
             "Also simulated: second-order sea echo, the radar's own echo from the ionosphere overhead, "
             "meteor trails, co-channel interference, Doppler aliasing and range-cell migration.",
             fontsize=8.5, color=INK2, linespacing=1.4)
    return fig, (ms, ma)


def plot_swr_frequency_tradeoff(freqs_mhz=(3.5, 4.5, 6.0, 8.0, 12.0), displacement_kt: float = 4.2,
                                max_range_km: float = 450.0, width_in: float = 11.5):
    """Left: ship SNR vs range by frequency (midday). Right: detection range vs frequency, day and night.

    Sea-path loss grows quickly with frequency while external noise falls, so
    there is a best frequency, and it moves with the time of day.
    """
    import matplotlib.pyplot as plt

    from .plots import INK, INK2, _style
    r = np.linspace(20, max_range_km, 300)
    fig, axes = plt.subplots(1, 2, figsize=(width_in, width_in * 0.4), facecolor="white")
    cols = plt.get_cmap("viridis")(np.linspace(0.05, 0.85, len(freqs_mhz)))
    for f, c in zip(freqs_mhz, cols):
        rad = HFSWR(f_mhz=f)
        axes[0].plot(r, rad.target_snr_db(ship_rcs_m2(f, displacement_kt), r), color=c, lw=1.6, label=f"{f:g} MHz")
    axes[0].axhline(13, color=INK2, lw=0.6, ls="--")
    axes[0].text(r[0], 14, "13 dB detection threshold", ha="left", va="bottom", fontsize=7.5, color=INK2)
    axes[0].set_ylim(-30, 100)
    axes[0].set_xlabel("range (km)")
    axes[0].set_ylabel("ship SNR, 164 s CIT (dB)")
    axes[0].set_title(f"{displacement_kt:g} kt ship at 12:00 local (Skolnik RCS rule)", fontsize=10, loc="left",
                      color=INK)
    axes[0].legend(fontsize=8, frameon=False)
    fgrid = np.linspace(2.0, 15.0, 66)
    for hour, ls, lab in ((12, "-", "12:00"), (23, "--", "23:00")):
        for kt, col in ((4.2, "#2f7fc1"), (0.5, "#d1495b")):
            rng_km = [HFSWR(f_mhz=f, hour=hour).detection_range_km(ship_rcs_m2(f, kt)) for f in fgrid]
            axes[1].plot(fgrid, rng_km, color=col, ls=ls, lw=1.6, label=f"{kt:g} kt, {lab}")
    axes[1].set_xlabel("frequency (MHz)")
    axes[1].set_ylabel("detection range (km)")
    axes[1].set_title("Detection range vs frequency: sea loss vs external noise", fontsize=10, loc="left",
                      color=INK)
    axes[1].legend(fontsize=8, frameon=False)
    for ax in axes:
        _style(ax)
    fig.suptitle("Why surface-wave radars use low HF, and why they reach farther by day",
                 x=0.06, ha="left", fontsize=12, color=INK, weight="bold")
    fig.tight_layout()
    return fig
