"""Radar cross section of antennas and phased arrays: what an antenna hands back to a radar that lights it up.

**One antenna** (Liu, Jia and Gong, ch. 2; Hansen 1989). The field an antenna scatters with a load ``Z_l`` on its
port splits into two parts::

    E_s(Z_l) = E_s(Z_c) + Gamma_l / (1 - Gamma_l Gamma_a) * b0 * E_t1

The first is the *structural mode*: what it scatters with a matched load, as a lump of metal. The second is the
*antenna mode*: what the load reflects back up the line and the antenna reradiates, through its own pattern.
``Gamma_l`` is the load's reflection coefficient, ``Gamma_a`` the antenna's own, seen from the line. Reradiated
with a fully reflecting load, the antenna mode alone has an RCS of ``G^2 lambda^2 / (4 pi)`` (the book's eq. 3.11):
gain counts twice, on the way in and on the way out. :func:`load_rcs` adds the two with their phases; a reactive
load can cancel the structural mode at one angle and frequency, or double it.

**A phased array** (ch. 4.4). With no coupling and identical elements, the antenna-mode field of an active array is
the sum over elements of ``b0 * Gamma_k * exp(j (k_s - k_i) . rho_k)``, and the reflection seen at element ``k``
splits into a constant part, reflected before the phase shifter (at the radiator and its match), and a part
reflected behind it (at the T/R module, limiter or LNA) that passes the phase shifter twice::

    Gamma_k = Gamma_const + M * exp(j (1 + t) psi_k)

The constant part is the *reflection* term (eq. 4.29): an array factor with no scan in it, so it peaks in the
mirror direction like the plate. The other is the *phased* term (eq. 4.30): with reciprocal phase shifters
(``t = 1``) its phases are the transmit phases doubled, so in the monostatic direction it peaks where the beam
points. Both are array factors of point-like reradiators, so both have Bragg lobes where
``sin(theta) - sin(theta_0) = m lambda / (2 d)`` (eq. 4.31 to 4.34), at half the spacing at which a beam would
have grating lobes; the plate's structural mode has none, because a continuous plate fills every cell.
Phase-shifter bits turn into quantization lobes in the phased term, at twice the phase error.

**Cancelling reflections** (ch. 8 and 9). Cells that reflect with two phases in a checkerboard cancel each other
in the backward direction; against a metal plate of the same size the reduction is
``|(A1 exp(j phi1) + A2 exp(j phi2)) / 2|^2``, so 10 dB needs a phase difference within ``180 +- 37`` degrees with
equal amplitudes. A polarization-rotating surface laid as a checkerboard cuts the co-polarized echo to
``1 - PCR`` of the plate's (eq. 8.6): 10 dB needs a polarization conversion ratio of 90 %.

Monostatic throughout; angles in the plane of a line of columns, measured from the array's normal; RCS in square
metres (dBsm where it says so). The structural mode is physical optics for a flat plate.

References
----------
* Y. Liu, Y. Jia and S. Gong, *Antenna Radar Cross Section: Theory and Design*, Springer, 2025, ch. 2, 4, 8, 9.
* R. C. Hansen, "Relationships between antennas as scatterers and as radiators," *Proc. IEEE*, 77(5), 659-662,
  1989.
* R. B. Green, "Scattering from conjugate-matched antennas," *IEEE Trans. Antennas Propag.*, 14(1), 17-21, 1966.
* E. F. Knott, J. F. Shaeffer and M. T. Tuley, *Radar Cross Section*, 2nd ed., SciTech, 2004.
* J. Albersheim, "A closed-form approximation to Robertson's detection characteristics," *Proc. IEEE*, 69(7), 839,
  1981.
* M. I. Skolnik, *Introduction to Radar Systems*, 3rd ed., McGraw-Hill, 2001, ch. 2.
* M. Paquay, J.-C. Iriarte, I. Ederra, R. Gonzalo and P. de Maagt, "Thin AMC structure for radar cross-section
  reduction," *IEEE Trans. Antennas Propag.*, 55(12), 3630-3638, 2007.
* D. F. Sievenpiper et al., "High-impedance electromagnetic surfaces with a forbidden frequency band," *IEEE
  Trans. Microwave Theory Tech.*, 47(11), 2059-2074, 1999.
"""

from __future__ import annotations

import math

import numpy as np

C = 299_792_458.0
ETA0 = 376.730313668


def dbsm(sigma) -> np.ndarray:
    """RCS in dB relative to a square metre."""
    return 10 * np.log10(np.maximum(np.abs(sigma), 1e-30))


def reflection(z_load, z_ref: float = 50.0) -> np.ndarray:
    """Reflection coefficient of a load on a line of impedance ``z_ref`` (``inf`` for an open circuit)."""
    z = np.asarray(z_load, dtype=complex)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = (z - z_ref) / (z + z_ref)
    return np.where(np.isinf(z), 1.0 + 0j, g)


# ------------------------------------------------------------------ one antenna and its load

def antenna_mode_rcs(gain_db: float, wavelength_m: float) -> float:
    """RCS of the antenna mode alone with a fully reflecting load: ``G^2 lambda^2 / (4 pi)`` (square metres)."""
    g = 10 ** (gain_db / 10)
    return g * g * wavelength_m ** 2 / (4 * math.pi)


def load_rcs(gamma_l, structural_m2: float, structural_phase_deg: float, gain_db: float, wavelength_m: float,
             gamma_a: complex = 0.0) -> np.ndarray:
    """Total monostatic RCS with load reflection ``gamma_l``: the structural mode (its RCS and its phase against the
    antenna mode's reference) plus ``Gamma_l / (1 - Gamma_l Gamma_a)`` of the fully reflected antenna mode."""
    gl = np.asarray(gamma_l, dtype=complex)
    s = math.sqrt(structural_m2) * np.exp(1j * math.radians(structural_phase_deg))
    a = math.sqrt(antenna_mode_rcs(gain_db, wavelength_m)) * gl / (1 - gl * gamma_a)
    return np.abs(s + a) ** 2


def split_modes(e_matched: complex, e_short: complex, e_open: complex) -> dict:
    """Separate the two modes from complex scattered amplitudes (``sqrt`` of the RCS, with phase) measured with a
    matched load, a short and an open, for an antenna matched to its line (``Gamma_a = 0``): the structural mode is
    the matched one, the antenna mode ``(open - short) / 2``, and ``(open + short) / 2 - matched`` should be zero."""
    return {"structural": e_matched, "antenna": (e_open - e_short) / 2, "residual": (e_open + e_short) / 2 - e_matched}


# ------------------------------------------------------------------ a phased array

def element_gain_db(dx_wl: float, dy_wl: float) -> float:
    """Gain of one cell of a large array: ``4 pi A / lambda^2`` (dB)."""
    return 10 * math.log10(4 * math.pi * dx_wl * dy_wl)


def quantize(phase, bits: int | None):
    """Phase-shifter phases rounded to ``bits`` bits (``None``: continuous)."""
    if bits is None:
        return phase
    step = 2 * math.pi / 2 ** bits
    return np.round(np.asarray(phase) / step) * step


def array_rcs(theta_deg, n: int = 32, m: int = 32, d_wl: float = 0.5, freq_hz: float = 10e9, scan_deg: float = 0.0,
              gamma_const: complex = 0.2, gamma_phased: complex = 0.3, structural: float = 1.0, t: int = 1,
              bits: int | None = None, weights=None, keep=None, q: float = 1.0, tilt_deg: float = 0.0) -> dict:
    """Monostatic RCS of an ``n``-column by ``m``-row array, cells ``d_wl`` wavelengths square, cut in the plane of
    the columns. Returns each term's RCS (square metres) and the total at radar angles ``theta_deg``, measured from
    the platform's normal; the array face is turned ``tilt_deg`` away from it (an oblique installation).

    * ``structural``: the face's reflectivity as a plate (1 for metal, 0 if hidden): physical optics,
      ``-sqrt(4 pi) A cos(theta) / lambda`` per cell with the cell's own pattern, so no Bragg lobes.
    * ``gamma_const``: reflection in front of the phase shifters (radiator mismatch), the reflection term.
    * ``gamma_phased``: reflection behind them, which passes the phase shifter ``1 + t`` times (``t = 1``
      reciprocal, ``t = -1`` non-reciprocal), the phased term. ``weights`` (amplitude per column, receive and
      transmit alike) scale it twice; ``bits`` quantizes the phases.
    * ``keep``: columns present (a thinned array); missing columns reradiate nothing but the face still reflects.
    Each element reradiates through ``G_e f(theta)^2``, ``f = cos^q``.
    """
    lam = C / freq_hz
    th = np.radians(np.asarray(theta_deg, float) - tilt_deg)
    s = np.sin(th)
    x = (np.arange(n) - (n - 1) / 2) * d_wl * lam
    k = 2 * math.pi / lam
    path = np.exp(2j * k * np.outer(s, x))                                      # two-way, monostatic
    cell = d_wl * lam
    face = np.clip(np.cos(th), 0, None)
    plate = -math.sqrt(4 * math.pi) * (cell * m * cell) / lam * face * np.sinc(2 * d_wl * s)
    e_struct = structural * plate * path.sum(axis=1)
    ge = 10 ** (element_gain_db(d_wl, d_wl) / 10)
    reradiate = m * lam * ge * face ** (2 * q) / math.sqrt(4 * math.pi)        # per column, |Gamma| = 1
    present = np.ones(n) if keep is None else np.asarray(keep, float)
    w = np.ones(n) if weights is None else np.asarray(weights, float) / np.max(weights)
    psi = quantize(-k * x * math.sin(math.radians(scan_deg)), bits)             # transmit phases toward the scan
    e_refl = reradiate * (path @ (present * gamma_const))
    e_phas = reradiate * (path @ (present * w * w * gamma_phased * np.exp(1j * (1 + t) * psi)))
    total = e_struct + e_refl + e_phas
    return {"theta": np.asarray(theta_deg, float), "structural": np.abs(e_struct) ** 2,
            "reflection": np.abs(e_refl) ** 2, "phased": np.abs(e_phas) ** 2, "total": np.abs(total) ** 2,
            "wavelength": lam, "plate_peak": 4 * math.pi * (n * cell * m * cell) ** 2 / lam ** 2}


def bragg_angles(d_wl: float, scan_deg: float = 0.0) -> list:
    """Angles (deg) of the antenna-mode peaks: ``sin(theta) = sin(scan) + m / (2 d)``, within real space."""
    s0 = math.sin(math.radians(scan_deg))
    out = []
    for mm in range(-8, 9):
        v = s0 + mm / (2 * d_wl)
        if abs(v) <= 1:
            out.append(math.degrees(math.asin(v)))
    return sorted(out)


# ------------------------------------------------------------------ cancelling reflections

def checkerboard_reduction_db(a1: float, phi1_deg, a2: float, phi2_deg) -> np.ndarray:
    """Backscatter of a checkerboard of two reflectors against a metal plate: ``|(A1 e^jphi1 + A2 e^jphi2) / 2|^2``
    in dB (negative is a reduction)."""
    v = (a1 * np.exp(1j * np.radians(phi1_deg)) + a2 * np.exp(1j * np.radians(phi2_deg))) / 2
    return 20 * np.log10(np.maximum(np.abs(v), 1e-15))


def phase_window_deg(reduction_db: float = 10.0) -> float:
    """Half-width of the phase-difference window around 180 deg that gives ``reduction_db`` with equal amplitudes."""
    return 180.0 - 2 * math.degrees(math.acos(10 ** (-reduction_db / 20)))


def prrs_reduction_db(pcr) -> np.ndarray:
    """Checkerboard of polarization-rotating cells: co-polarized echo ``1 - PCR`` of the plate's (dB)."""
    return 10 * np.log10(np.maximum(1 - np.asarray(pcr, float), 1e-15))


def amc_reflection(freq_hz, f0_hz: float, bandwidth: float = 0.25):
    """Reflection coefficient of an artificial magnetic conductor (a lossless high-impedance surface): a parallel LC
    sheet over ground, ``Z_s = j w L / (1 - w^2 L C)``, with resonance ``f0`` and relative bandwidth ``Z_0``-ratio
    ``bandwidth`` (``sqrt(L / C) / eta0``; Sievenpiper 1999). Phase 0 at ``f0``, +-90 deg at its band edges."""
    f = np.asarray(freq_hz, float)
    w0 = 2 * math.pi * f0_hz
    lc_ratio = bandwidth * ETA0                                                 # sqrt(L / C)
    L, Cc = lc_ratio / w0, 1 / (lc_ratio * w0)
    w = 2 * math.pi * f
    with np.errstate(divide="ignore", invalid="ignore"):
        zs = 1j * w * L / (1 - w * w * L * Cc)
        g = (zs - ETA0) / (zs + ETA0)
    return np.where(np.isfinite(g), g, 1.0 + 0j)


def checkerboard_band(freq_hz, f1_hz: float, f2_hz: float, bandwidth: float = 0.25, reduction_db: float = 10.0,
                      metal: bool = False) -> dict:
    """Two AMCs resonant at ``f1`` and ``f2`` (or one AMC against metal) in a checkerboard: reduction against
    frequency and the band where it reaches ``reduction_db``."""
    g1 = amc_reflection(freq_hz, f1_hz, bandwidth)
    g2 = -np.ones_like(g1) if metal else amc_reflection(freq_hz, f2_hz, bandwidth)
    red = 20 * np.log10(np.maximum(np.abs((g1 + g2) / 2), 1e-15))
    ok = red <= -reduction_db
    f = np.asarray(freq_hz, float)
    band = (float(f[ok].min()), float(f[ok].max())) if ok.any() else (math.nan, math.nan)
    runs, start = [], None                                                      # contiguous bands
    for i, v in enumerate(ok):
        if v and start is None:
            start = i
        if start is not None and (not v or i == len(ok) - 1):
            end = i if v else i - 1
            runs.append((float(f[start]), float(f[end])))
            start = None
    widest = max(runs, key=lambda r: r[1] - r[0]) if runs else (math.nan, math.nan)
    centre = (widest[0] + widest[1]) / 2
    return {"freq": f, "reduction_db": red, "phase_diff_deg": np.degrees(np.angle(g1 / g2)), "band": band,
            "widest": widest, "fractional": (widest[1] - widest[0]) / centre if runs else 0.0}


# ------------------------------------------------------------------ how far away a radar sees it

K_BOLTZMANN = 1.380649e-23


def albersheim_snr_db(pd: float = 0.9, pfa: float = 1e-6, n_pulses: int = 1) -> float:
    """Single-pulse SNR (dB) a non-fluctuating target needs for ``pd`` at ``pfa`` with ``n_pulses`` integrated
    non-coherently (Albersheim 1981; good to 0.2 dB for 0.1 < pd < 0.9, 1e-7 < pfa < 1e-3, 1 <= n <= 8096)."""
    a = math.log(0.62 / pfa)
    b = math.log(pd / (1 - pd))
    n = n_pulses
    return -5 * math.log10(n) + (6.2 + 4.54 / math.sqrt(n + 0.44)) * math.log10(a + 0.12 * a * b + 1.7 * b)


def radar_range_m(sigma_m2, freq_hz: float = 10e9, peak_power_w: float = 10e3, gain_db: float = 35.0,
                  bandwidth_hz: float = 1e6, noise_figure_db: float = 4.0, losses_db: float = 6.0,
                  snr_db: float | None = None, pd: float = 0.9, pfa: float = 1e-6, n_pulses: int = 16) -> np.ndarray:
    """Detection range of a monostatic radar against RCS ``sigma_m2`` from the radar range equation,
    ``R^4 = P G^2 lambda^2 sigma / ((4 pi)^3 k T0 F B L SNR)``, with the SNR from :func:`albersheim_snr_db` unless
    given. The defaults are a generic X-band pulse radar."""
    lam = C / freq_hz
    snr = albersheim_snr_db(pd, pfa, n_pulses) if snr_db is None else snr_db
    g = 10 ** (gain_db / 10)
    noise = K_BOLTZMANN * 290.0 * 10 ** (noise_figure_db / 10) * bandwidth_hz
    r4 = peak_power_w * g * g * lam * lam * np.asarray(sigma_m2, float) / ((4 * math.pi) ** 3 * noise
                                                                          * 10 ** ((losses_db + snr) / 10))
    return r4 ** 0.25


def horizon_m(radar_height_m: float, target_height_m: float) -> float:
    """Radar horizon over a smooth earth, refraction taken as a 4/3 earth radius (m)."""
    r = 4.0 / 3.0 * 6_371_000.0
    return math.sqrt(2 * r * radar_height_m) + math.sqrt(2 * r * target_height_m)


# ------------------------------------------------------------------ demos and figures

def run_load(plots: bool = True):
    """One patch at 10 GHz on a small ground plane: its RCS with short, open and matched loads and against a reactive
    load's phase. Returns (lines, figures, data)."""
    lam = C / 10e9
    gain = 7.0
    sa = antenna_mode_rcs(gain, lam)
    ss, ph = 0.6 * sa, 150.0
    lines = [f"A patch of 7 dBi at 10 GHz: antenna mode with a fully reflecting load G^2 lambda^2 / (4 pi) = "
             f"{dbsm(sa):.1f} dBsm; structural mode taken as {dbsm(ss):.1f} dBsm, {ph:.0f} deg from it"]
    for name, z in (("matched (50 ohm)", 50.0), ("short", 0.0), ("open", np.inf), ("75 ohm", 75.0)):
        g = complex(reflection(z))
        lines.append(f"  {name:17s} Gamma = {g.real:+.2f}{g.imag:+.2f}j   RCS {dbsm(load_rcs(g, ss, ph, gain, lam)):6.1f} dBsm")
    phase = np.linspace(-180, 180, 721)
    sig = load_rcs(np.exp(1j * np.radians(phase)), ss, ph, gain, lam)
    lo, hi = phase[np.argmin(sig)], phase[np.argmax(sig)]
    lines.append(f"  a lossless reactive load (|Gamma| = 1): from {dbsm(sig.min()):.1f} dBsm at {lo:+.0f} deg of Gamma "
                 f"to {dbsm(sig.max()):.1f} dBsm at {hi:+.0f} deg")
    g_null = -math.sqrt(ss / sa) * np.exp(1j * math.radians(ph))
    lines.append(f"  a lossy load can cancel it exactly: Gamma_l = {abs(g_null):.2f} at {math.degrees(np.angle(g_null)):+.0f} deg: "
                 "the antenna mode then equals the structural mode and opposes it, at this angle and frequency only")
    ga = 0.3
    sig_a = load_rcs(np.exp(1j * np.radians(phase)), ss, ph, gain, lam, gamma_a=ga)
    lines.append(f"  with the antenna itself mismatched (Gamma_a = {ga}): {dbsm(sig_a.min()):.1f} to "
                 f"{dbsm(sig_a.max()):.1f} dBsm, the multiple reflections shifting the best load")
    figs = {}
    if plots:
        figs["load"] = figure_load(phase, sig, sig_a, ss, sa)
    return lines, figs, {"phase": phase, "sigma": sig, "sigma_mismatched": sig_a, "antenna": sa, "structural": ss}


def figure_load(phase, sig, sig_a, ss, sa):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.2))
    ax[0].plot(phase, dbsm(sig), color="#1c7ed6", label="antenna matched to the line")
    ax[0].plot(phase, dbsm(sig_a), color="#e03131", label="antenna mismatched, Gamma_a = 0.3")
    ax[0].axhline(dbsm(ss), color="0.5", ls=":", label="structural mode alone (matched load)")
    ax[0].axhline(dbsm(sa), color="0.3", ls="--", label="antenna mode alone, |Gamma_l| = 1")
    top = max(dbsm(sig).max(), dbsm(sig_a).max())
    for v, lab in ((-179, "short"), (0, "open"), (179, "short")):
        ax[0].axvline(v, color="0.8", lw=0.8)
        ax[0].text(v, top + 0.6, lab, fontsize=7.5, ha="left" if v < 0 and v < -90 else ("right" if v > 90 else "center"))
    ax[0].set_ylim(top - 20, top + 2)
    ax[0].set_xlabel("phase of the load's reflection coefficient, deg (|Gamma_l| = 1)")
    ax[0].set_ylabel("monostatic RCS, dBsm")
    ax[0].legend(fontsize=7.5, loc="lower left")
    ax[0].set_title("One patch at 10 GHz: the load decides the echo", fontsize=9, loc="left")
    mag = np.linspace(0, 1, 101)
    ph = np.linspace(-180, 180, 181)
    M, P = np.meshgrid(mag, ph, indexing="ij")
    S = load_rcs(M * np.exp(1j * np.radians(P)), ss, 150.0, 7.0, C / 10e9)
    im = ax[1].pcolormesh(ph, mag, dbsm(S), shading="auto", cmap="viridis")
    fig.colorbar(im, ax=ax[1], label="dBsm")
    ax[1].set_xlabel("phase of Gamma_l, deg")
    ax[1].set_ylabel("|Gamma_l|")
    ax[1].set_title("RCS over the load's reflection coefficient", fontsize=9, loc="left")
    fig.tight_layout()
    return fig


def run_array(plots: bool = True):
    """A 32 by 32 array at 10 GHz: its three terms steered to 30 deg; Bragg lobes at a wider spacing; quantization
    lobes from 3-bit phase shifters; an oblique installation with and without low sidelobes. Returns (lines,
    figures, data)."""
    from .core import taylor
    from .shaped import thin_density
    th = np.linspace(-89.9, 89.9, 3597)
    base = array_rcs(th, scan_deg=30.0)
    lam = base["wavelength"]
    lines = [f"32 by 32 patches half a wavelength apart at 10 GHz ({32 * lam / 2:.2f} m square), beam steered to 30 deg; "
             "radiator reflection 0.2, T/R module reflection 0.3 behind the phase shifters:"]
    for key, label in (("structural", "structural (the face as a metal plate)"), ("reflection", "reflection term"),
                       ("phased", "phased term")):
        i = int(np.argmax(base[key]))
        lines.append(f"  {label:40s} peak {dbsm(base[key][i]):5.1f} dBsm at {th[i]:+5.1f} deg")
    lines.append(f"  a plate of the same size: 4 pi A^2 / lambda^2 = {dbsm(base['plate_peak']):.1f} dBsm")
    wide = array_rcs(th, d_wl=0.8, scan_deg=30.0, structural=0.0)
    lines.append(f"\nCells 0.8 wavelength apart (the beam has no grating lobe until 14 deg of scan): Bragg angles of the "
                 f"echo {', '.join(f'{a:+.1f}' for a in bragg_angles(0.8, 0.0))} deg (reflection term) and "
                 f"{', '.join(f'{a:+.1f}' for a in bragg_angles(0.8, 30.0))} deg (phased term)")
    for key in ("reflection", "phased"):
        pk = _peaks(th, dbsm(wide[key]), 6.0)
        lines.append(f"  {key:10s} peaks above -6 dB of its highest: {', '.join(f'{a:+.1f}' for a, _ in pk)} deg")
    q3 = array_rcs(th, scan_deg=20.0, structural=0.0, gamma_const=0.0, bits=3)
    qc = array_rcs(th, scan_deg=20.0, structural=0.0, gamma_const=0.0, bits=None)
    side = np.ones(th.size, bool)
    for a in bragg_angles(0.5, 20.0):
        side &= np.abs(th - a) > 6
    bragg = [a for a in bragg_angles(0.5, 20.0) if abs(a - 20.0) > 1]
    i_b = int(np.argmin(np.abs(th - bragg[0])))
    lines.append(f"\nHalf a wavelength apart, the phased term has a Bragg lobe at {bragg[0]:+.1f} deg whenever the beam "
                 f"is at 20 deg ({dbsm(qc['phased'][i_b]) - dbsm(qc['phased'].max()):.1f} dB, held down only by the "
                 "elements' pattern)")
    row = []
    for sc in (10.0, 20.0, 30.0, 40.0, 50.0):
        r = array_rcs(th, scan_deg=sc, structural=0.0, gamma_const=0.0)
        b = [a for a in bragg_angles(0.5, sc) if abs(a - sc) > 1][0]
        row.append(f"{sc:.0f} deg: {b:+.0f} deg at {dbsm(r['phased'][np.argmin(np.abs(th - b))]) - dbsm(r['phased'][np.argmin(np.abs(th - sc))]):+.1f} dB")
    lines.append("  beam at " + "; ".join(row) + " against the echo at the beam: past 30 deg the Bragg lobe is the bigger")
    lines.append(f"Phase-shifter bits, phased term alone, beam at 20 deg: highest echo lobe away from the beam and its "
                 f"Bragg lobe {dbsm(qc['phased'][side].max()) - dbsm(qc['phased'].max()):.1f} dB with continuous "
                 f"phases, {dbsm(q3['phased'][side].max()) - dbsm(q3['phased'].max()):.1f} dB with 3 bits")
    tilt = 20.0
    rows = []
    rng = np.random.default_rng(5)
    keep = thin_density(32, 0.6, rng, 35.0)
    sector = np.linspace(-5.0, 5.0, 201)
    for name, kw in (("uniform", {}), ("Taylor 35 dB", {"weights": taylor(32, 35.0, 6)}),
                     (f"density-tapered, {keep.mean():.0%} kept", {"keep": keep})):
        on = array_rcs(sector, scan_deg=0.0, tilt_deg=tilt, **kw)
        off = array_rcs(sector, scan_deg=0.0, tilt_deg=tilt, structural=0.0, **kw)
        rows.append((name, float(dbsm(on["total"].max())), float(dbsm(off["total"].max()))))
    face_on = array_rcs(np.array([tilt]), scan_deg=0.0, tilt_deg=tilt)
    lines.append(f"\nTilted {tilt:.0f} deg back (an oblique installation), beam at the face's broadside; highest echo to "
                 f"a radar within 5 deg of the platform's normal (face-on it would be {dbsm(face_on['total'][0]):.1f} dBsm):")
    lines.append("  weights                  face reflects as metal   face hidden (structural mode removed)")
    for name, v_on, v_off in rows:
        lines.append(f"  {name:24s} {v_on:6.1f} dBsm              {v_off:6.1f} dBsm")
    figs = {}
    if plots:
        figs["array"] = figure_array(th, base, wide, q3, qc, tilt, keep)
    return lines, figs, {"base": base, "wide": wide, "q3": q3, "qc": qc, "tilted": rows}


def _peaks(x, y_db, within_db):
    """Local maxima within ``within_db`` of the highest."""
    top = y_db.max()
    i = np.flatnonzero((y_db[1:-1] > y_db[:-2]) & (y_db[1:-1] >= y_db[2:]) & (y_db[1:-1] > top - within_db)) + 1
    return [(float(x[j]), float(y_db[j])) for j in i]


def figure_array(th, base, wide, q3, qc, tilt, keep):
    import matplotlib.pyplot as plt

    from .core import taylor
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.3))
    for key, col in (("structural", "0.45"), ("reflection", "#1c7ed6"), ("phased", "#e03131")):
        ax[0].plot(th, dbsm(base[key]), color=col, lw=1, label=key)
    ax[0].plot(th, dbsm(base["total"]), color="k", lw=0.6, alpha=0.5, label="total")
    ax[0].set_ylim(dbsm(base["total"]).max() - 70, dbsm(base["total"]).max() + 3)
    ax[0].axvline(30, color="0.7", ls=":")
    ax[0].legend(fontsize=7.5)
    ax[0].set_title("32 x 32 at 10 GHz, beam at 30 deg: the three terms", fontsize=9, loc="left")
    for key, col in (("reflection", "#1c7ed6"), ("phased", "#e03131")):
        ax[1].plot(th, dbsm(wide[key]), color=col, lw=1, label=key)
    for a in bragg_angles(0.8, 0.0):
        ax[1].axvline(a, color="#1c7ed6", ls=":", lw=0.8)
    for a in bragg_angles(0.8, 30.0):
        ax[1].axvline(a, color="#e03131", ls=":", lw=0.8)
    top = max(dbsm(wide["reflection"]).max(), dbsm(wide["phased"]).max())
    ax[1].set_ylim(top - 60, top + 3)
    ax[1].legend(fontsize=7.5)
    ax[1].set_title("Cells 0.8 wl apart: Bragg lobes in the echo (dotted)", fontsize=9, loc="left")
    ax[2].plot(th, dbsm(qc["phased"]) - dbsm(qc["phased"]).max(), color="0.5", lw=0.9, label="continuous phases")
    ax[2].plot(th, dbsm(q3["phased"]) - dbsm(q3["phased"]).max(), color="#e03131", lw=0.9, label="3-bit phase shifters")
    ax[2].set_ylim(-60, 2)
    ax[2].legend(fontsize=7.5)
    ax[2].set_title("Phased term, beam at 20 deg: quantization lobes", fontsize=9, loc="left")
    for name, kw, col in (("uniform", {}, "#e03131"), ("Taylor 35 dB", {"weights": taylor(32, 35.0, 6)}, "#1c7ed6"),
                          (f"density-tapered, {keep.mean():.0%} kept", {"keep": keep}, "#f08c00"),
                          ("Taylor, face hidden", {"weights": taylor(32, 35.0, 6), "structural": 0.0}, "#2f9e44")):
        r = array_rcs(th, scan_deg=0.0, tilt_deg=tilt, **kw)
        ax[3].plot(th, dbsm(r["total"]), color=col, lw=0.9, label=name)
    ax[3].axvline(0, color="0.6", ls=":")
    ax[3].axvline(tilt, color="0.8", ls="--")
    ax[3].set_ylim(-40, dbsm(base["plate_peak"]) + 3)
    ax[3].legend(fontsize=7.5)
    ax[3].set_title(f"Tilted {tilt:.0f} deg: what reaches a radar on the normal (dotted)", fontsize=9, loc="left")
    for a in ax:
        a.set_xlabel("radar angle from the normal, deg")
        a.set_ylabel("RCS, dBsm" if a is not ax[2] else "dB")
    fig.tight_layout()
    return fig


def run_checkerboard(plots: bool = True):
    """Checkerboards of two reflectors: the phase window for 10 dB, two AMCs against one AMC and metal, and
    polarization-rotating cells. Returns (lines, figures, data)."""
    w10 = phase_window_deg(10.0)
    lines = [f"Two equal reflectors in a checkerboard reach 10 dB below the plate while their phases differ by "
             f"180 +- {w10:.1f} deg (20 dB: +- {phase_window_deg(20.0):.1f} deg)"]
    for a2 in (0.9, 0.7):
        lines.append(f"  amplitudes 1 and {a2}: at most {checkerboard_reduction_db(1, 0, a2, 180):.1f} dB, at 180 deg exactly")
    f = np.linspace(3e9, 20e9, 3401)
    pair = checkerboard_band(f, 7e9, 13e9, 0.5)
    single = checkerboard_band(f, 10e9, None, 0.5, metal=True)
    lines.append(f"  AMCs resonant at 7 and 13 GHz (sqrt(L/C) = eta0 / 2): 10 dB from {pair['widest'][0] / 1e9:.2f} to "
                 f"{pair['widest'][1] / 1e9:.2f} GHz ({100 * pair['fractional']:.0f} %)")
    lines.append(f"  one AMC at 10 GHz against metal: 10 dB from {single['widest'][0] / 1e9:.2f} to "
                 f"{single['widest'][1] / 1e9:.2f} GHz ({100 * single['fractional']:.0f} %), in the AMC's own band")
    for pcr in (0.8, 0.9, 0.99):
        lines.append(f"  polarization-rotating checkerboard, PCR {pcr:.0%}: {float(prrs_reduction_db(pcr)):.1f} dB")
    figs = {}
    if plots:
        figs["checkerboard"] = figure_checkerboard(f, pair, single)
    return lines, figs, {"pair": pair, "single": single, "window": w10}


def figure_checkerboard(f, pair, single):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    dphi = np.linspace(0, 360, 721)
    for a2, col in ((1.0, "#1c7ed6"), (0.9, "#f08c00"), (0.7, "#e03131")):
        ax[0].plot(dphi, checkerboard_reduction_db(1, 0, a2, dphi), color=col, label=f"amplitudes 1 and {a2}")
    ax[0].axhline(-10, color="0.5", ls=":")
    w = phase_window_deg(10.0)
    ax[0].axvspan(180 - w, 180 + w, color="#1c7ed6", alpha=0.08)
    ax[0].set_ylim(-35, 1)
    ax[0].set_xlabel("phase difference, deg")
    ax[0].set_ylabel("against a metal plate, dB")
    ax[0].legend(fontsize=7.5)
    ax[0].set_title(f"Two reflectors: 10 dB within 180 +- {w:.0f} deg", fontsize=9, loc="left")
    ax[1].plot(f / 1e9, pair["reduction_db"], color="#1c7ed6", label="AMCs at 7 and 13 GHz")
    ax[1].plot(f / 1e9, single["reduction_db"], color="#e03131", label="AMC at 10 GHz and metal")
    ax[1].axhline(-10, color="0.5", ls=":")
    ax[1].set_ylim(-40, 1)
    ax[1].set_xlabel("frequency, GHz")
    ax[1].set_ylabel("dB")
    ax[1].legend(fontsize=7.5)
    ax[1].set_title("Checkerboard of artificial magnetic conductors", fontsize=9, loc="left")
    ax2 = ax[1].twinx()
    ax2.plot(f / 1e9, np.abs(pair["phase_diff_deg"]), color="#1c7ed6", lw=0.6, ls="--", alpha=0.6)
    ax2.set_ylabel("|phase difference|, deg (dashed)")
    ax2.set_ylim(0, 360)
    pcr = np.linspace(0, 0.999, 500)
    ax[2].plot(pcr * 100, prrs_reduction_db(pcr), color="#2f9e44")
    ax[2].axhline(-10, color="0.5", ls=":")
    ax[2].axvline(90, color="0.5", ls=":")
    ax[2].set_ylim(-30, 1)
    ax[2].set_xlabel("polarization conversion ratio, %")
    ax[2].set_ylabel("dB")
    ax[2].set_title("Polarization-rotating checkerboard: 1 - PCR", fontsize=9, loc="left")
    fig.tight_layout()
    return fig


def run_range(plots: bool = True):
    """How far away a generic X-band radar detects the 32 by 32 array of :func:`run_array`, face-on and tilted, with
    the face bare or hidden, against angle. Returns (lines, figures, data)."""
    from .core import taylor
    snr = albersheim_snr_db(0.9, 1e-6, 16)
    lines = ["A generic X-band pulse radar: 10 GHz, 10 kW peak, 35 dB antenna, 1 us pulse (1 MHz), noise figure 4 dB, "
             f"losses 6 dB, 16 pulses integrated; Pd 0.9 at Pfa 1e-6 needs {snr:.1f} dB a pulse (Albersheim)",
             f"  a 1 square metre target is detected at {radar_range_m(1.0) / 1e3:.1f} km; range goes as RCS^(1/4), "
             "so every 12 dB of RCS halves it"]
    th = np.linspace(-60, 60, 1201)
    cases = [("face-on, metal face", {}),
             ("tilted 20 deg, metal face", {"tilt_deg": 20.0}),
             ("tilted 20 deg, face hidden, Taylor 35 dB", {"tilt_deg": 20.0, "structural": 0.0,
                                                          "weights": taylor(32, 35.0, 6)})]
    curves = {}
    lines.append("\nDetection range of the 32 by 32 array (beam at the face's broadside) to the radar at the "
                 "platform's normal, and the worst case within 5 deg of it:")
    sector = np.abs(th) <= 5.0
    for name, kw in cases:
        r = array_rcs(th, scan_deg=0.0, **kw)
        rng = radar_range_m(r["total"])
        curves[name] = (r["total"], rng)
        i0 = int(np.argmin(np.abs(th)))
        lines.append(f"  {name:42s} {dbsm(r['total'][i0]):6.1f} dBsm: {rng[i0] / 1e3:6.1f} km; worst in the sector "
                     f"{rng[sector].max() / 1e3:6.1f} km")
    h = horizon_m(25.0, 20.0)
    lines.append(f"\nFor scale: a ship's radar 25 m up sees an array 20 m up on another ship out to {h / 1e3:.0f} km, its "
                 "horizon. Face-on, the horizon sets the range; tilted, the radar has to close to "
                 f"{curves[cases[1][0]][1][sector].max() / h:.0%} of it at worst, "
                 f"{curves[cases[1][0]][1][np.argmin(np.abs(th))] / h:.0%} on the normal")
    figs = {}
    if plots:
        figs["range"] = figure_range(th, curves, h)
    return lines, figs, {"theta": th, "curves": curves, "horizon_m": h, "snr_db": snr}


def figure_range(th, curves, h):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
    for (name, (sig, rng)), col in zip(curves.items(), ("#e03131", "#f08c00", "#1c7ed6")):
        ax[0].plot(th, dbsm(sig), color=col, lw=0.9, label=name)
        ax[1].plot(th, rng / 1e3, color=col, lw=0.9, label=name)
    ax[1].axhline(h / 1e3, color="0.5", ls="--", lw=0.8, label="horizon: radar 25 m up, array 20 m up")
    ax[0].set_ylabel("RCS, dBsm")
    ax[0].set_ylim(-50, 35)
    ax[1].set_ylabel("detection range, km (Pd 0.9, Pfa 1e-6)")
    ax[1].set_yscale("log")
    ax[1].set_ylim(1, 1000)
    for a in ax:
        a.set_xlabel("radar angle from the platform's normal, deg")
        a.legend(fontsize=7.5)
    ax[0].set_title("The 32 x 32 array's echo at 10 GHz", fontsize=9, loc="left")
    ax[1].set_title("How far away a generic X-band radar detects it", fontsize=9, loc="left")
    fig.tight_layout()
    return fig


def command(args) -> None:
    """``ew-toolbox antenna-rcs --part load | array | checkerboard | range``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    run = {"load": run_load, "array": run_array, "checkerboard": run_checkerboard, "range": run_range}[args.part]
    lines, figs, _ = run()
    print("\n".join(lines))
    out = args.out or f"antenna_rcs_{args.part}.png"
    figs[args.part].savefig(out, dpi=130, bbox_inches="tight")
    plt.close(figs[args.part])
    print(f"\nwrote {out}")
