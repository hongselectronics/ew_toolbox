"""Interference stripes in satellite radar images, what it takes to make them, and where they come from.

**Why a small emitter blinds a radar satellite.** The satellite's own echo comes back from hundreds of
kilometres over a two-way path, ``1 / R^4``, and is lifted by pulse compression and by adding a few hundred
pulses in phase. A ground emitter in its band arrives one way, ``1 / R^2``, and those gains do nothing for it,
because it is not matched to the satellite's chirp or Doppler history. :func:`blanking_erp_w` gives the
effective radiated power toward the satellite that matches the echo of one image cell: about 70 W in the main
beam for the C-band defaults here, a few kilowatts in its near sidelobes. A search radar of 100 kW peak and
35 dBi puts megawatts toward the satellite even through its own elevation sidelobes, so it whites out tens of
kilometres of image without anyone meaning it to.

**Why it is a stripe.** A noise-like signal is not focused by the processor: in range it spreads over every
cell of each pulse's receive window; in azimuth over one synthetic aperture. So the interference fills the
image across the whole swath, over the along-track stretch where the satellite's antenna hears it, set by its
azimuth pattern (main lobe and sidelobes) and by how the emitter's own power toward the satellite changes:

* a **noise jammer** tracking the satellite gives one smooth band, with the antenna pattern's nulls as faint
  ripples;
* a **scanning pulsed radar** gives bright bursts once per rotation, when its beam sweeps past the satellite,
  over a dimmer band from its sidelobes; each of its pulses lands at a random place in the receive window and
  smears over ``(tau_sar + tau_radar) c / 2`` of range, so the bands are streaky.

**Where the emitter is.** The middle of the stripe along the track is where the emitter is broadside to the
satellite (zero Doppler, for a strip-map image): it fixes the emitter's along-track coordinate, but not where
it is across the swath. A second pass on another heading (ascending against descending) gives a second line;
they cross at the emitter. Near-polar orbits fly both ways at nearly the same heading, so the lines cross at
a shallow angle (about 31 degrees at 58 N) and the error ellipse is long along the stripes. :func:`locate`
solves for any number of passes with that covariance.

The model is notional: a C-band satellite with dimensions like the published ones of current C-band SAR
missions, flat earth within the scene, strip-map imaging (wide-swath burst modes steer the beam and break the
stripe into bursts), interference treated as noise of the right power after processing, and invented sites.

References: A. Monti-Guarnieri, D. Giudici, A. Recchia, "Identification of C-band radio frequency interferences
from Sentinel-1 data", Remote Sensing 9(11), 1183, 2017; F. J. Meyer, J. B. Nicoll, A. P. Doulgeris, "Correction
and characterization of radio frequency interference signatures in L-band synthetic aperture radar data", IEEE
Trans. Geosci. Remote Sens. 51(10), 4961-4972, 2013; D. C. Schleher, "Electronic Warfare in the Information Age",
Artech House, 1999 (the jamming budget).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .model import C, jamming_to_signal_db


@dataclass
class Satellite:
    """A notional C-band strip-map radar satellite."""

    wavelength_m: float = 0.0555
    peak_power_w: float = 4400.0
    antenna_az_m: float = 12.3
    antenna_el_m: float = 0.82
    efficiency: float = 0.7
    altitude_m: float = 700e3
    look_deg: float = 33.0             # off nadir at mid swath
    ground_speed_ms: float = 6900.0
    bandwidth_hz: float = 50e6
    pulse_s: float = 50e-6
    prf_hz: float = 1700.0
    swath_m: float = 80e3
    sigma0_db: float = -12.0           # ground the stripes are judged against
    nesz_db: float = -22.0             # thermal noise floor of the image

    @property
    def gain_db(self) -> float:
        a = self.antenna_az_m * self.antenna_el_m
        return float(10 * np.log10(4 * np.pi * a * self.efficiency / self.wavelength_m ** 2))

    @property
    def range_m(self) -> float:
        return self.altitude_m / np.cos(np.radians(self.look_deg))

    @property
    def incidence_rad(self) -> float:
        return float(np.radians(self.look_deg))          # flat earth

    @property
    def footprint_m(self) -> float:
        """Along-track length of the azimuth beam on the ground, ``lambda R / L``: one synthetic aperture."""
        return self.wavelength_m * self.range_m / self.antenna_az_m

    @property
    def pulses_per_aperture(self) -> int:
        return int(round(self.prf_hz * self.footprint_m / self.ground_speed_ms))

    @property
    def cell_m2(self) -> float:
        """One resolution cell on the ground: ``L / 2`` along track by ``c / 2B sin(theta)`` across."""
        return self.antenna_az_m / 2 * C / (2 * self.bandwidth_hz * np.sin(self.incidence_rad))

    @property
    def window_s(self) -> float:
        """Receive window per pulse: the swath's spread of slant range, plus one pulse."""
        return 2 * self.swath_m * np.sin(self.incidence_rad) / C + self.pulse_s

    def near_m(self) -> float:
        """Ground range from nadir to the swath's near edge."""
        return self.altitude_m * np.tan(self.incidence_rad) - self.swath_m / 2

    def js_db(self, erp_w: float, bandwidth_hz: float | None = None) -> float:
        """Jamming-to-signal in one image cell for ``erp_w`` toward the satellite in its main beam, noise across
        ``bandwidth_hz`` (default the satellite's own band)."""
        ratio = 1.0 if bandwidth_hz is None else min(1.0, self.bandwidth_hz / bandwidth_hz)
        return jamming_to_signal_db(erp_w, self.range_m, self.peak_power_w, self.gain_db, self.sigma0_db,
                                    self.cell_m2, self.bandwidth_hz * self.pulse_s, self.pulses_per_aperture, ratio)

    def pattern_az(self, offset_m):
        """Azimuth receive pattern (power) at ``offset_m`` along the track from beam centre: ``sinc^2``."""
        return np.sinc(self.antenna_az_m * np.asarray(offset_m, float) / (self.wavelength_m * self.range_m)) ** 2

    def pattern_el(self, ground_m):
        """Elevation receive pattern (power) at ground range ``ground_m`` from nadir, relative to mid swath."""
        look = np.arctan2(np.asarray(ground_m, float), self.altitude_m)
        return np.sinc(self.antenna_el_m * np.sin(look - self.incidence_rad) / self.wavelength_m) ** 2


@dataclass
class Emitter:
    """A ground emitter in the satellite's band.

    ``kind`` "noise": a noise jammer of ``erp_w`` toward the satellite over ``bandwidth_hz``.
    ``kind`` "radar": a pulsed radar whose beam rotates every ``rotation_s``; ``erp_w`` toward the satellite when
    the beam sweeps past it, ``sidelobe_db`` below that the rest of the turn; pulses ``pulse_s`` long every
    ``pri_s``.
    """

    kind: str = "noise"
    erp_w: float = 1e4
    bandwidth_hz: float = 60e6
    rotation_s: float = 4.0
    beam_deg: float = 2.0
    sidelobe_db: float = -20.0
    pulse_s: float = 20e-6
    pri_s: float = 1e-3

    def erp_toward(self, t_s):
        """Effective radiated power toward the satellite at times ``t_s``."""
        t = np.asarray(t_s, float)
        if self.kind == "noise":
            return np.full(t.shape, self.erp_w)
        ang = (360.0 * t / self.rotation_s) % 360.0
        off = np.minimum(ang, 360.0 - ang)                     # degrees between the beam and the satellite
        main = np.exp(-4 * np.log(2) * (off / self.beam_deg) ** 2)
        return self.erp_w * np.maximum(main, 10 ** (self.sidelobe_db / 10))


@dataclass
class Image:
    """One pass's image: along-track ``a_m``, across-track ``r_m`` (from the near edge), power relative to the
    reference ground in dB, and the interference alone (J/S per cell, dB)."""

    a_m: np.ndarray
    r_m: np.ndarray
    power_db: np.ndarray
    js_db: np.ndarray
    emitter_a_m: float
    emitter_r_m: float


def _texture(shape, rng, corr_px: float = 6.0, sd_db: float = 3.0):
    """A smooth random field of reflectivity in dB: fields, forest, towns."""
    f1 = np.fft.fftfreq(shape[0])[:, None]
    f2 = np.fft.rfftfreq(shape[1])[None, :]
    filt = np.exp(-(f1 ** 2 + f2 ** 2) * (np.pi * corr_px) ** 2 / 2)
    z = np.fft.irfft2(np.fft.rfft2(rng.standard_normal(shape)) * filt, s=shape)
    return sd_db * z / z.std()


def image(sat: Satellite, emitter: Emitter, emitter_a_m: float, emitter_r_m: float, length_m: float = 160e3,
          pixel_m: float = 100.0, looks: int = 16, seed: int = 0, phase_s: float | None = None) -> Image:
    """The image of one pass with the emitter at along-track ``emitter_a_m`` and ``emitter_r_m`` across the swath
    from its near edge (outside 0 .. swath it is heard through the elevation pattern's sidelobes).

    Every pulse of the pass is followed: the emitter's power toward the satellite at that moment, through the
    satellite's azimuth and elevation patterns, as noise across the whole receive window (noise jammer) or as
    radar pulses landing at random in it (radar), then spread over one synthetic aperture along the track.
    """
    rng = np.random.default_rng(seed)
    na, nr = int(round(length_m / pixel_m)), int(round(sat.swath_m / pixel_m))
    a = (np.arange(na) + 0.5) * pixel_m
    r = (np.arange(nr) + 0.5) * pixel_m
    # per pulse: where the beam centre is, and what reaches the receiver
    npulse = int(length_m / sat.ground_speed_ms * sat.prf_hz)
    t = np.arange(npulse) / sat.prf_hz
    beam_a = t * sat.ground_speed_ms
    t0 = rng.uniform(0, emitter.rotation_s) if phase_s is None else phase_s
    js_main = 10 ** (sat.js_db(1.0, emitter.bandwidth_hz if emitter.kind == "noise" else None) / 10)   # per watt
    g = sat.pattern_az(emitter_a_m - beam_a) * sat.pattern_el(sat.near_m() + emitter_r_m)
    w = js_main * emitter.erp_toward(t + t0) * g                  # J/S if it filled the whole aperture
    row = np.minimum((beam_a / pixel_m).astype(int), na - 1)
    js_line = np.zeros((na, nr))
    if emitter.kind == "noise":
        np.add.at(js_line, row, w[:, None] * np.ones(nr))
    else:
        # each radar pulse in a receive window: its in-band energy spread over (tau_sar + tau_e) of range
        k = rng.poisson(sat.window_s / emitter.pri_s, npulse).astype(np.intp)   # repeat counts: intp on 32-bit too
        idx = np.repeat(np.arange(npulse), k)
        seg_s = sat.pulse_s + emitter.pulse_s
        seg_px = max(1, int(round(seg_s * C / 2 / np.sin(sat.incidence_rad) / pixel_m)))
        start = rng.integers(-seg_px, nr, idx.size)
        # as noise over its smeared length it has tau_e / (tau_sar + tau_e) of a continuous emitter's density
        amp = w[idx] * emitter.pulse_s / seg_s
        diff = np.zeros((na, nr + 1))
        s0 = np.clip(start, 0, nr)
        s1 = np.clip(start + seg_px, 0, nr)
        np.add.at(diff, (row[idx], s0), amp)
        np.add.at(diff, (row[idx], s1), -amp)
        js_line = np.cumsum(diff, axis=1)[:, :nr]
    per_row = np.bincount(row, minlength=na).astype(float)
    js_line /= np.maximum(per_row, 1.0)[:, None]               # mean over the pulses of each row
    # azimuth processing spreads each pulse over one synthetic aperture
    ap = max(1, int(round(sat.footprint_m / pixel_m))) | 1       # odd, so the spread is centred
    kern = np.ones(ap) / ap
    js = np.apply_along_axis(lambda c: np.convolve(c, kern, mode="same"), 0, js_line)
    ground = 10 ** (_texture((na, nr), rng) / 10)
    clutter = ground * rng.gamma(looks, 1.0 / looks, (na, nr))
    noise = 10 ** (sat.nesz_db - sat.sigma0_db) / 10 * rng.gamma(looks, 1.0 / looks, (na, nr))
    total = clutter + noise + js * rng.gamma(looks, 1.0 / looks, (na, nr))
    with np.errstate(divide="ignore"):
        return Image(a, r, 10 * np.log10(total), 10 * np.log10(np.maximum(js, 1e-30)), float(emitter_a_m),
                     float(emitter_r_m))


def stripe_profile(img: Image):
    """Excess brightness of each along-track row over the scene's typical row (linear, median across range)."""
    p = 10 ** (img.power_db / 10)
    row = np.median(p, axis=1)
    return np.maximum(row / np.median(row) - 1.0, 0.0)


def _rolling_low(x, n: int, q: float = 20.0):
    """Rolling ``q``-th percentile over ``n`` samples: keeps what is there throughout the window."""
    n = max(1, int(n)) | 1
    pad = np.pad(x, n // 2, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, n)
    return np.percentile(win, q, axis=1)


def stripe_centre(img: Image, sat: Satellite) -> float:
    """Along-track position of the emitter from the stripe.

    The row excess is put through a rolling low percentile two synthetic apertures long, which keeps the steady
    band (centred where the emitter is broadside) and drops a scanning radar's bursts (one aperture long, and
    placed wherever its beam happened to meet the satellite); then its centroid where it is above a quarter of
    its peak, over the run of rows around the peak.
    """
    ex = stripe_profile(img)
    px = img.a_m[1] - img.a_m[0]
    sm = _rolling_low(ex, round(2 * sat.footprint_m / px))
    pk = int(np.argmax(sm))
    keep = sm >= 0.25 * sm[pk]
    lo, hi = pk, pk
    while lo > 0 and keep[lo - 1]:
        lo -= 1
    while hi < len(sm) - 1 and keep[hi + 1]:
        hi += 1
    sel = slice(lo, hi + 1)
    return float(np.sum(img.a_m[sel] * sm[sel]) / np.sum(sm[sel]))


def blanking_erp_w(sat: Satellite, js_db: float = 0.0, offset_m: float = 0.0) -> float:
    """ERP toward the satellite that makes the interference ``js_db`` above the echo of one cell, for an emitter
    ``offset_m`` along the track from the beam centre (0: main beam)."""
    per_watt = 10 ** (sat.js_db(1.0) / 10) * sat.pattern_az(offset_m)
    return float(10 ** (js_db / 10) / per_watt)


def track_heading_deg(lat_deg: float, ascending: bool, inclination_deg: float = 98.18) -> float:
    """Heading (degrees from north) of a circular orbit's ground track at ``lat_deg``, ignoring the Earth's turn."""
    s = np.cos(np.radians(inclination_deg)) / np.cos(np.radians(lat_deg))
    psi = np.degrees(np.arcsin(np.clip(s, -1, 1)))
    return float(psi % 360.0 if ascending else (180.0 - psi) % 360.0)


@dataclass
class Pass:
    """Where a pass's image lies: its heading and the ground position (east, north, metres) of the corner
    ``a = 0, r = 0``; the radar looks to the right of the track."""

    heading_deg: float
    origin_m: tuple

    @property
    def along(self) -> np.ndarray:
        h = np.radians(self.heading_deg)
        return np.array([np.sin(h), np.cos(h)])

    @property
    def across(self) -> np.ndarray:
        h = np.radians(self.heading_deg)
        return np.array([np.cos(h), -np.sin(h)])

    def to_ground(self, a_m, r_m) -> np.ndarray:
        return np.asarray(self.origin_m) + np.multiply.outer(a_m, self.along) + np.multiply.outer(r_m, self.across)

    def to_image(self, en_m) -> tuple[float, float]:
        d = np.asarray(en_m, float) - np.asarray(self.origin_m)
        return float(d @ self.along), float(d @ self.across)


def locate(passes, centres_m, sigma_m: float):
    """Least-squares emitter position from each pass's stripe centre: ``along_i . (p - origin_i) = a_i``.
    Returns ``(position (east, north), covariance)``; two passes give the crossing, more refine it."""
    a = np.array([p.along for p in passes])
    b = np.array([c + p.along @ np.asarray(p.origin_m) for p, c in zip(passes, centres_m)])
    pos, *_ = np.linalg.lstsq(a, b, rcond=None)
    cov = sigma_m ** 2 * np.linalg.inv(a.T @ a)
    return pos, cov


def ellipse(cov, k: float = 2.0, n: int = 100) -> np.ndarray:
    """Points of the ``k``-sigma error ellipse of a 2x2 covariance, around zero."""
    val, vec = np.linalg.eigh(cov)
    th = np.linspace(0, 2 * np.pi, n)
    return (vec @ (k * np.sqrt(np.maximum(val, 0))[:, None] * np.vstack([np.cos(th), np.sin(th)]))).T


@dataclass
class Scenario:
    """Two passes, ascending and descending, over one emitter at the ground origin."""

    sat: Satellite = field(default_factory=Satellite)
    emitter: Emitter = field(default_factory=Emitter)
    lat_deg: float = 58.0
    length_m: float = 160e3
    images: list = field(default_factory=list)
    passes: list = field(default_factory=list)
    centres: list = field(default_factory=list)
    estimate: np.ndarray | None = None
    cov: np.ndarray | None = None
    sigma_m: float = 0.0


RADAR = dict(kind="radar", erp_w=1e7)     # 100 kW, 35 dBi, with the satellite 15 dB down its elevation pattern


def centre_sigma_m(sat: Satellite, emitter: Emitter) -> float:
    """Typical error of :func:`stripe_centre`, from 24 random draws each (``tests/test_sar_rfi.py``).

    Noise jammer: grows as its stripe dims, about ``0.0146 L_ap 10^((10 - J/S) / 12)`` with ``J/S`` in its main
    beam and ``L_ap`` one aperture (55 m at 10 dB here: 9 m at 21 dB, 390 m at 1 dB measured). Scanning radar:
    about a fifth of an aperture, because a burst that lands near broadside merges with the steady band and pulls
    the centre toward it.
    """
    if emitter.kind == "radar":
        return 0.18 * sat.footprint_m
    js = sat.js_db(emitter.erp_w, emitter.bandwidth_hz)
    return float(max(0.0146 * sat.footprint_m * 10 ** ((10.0 - js) / 12.0), 5.0))


def run(sat: Satellite | None = None, emitter: Emitter | None = None, lat_deg: float = 58.0,
        length_m: float = 160e3, sigma_m: float | None = None, passes_each: int = 1, seed: int = 0) -> Scenario:
    """Image an emitter at the origin from ascending and descending passes (``passes_each`` of each, as repeat
    passes on different days would give), find each stripe's centre and locate it. The emitter sits at a random
    place in each swath, and a scanning radar's beam at a random point of its turn. ``sigma_m`` is the
    stripe-centre error used for the ellipse (None: :func:`centre_sigma_m`)."""
    sat = sat or Satellite()
    em = emitter or Emitter()
    rng = np.random.default_rng(seed)
    sc = Scenario(sat, em, lat_deg, length_m)
    for asc in (True, False) * int(passes_each):
        hd = track_heading_deg(lat_deg, asc)
        ea = rng.uniform(0.3, 0.7) * length_m
        er = rng.uniform(0.15, 0.85) * sat.swath_m
        u = np.array([np.sin(np.radians(hd)), np.cos(np.radians(hd))])
        v = np.array([np.cos(np.radians(hd)), -np.sin(np.radians(hd))])
        ps = Pass(hd, tuple(-ea * u - er * v))
        img = image(sat, em, ea, er, length_m, seed=int(rng.integers(1 << 30)))
        sc.passes.append(ps)
        sc.images.append(img)
        sc.centres.append(stripe_centre(img, sat))
    sc.sigma_m = centre_sigma_m(sat, em) if sigma_m is None else sigma_m
    sc.estimate, sc.cov = locate(sc.passes, sc.centres, sc.sigma_m)
    return sc


def summary_lines(sc: Scenario) -> list[str]:
    sat, em = sc.sat, sc.emitter
    out = [f"C-band satellite: {sat.wavelength_m * 100:.2f} cm, antenna {sat.antenna_az_m:g} x {sat.antenna_el_m:g} m "
           f"({sat.gain_db:.1f} dBi), {sat.range_m / 1e3:.0f} km slant range, {sat.bandwidth_hz / 1e6:g} MHz, "
           f"{sat.pulses_per_aperture} pulses per {sat.footprint_m / 1e3:.2f} km aperture",
           f"  ERP toward it that matches the echo of one cell (sigma0 {sat.sigma0_db:g} dB): "
           f"{blanking_erp_w(sat):.0f} W in the main beam, "
           f"{blanking_erp_w(sat, offset_m=2.5 * sat.footprint_m) / 1e3:.1f} kW in the second sidelobe, "
           f"{blanking_erp_w(sat, offset_m=10.5 * sat.footprint_m) / 1e3:.0f} kW ten apertures off"]
    if em.kind == "noise":
        out.append(f"  noise jammer, {em.erp_w:g} W toward the satellite: J/S {sat.js_db(em.erp_w, em.bandwidth_hz):.1f} "
                   "dB in the main beam")
    else:
        out.append(f"  scanning radar, {em.erp_w:g} W toward the satellite as its beam passes, {em.sidelobe_db:g} dB the "
                   f"rest of each {em.rotation_s:g} s turn; {em.pulse_s * 1e6:g} us pulses every {em.pri_s * 1e3:g} ms")
    for i, (ps, img, c) in enumerate(zip(sc.passes, sc.images, sc.centres)):
        bright = np.mean(img.js_db > 0) * 100
        out.append(f"  pass {i + 1} ({'ascending' if i % 2 == 0 else 'descending'}, heading {ps.heading_deg:.1f} deg): "
                   f"{bright:.0f} % of the image under the interference, stripe centre {c / 1e3:.2f} km along the "
                   f"track (true {img.emitter_a_m / 1e3:.2f})")
    cross = abs(((sc.passes[0].heading_deg - sc.passes[1].heading_deg + 180) % 360) - 180)
    cross = min(cross, 180 - cross)
    ax = np.sqrt(np.linalg.eigvalsh(sc.cov))
    out.append(f"  stripes cross at {cross:.0f} deg; {len(sc.passes)} passes; located {np.hypot(*sc.estimate) / 1e3:.2f} km from the emitter; "
               f"1-sigma ellipse {ax[1] / 1e3:.2f} x {ax[0] / 1e3:.2f} km for {sc.sigma_m:.0f} m per stripe")
    return out


def plot(sc: Scenario, title: str = ""):
    """The two images and where their stripes put the emitter."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(15, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25])
    for i, (img, ps) in enumerate(zip(sc.images[:2], sc.passes[:2])):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(img.power_db, cmap="gray", vmin=-12, vmax=12, origin="lower", aspect="auto",
                  extent=[0, img.r_m[-1] / 1e3, 0, img.a_m[-1] / 1e3], interpolation="nearest")
        for x0, x1 in ((0, 0.06), (0.94, 1.0)):                # ticks at the edges, clear of the stripe itself
            ax.axhline(sc.centres[i] / 1e3, x0, x1, color="#d4462f", lw=2)
        ax.plot(img.emitter_r_m / 1e3, img.emitter_a_m / 1e3, "x", color="#ffbf00", ms=9, mew=2)
        ax.set_xlabel("across track, km")
        ax.set_ylabel("along track, km")
        ax.set_title(f"{'ascending' if i == 0 else 'descending'} pass, heading {ps.heading_deg:.0f} deg", fontsize=10)
    ax = fig.add_subplot(gs[0, 2])
    for k, (ps, img, c) in enumerate(zip(sc.passes, sc.images, sc.centres)):
        col = ("#1f5f8b", "#3c7a3c")[k % 2]
        if k < 2:
            corners = ps.to_ground(np.array([0, img.a_m[-1], img.a_m[-1], 0, 0]),
                                   np.array([0, 0, img.r_m[-1], img.r_m[-1], 0]))
            ax.plot(corners[:, 0] / 1e3, corners[:, 1] / 1e3, color=col, lw=1)
        line = ps.to_ground(np.array([c, c]), np.array([-40e3, img.r_m[-1] + 40e3]))
        ax.plot(line[:, 0] / 1e3, line[:, 1] / 1e3, color=col, lw=1.6 if len(sc.passes) <= 2 else 0.7)
        for s in ((-1, 1) if len(sc.passes) <= 2 else ()):
            band = ps.to_ground(np.array([c + s * sc.sigma_m] * 2), np.array([-40e3, img.r_m[-1] + 40e3]))
            ax.plot(band[:, 0] / 1e3, band[:, 1] / 1e3, color=col, lw=0.6, ls=":")
    e = ellipse(sc.cov) + sc.estimate
    ax.fill(e[:, 0] / 1e3, e[:, 1] / 1e3, color="#d4462f", alpha=0.25, lw=0)
    ax.plot(*(sc.estimate / 1e3), "o", color="#d4462f", ms=5, label="located (2-sigma ellipse)")
    ax.plot(0, 0, "x", color="#c08a00", ms=10, mew=2, label="emitter")
    # a close-up of the ellipse
    span = max(2.5 * np.sqrt(np.linalg.eigvalsh(sc.cov)[1]), 1.5 * np.hypot(*sc.estimate), 300.0) / 1e3
    ins = ax.inset_axes([0.03, 0.05, 0.34, 0.34])
    ins.fill(e[:, 0] / 1e3, e[:, 1] / 1e3, color="#d4462f", alpha=0.25, lw=0)
    ins.plot(*(sc.estimate / 1e3), "o", color="#d4462f", ms=4)
    ins.plot(0, 0, "x", color="#c08a00", ms=8, mew=2)
    for k, (ps, img, c) in enumerate(zip(sc.passes, sc.images, sc.centres)):
        line = ps.to_ground(np.array([c, c]), np.array([-40e3, img.r_m[-1] + 40e3]))
        ins.plot(line[:, 0] / 1e3, line[:, 1] / 1e3, color=("#1f5f8b", "#3c7a3c")[k % 2], lw=0.7)
    ins.set_xlim(-span, span)
    ins.set_ylim(-span, span)
    ins.set_aspect("equal")
    ins.tick_params(labelsize=7)
    ins.set_title(f"close-up, {2 * span:.1f} km across", fontsize=7)
    ax.set_aspect("equal")
    ax.set_xlim(-60, 60)
    ax.set_ylim(-45, 45)
    ax.set_xlabel("east, km")
    ax.set_ylabel("north, km")
    ax.set_title(f"stripe centres from {len(sc.passes)} passes (first two swaths outlined)", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
