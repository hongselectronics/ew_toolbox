"""Ships at sea in a SAR image: along-track interferometry, azimuth-ambiguity ghosts, and refocusing.

Three things go wrong with a ship in a SAR image, and each has a fix that works on the image or on
a second channel. All three are simulated here from echoes (:func:`.model.echoes`) and imaged by
backprojection (:func:`.model.backproject`), so nothing is drawn by hand.

**A moving ship is drawn off its wake.** A range rate ``v_r`` moves the moment the ship's Doppler
passes through zero, and the ship is drawn ``R v_r / V`` along the track from where it is
(:func:`.model.azimuth_shift_m`). With a second receive antenna a baseline ``B`` behind the first,
the aft channel sees the same scene ``B / 2V`` later (one antenna transmits, both receive, so the
effective phase centres are ``B / 2`` apart). Still sea gives the same image twice; a ship with
range rate ``v_r`` turns by ``phi = 2 pi B v_r / (lambda V)`` between them. That is along-track
interferometry (ATI): :func:`ati` measures ``phi`` in the interferogram ``z1 z2*``, turns it into
``v_r``, and moves the ship back by ``R v_r / V``. The sea moves too (orbital motion of the waves,
currents), which spreads its phase and sets the slowest ship that stands out, the minimum detectable
velocity; and ``phi`` wraps at the blind speed ``lambda V / B``.

To find ships in the interferogram, :func:`simp` computes the SIMP metric of Gao, Wang and Lai
(2015): with ``xi`` the multilook interferogram's magnitude normalized by the scene's mean channel
powers, ``psi`` its phase and ``theta`` the sea's own phase over the scene,
``zeta = xi (1 - cos(psi - theta))``. Bright, fast-moving things score high; still or weak ones do not.

**A bright ship throws ghosts.** The radar samples the Doppler history at its pulse rate (PRF),
and the antenna does not cut off sharply, so echoes from its sidelobes alias. Each bright target
shows faint copies ``lambda R PRF / 2V`` along the track either side, the azimuth ambiguities, at a
level near the azimuth-ambiguity-to-signal ratio :func:`aasr_db`. A ghost looks like a ship. But
its echoes came from a different part of the beam: their range history does not match the pixel
it is drawn in, so its range position drifts from one sub-aperture look to the next, by about
``Delta x L_look / R`` for a ghost ``Delta x`` along the track and looks ``L_look`` apart.
:func:`discriminate` measures that drift and how much aligning the looks sharpens the range
profile (the drop in Renyi entropy), the image-domain idea of Kang, Lee and Han (2026). A real
ship does not drift.

**A ship moving along the track is smeared.** The along-track speed changes the rate at which its
Doppler sweeps, so the image built for still ground leaves a quadratic phase error across the
aperture and the ship blurs along the track. :func:`refocus` backprojects again for a range of
along-track speeds, following each pixel along the track it would have had, and keeps the one whose
image has the lowest entropy. With the range rate from ATI, that gives the ship's speed and heading.

The pass is the generic C-band satellite of the radar-image scene: 5.55 cm wavelength, 600 km
altitude, 7.5 km/s, a 10 m antenna. The ships and sea are invented.

References
----------
* G. Gao, X. Wang and T. Lai, "Detection of moving ships based on a combination of magnitude and
  phase in along-track interferometric SAR - Part I: SIMP metric and its performance", IEEE Trans.
  Geosci. Remote Sens., vol. 53, no. 7, 2015, doi:10.1109/TGRS.2014.2379352.
* M.-S. Kang, S.-J. Lee and S. Han, "Image-domain discrimination of real ship targets and
  azimuth-ambiguity ghosts in maritime SAR images", IEEE Access, vol. 14, 2026,
  doi:10.1109/ACCESS.2026.3703874.
* R. Romeiser and D. R. Thompson, "Numerical study on the along-track interferometric radar imaging
  mechanism of oceanic surface currents", IEEE Trans. Geosci. Remote Sens., 2000 (ATI phase).
* J. C. Curlander and R. N. McDonough, *Synthetic Aperture Radar: Systems and Signal Processing*,
  Wiley, 1991 (azimuth ambiguities).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_trapezoid = getattr(np, "trapezoid", None) or np.trapz       # NumPy 2 renamed trapz; 1.24 has only the old name

from . import model

C = model.C
KNOT = 0.514444


@dataclass
class Pass:
    """A straight pass along x at ``altitude_m``, looking at ground range ``ground_range_m`` (along +y)."""

    wavelength_m: float = 0.0555
    altitude_m: float = 600e3
    speed_ms: float = 7500.0
    antenna_m: float = 10.0
    ground_range_m: float = 450e3
    bandwidth_hz: float = 50e6
    prf_factor: float = 1.25          # PRF as a multiple of the antenna's Doppler bandwidth 2V/D

    @property
    def slant_m(self) -> float:
        return float(np.hypot(self.ground_range_m, self.altitude_m))

    @property
    def incidence_rad(self) -> float:
        """Angle of incidence at the scene (flat Earth), from vertical."""
        return float(np.arctan2(self.ground_range_m, self.altitude_m))

    @property
    def prf_hz(self) -> float:
        return self.prf_factor * 2 * self.speed_ms / self.antenna_m

    @property
    def beam_rad(self) -> float:
        """Processed beam width: ``lambda / D``, out to the first null of the one-way pattern either side
        (the Doppler band ``2V / D``)."""
        return self.wavelength_m / self.antenna_m

    @property
    def ground_resolution_m(self) -> float:
        return model.range_resolution(self.bandwidth_hz) / np.sin(self.incidence_rad)

    def positions(self, centre_x: float, length_m: float, spacing_m: float | None = None):
        """Pulse positions and times for ``length_m`` of track centred on ``centre_x``."""
        dx = self.speed_ms / self.prf_hz if spacing_m is None else spacing_m
        n = int(np.ceil(length_m / dx)) | 1
        x = centre_x + (np.arange(n) - n // 2) * dx
        pos = np.c_[x, np.zeros(n), np.full(n, self.altitude_m)]
        return pos, (x - centre_x) / self.speed_ms

    def range_rate(self, velocity) -> float:
        """Range rate (m/s, positive opening) of something moving with ground ``velocity`` (vx, vy), at mid-aperture."""
        return float(velocity[1]) * self.ground_range_m / self.slant_m

    def ati_phase(self, range_rate_ms, baseline_m: float):
        """Interferometric phase of a scatterer with that range rate: ``2 pi B v_r / (lambda V)``."""
        return 2 * np.pi * baseline_m * np.asarray(range_rate_ms, float) / (self.wavelength_m * self.speed_ms)

    def blind_speed_ms(self, baseline_m: float) -> float:
        """Range rate at which the ATI phase wraps to zero again: ``lambda V / B``."""
        return self.wavelength_m * self.speed_ms / baseline_m

    def ghost_offset_m(self) -> float:
        """Along-track distance from a target to its first azimuth ambiguities: ``lambda R PRF / 2V``."""
        return self.wavelength_m * self.slant_m * self.prf_hz / (2 * self.speed_ms)


def aasr_db(prf_hz: float, speed_ms: float, antenna_m: float, processed_hz: float | None = None, orders: int = 5,
            samples: int = 4001) -> float:
    """Azimuth-ambiguity-to-signal ratio (dB) of a uniform antenna ``antenna_m`` long.

    ``sum over k != 0 of the integral of G2(f + k PRF), over the integral of G2(f)``, both over the
    processed Doppler band (default the PRF), where ``G2(f) = sinc^4(D f / 2V)`` is the two-way power
    pattern mapped to Doppler (Curlander and McDonough, ch. 6).
    """
    band = prf_hz if processed_hz is None else processed_hz
    f = np.linspace(-band / 2, band / 2, samples)

    def g2(ff):
        return np.sinc(antenna_m * ff / (2 * speed_ms)) ** 4

    signal = _trapezoid(g2(f), f)
    amb = sum(_trapezoid(g2(f + k * prf_hz), f) for k in range(-orders, orders + 1) if k)
    return float(10 * np.log10(amb / signal))


# ------------------------------------------------------------------------------------------------ scenes
@dataclass
class Scene:
    """Point scatterers: positions (n, 3) m, complex amplitudes (n,), velocities (n, 3) m/s."""

    points: np.ndarray
    amplitudes: np.ndarray
    velocities: np.ndarray
    labels: dict = field(default_factory=dict)

    def __add__(self, other: "Scene") -> "Scene":
        n = len(self.points)
        labels = dict(self.labels)
        labels.update({k: (a + n, b + n) for k, (a, b) in other.labels.items()})
        return Scene(np.vstack([self.points, other.points]), np.concatenate([self.amplitudes, other.amplitudes]),
                     np.vstack([self.velocities, other.velocities]), labels)


def ship(centre, length_m: float = 120.0, beam_m: float = 18.0, heading_deg: float = 60.0, speed_ms: float = 0.0,
         seed: int = 1, brightness: float = 30.0, name: str = "ship") -> Scene:
    """A ship of bright point scatterers: hull edges, a superstructure and masts, heading measured from +x."""
    rng = np.random.default_rng(seed)
    u = np.linspace(-0.5, 0.5, 11) * length_m
    hull = np.r_[np.c_[u, np.full_like(u, beam_m / 2)], np.c_[u, np.full_like(u, -beam_m / 2)]]
    deck = np.c_[rng.uniform(-0.35, 0.35, 10) * length_m, rng.uniform(-0.3, 0.3, 10) * beam_m]
    bridge = np.array([[-0.25 * length_m, 0.0], [-0.22 * length_m, 2.0], [0.15 * length_m, 0.0]])
    xy = np.vstack([hull, deck, bridge])
    amp = np.r_[np.full(len(hull), 0.6), rng.uniform(0.5, 1.2, len(deck)), np.full(len(bridge), 2.5)] * brightness
    h = np.radians(heading_deg)
    rot = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])
    xy = xy @ rot.T + np.asarray(centre[:2], float)
    pts = np.c_[xy, np.zeros(len(xy))]
    vel = np.tile([speed_ms * np.cos(h), speed_ms * np.sin(h), 0.0], (len(xy), 1))
    phase = np.exp(2j * np.pi * rng.uniform(size=len(xy)))
    return Scene(pts, amp * phase, vel, {name: (0, len(xy))})


def wake(centre, heading_deg: float, length_m: float = 600.0, spacing_m: float = 3.0, brightness: float = 1.2,
         seed: int = 2) -> Scene:
    """A ship's turbulent wake: a line of still, moderately bright scatterers trailing behind ``centre``."""
    rng = np.random.default_rng(seed)
    s = np.arange(spacing_m, length_m, spacing_m)
    h = np.radians(heading_deg)
    xy = np.asarray(centre[:2], float) - np.c_[s * np.cos(h), s * np.sin(h)] + rng.normal(0, 1.5, (len(s), 2))
    amp = brightness * (rng.normal(size=len(s)) + 1j * rng.normal(size=len(s))) / np.sqrt(2)
    return Scene(np.c_[xy, np.zeros(len(s))], amp, np.zeros((len(s), 3)), {"wake": (0, len(s))})


def sea(x0, x1, y0, y1, spacing_m: float = 4.0, sigma_v_ms: float = 0.6, current_ms: float = 0.0, seed: int = 3) -> Scene:
    """Sea clutter: one weak scatterer per ``spacing_m`` square, complex Gaussian, each with its own small
    velocity along the line of sight (orbital motion of the waves, std ``sigma_v_ms``) plus a current."""
    rng = np.random.default_rng(seed)
    xs, ys = np.arange(x0, x1, spacing_m), np.arange(y0, y1, spacing_m)
    gx, gy = np.meshgrid(xs, ys)
    n = gx.size
    xy = np.c_[gx.ravel(), gy.ravel()] + rng.uniform(-spacing_m / 2, spacing_m / 2, (n, 2))
    amp = (rng.normal(size=n) + 1j * rng.normal(size=n)) / np.sqrt(2)
    vel = np.c_[np.zeros(n), rng.normal(current_ms, sigma_v_ms, n), np.zeros(n)]
    return Scene(np.c_[xy, np.zeros(n)], amp, vel, {"sea": (0, n)})


# ------------------------------------------------------------------------------------------------ ATI
def multilook(a, k: int = 3):
    """Average over a ``k`` by ``k`` box (same size, edges shrink the box)."""
    a = np.asarray(a)
    pad = k // 2
    p = np.pad(a, pad, mode="edge")
    c = np.cumsum(np.cumsum(p, 0), 1)
    c = np.pad(c, ((1, 0), (1, 0)))
    h, w = a.shape
    return (c[k:k + h, k:k + w] - c[:h, k:k + w] - c[k:k + h, :w] + c[:h, :w]) / k**2


def simp(z1, z2, k: int = 3):
    """Gao et al.'s SIMP metric of two co-registered complex images; also returns the interferogram's
    multilook phase ``psi``, normalized magnitude ``xi`` and the sea's coherence angle ``theta``.

    The mean channel powers and ``theta`` are taken over the dimmest 90 % of pixels, so that a ship
    filling part of a small chip does not set the sea's statistics.
    """
    cross = multilook(z1 * np.conj(z2), k)
    power = np.abs(z1) ** 2
    sea_px = power <= np.percentile(power, 90)                    # the scene's statistics from its sea, not its ships
    p1, p2 = np.mean(power[sea_px]), np.mean((np.abs(z2) ** 2)[sea_px])
    xi = np.abs(cross) / np.sqrt(p1 * p2)
    psi = np.angle(cross)
    theta = float(np.angle(np.mean((z1 * np.conj(z2))[sea_px])))
    return xi * (1 - np.cos(psi - theta)), psi, xi, theta


def ati(pas: Pass | None = None, speed_kn: float = 15.0, heading_deg: float = 60.0, baseline_m: float = 5.0,
        sigma_v_ms: float = 0.6, chip_m=(700.0, 360.0), spacing_m: float = 6.0, noise: float = 0.2, seed: int = 4) -> dict:
    """A moving ship and its wake seen by a two-channel along-track interferometer.

    The fore half of a ``2 B`` m antenna transmits and both halves receive, so the receive phase
    centres are ``baseline_m`` apart. Returns both images, the SIMP map, the ship's measured and true
    range rates, where it was drawn, and where the interferometer puts it back.
    """
    pas = Pass() if pas is None else pas
    v = speed_kn * KNOT
    vel = np.array([v * np.cos(np.radians(heading_deg)), v * np.sin(np.radians(heading_deg)), 0.0])
    centre = np.array([0.0, pas.ground_range_m, 0.0])
    rate = pas.range_rate(vel)
    shift = model.azimuth_shift_m(pas.slant_m, rate, pas.speed_ms)
    scene = ship(centre, heading_deg=heading_deg, speed_ms=v, seed=seed) + wake(centre, heading_deg, seed=seed + 1)
    w, hgt = chip_m
    xc = 0.5 * shift                                           # frame both the wake and where the ship is drawn
    scene = scene + sea(xc - w / 2 - 60, xc + w / 2 + 60, centre[1] - hgt / 2 - 30, centre[1] + hgt / 2 + 30,
                        spacing_m=spacing_m, sigma_v_ms=sigma_v_ms, seed=seed + 2)
    aperture = pas.beam_rad * pas.slant_m + w + abs(shift)
    pos, times = pas.positions(xc, aperture)
    kw = dict(wavelength_m=pas.wavelength_m, bandwidth_hz=pas.bandwidth_hz, margin_m=hgt, velocities=scene.velocities,
              times=times, antenna_m=pas.antenna_m, noise=noise)
    fore = model.echoes(scene.points, scene.amplitudes, pos, seed=seed + 3, **kw)
    aft = model.echoes(scene.points, scene.amplitudes, pos, receivers=pos - [baseline_m, 0.0, 0.0], seed=seed + 4, **kw)
    gx = np.arange(xc - w / 2, xc + w / 2, 3.0)
    gy = np.arange(centre[1] - hgt / 2, centre[1] + hgt / 2, 3.0)
    z1 = model.backproject(fore, gx, gy, beam_rad=pas.beam_rad)
    z2 = model.backproject(aft, gx, gy, beam_rad=pas.beam_rad)
    zeta, psi, xi, theta = simp(z1, z2)
    power = multilook(np.abs(z1) ** 2, 3)
    iy, ix = np.unravel_index(np.argmax(power), power.shape)
    drawn = np.array([gx[ix], gy[iy]])
    ring = power >= 0.25 * power.max()
    # the ship's phase: the interferogram summed over its bright pixels, relative to the sea
    phi = float(np.angle(np.sum((z1 * np.conj(z2))[ring])))
    rate_found = phi * pas.wavelength_m * pas.speed_ms / (2 * np.pi * baseline_m)
    back = drawn + np.array([-model.azimuth_shift_m(pas.slant_m, rate_found, pas.speed_ms), 0.0])
    sea_rows = np.ones_like(power, bool)
    sea_rows[max(iy - 25, 0):iy + 26, :] = False                # away from the ship and its wake's rows
    sea_phase = np.angle(multilook(z1 * np.conj(z2), 3))[sea_rows]
    sigma_phi = float(np.std(sea_phase))
    mdv = 3 * sigma_phi * pas.wavelength_m * pas.speed_ms / (2 * np.pi * baseline_m)
    return dict(pas=pas, x=gx, y=gy, fore=z1, aft=z2, simp=zeta, psi=psi, xi=xi, theta=theta, power=power,
                speed_kn=speed_kn, heading_deg=heading_deg, velocity=vel, rate_true=rate, rate_found=rate_found,
                phase_expected=float(pas.ati_phase(rate, baseline_m)), phase_found=phi, shift_m=shift, drawn=drawn,
                back=back, truth=centre[:2], baseline_m=baseline_m, sea_phase_std=sigma_phi, mdv_ms=mdv,
                blind_ms=pas.blind_speed_ms(baseline_m))


# ------------------------------------------------------------------------------------------------ ghosts
def renyi_entropy(p, alpha: float = 2.0) -> float:
    """Renyi entropy of order ``alpha`` of a non-negative profile, normalized to sum to 1."""
    p = np.asarray(p, float).ravel()
    p = p / p.sum()
    p = p[p > 0]
    if alpha == 1.0:
        return float(-np.sum(p * np.log(p)))
    return float(np.log(np.sum(p**alpha)) / (1 - alpha))


def _look_profiles(hist: model.History, x0: float, gx, gy, pas: Pass, looks: int):
    """Range profiles (summed over the chip's along-track pixels) of ``looks`` sub-aperture images."""
    reach = 0.5 * pas.beam_rad * pas.slant_m
    xs = hist.positions[:, 0]
    edges = np.linspace(x0 - reach, x0 + reach, looks + 1)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        idx = np.nonzero((xs >= a) & (xs < b))[0]
        img = model.backproject(hist, gx, gy, pulses=idx)
        out.append(np.sum(np.abs(img) ** 2, axis=1))
    return np.array(out)


def discriminate(profiles, y) -> dict:
    """Range drift of a target across sub-aperture looks, and the sharpening when the looks are aligned.

    ``profiles`` is (looks, range bins) at ranges ``y`` (m). Each look's position is the power-weighted
    centre of its profile above the profile's median (the median stands for the sea around it); the
    drift is the straight-line fit of those centres across the looks, first to last. A real target
    stays put; an azimuth ghost drifts tens of metres. The entropy drop is the Renyi entropy of the
    summed profile before minus after each look is shifted back by its own centre's offset.
    """
    profiles = np.asarray(profiles, float)
    y = np.asarray(y, float)
    q = np.clip(profiles - np.median(profiles, axis=1, keepdims=True), 0, None)
    centres = np.sum(q * y, axis=1) / np.maximum(np.sum(q, axis=1), 1e-30)
    offsets = centres - centres[0]
    n = len(profiles)
    drift = float(np.polyfit(np.arange(n), offsets, 1)[0] * (n - 1)) if n > 1 else 0.0
    aligned = np.sum([np.interp(y + o, y, p, left=0.0, right=0.0) for p, o in zip(profiles, offsets)], axis=0)
    before, after = renyi_entropy(profiles.sum(0)), renyi_entropy(aligned)
    return dict(offsets_m=offsets, drift_m=drift, entropy_before=before, entropy_after=after, entropy_drop=before - after)


def ghosts(pas: Pass | None = None, looks: int = 6, chip_m=(160.0, 160.0), clutter: bool = True, seed: int = 6,
           threshold_m: float = 15.0, brightness: float = 60.0) -> dict:
    """A bright ship at anchor and its first azimuth ambiguities either side, with the discriminator.

    Each chip is called a ghost when its range drift across the ``looks`` exceeds ``threshold_m``.
    ``brightness`` scales the ship's scatterers against the sea's.
    """
    pas = Pass() if pas is None else pas
    centre = np.array([0.0, pas.ground_range_m, 0.0])
    off = pas.ghost_offset_m()
    scene = ship(centre, length_m=150.0, beam_m=22.0, heading_deg=20.0, seed=seed, brightness=brightness)
    w, hgt = chip_m
    if clutter:
        for xg in (-off, 0.0, off):
            scene = scene + sea(xg - w / 2 - 40, xg + w / 2 + 40, centre[1] - hgt / 2 - 30, centre[1] + hgt / 2 + 30,
                                spacing_m=6.0, sigma_v_ms=0.0, seed=seed + int(xg) % 97)
    reach = pas.beam_rad * pas.slant_m
    pos, times = pas.positions(0.0, 2 * off + 2 * reach)
    hist = model.echoes(scene.points, scene.amplitudes, pos, pas.wavelength_m, pas.bandwidth_hz, margin_m=hgt + 120,
                        antenna_m=pas.antenna_m, noise=0.05, seed=seed + 1)
    gy = np.arange(centre[1] - hgt / 2, centre[1] + hgt / 2, 1.5)
    chips, tests = {}, {}
    for name, xg in (("ship", 0.0), ("ghost+", off), ("ghost-", -off)):
        gx = np.arange(xg - w / 2, xg + w / 2, 2.0)
        img = model.backproject(hist, gx, gy, beam_rad=pas.beam_rad)
        pw = np.abs(img) ** 2
        excess = float(np.sum(np.clip(pw - np.median(pw), 0, None)))   # above the sea's floor in the chip
        chips[name] = dict(x=gx, y=gy, image=img, energy=excess, peak=float(pw.max()))
        tests[name] = discriminate(_look_profiles(hist, xg, gx, gy, pas, looks), gy)
        tests[name]["ghost"] = abs(tests[name]["drift_m"]) > threshold_m
    ratio_db = 10 * np.log10(0.5 * (chips["ghost+"]["energy"] + chips["ghost-"]["energy"]) / chips["ship"]["energy"])
    return dict(pas=pas, offset_m=off, chips=chips, tests=tests, ghost_db=float(ratio_db),
                aasr_db=aasr_db(pas.prf_hz, pas.speed_ms, pas.antenna_m, 2 * pas.speed_ms / pas.antenna_m, orders=1)
                - 10 * np.log10(2),                              # per side, over the processed band 2V / D
                prf_hz=pas.prf_hz, expected_drift_m=off * pas.beam_rad * (looks - 1) / looks / np.sin(pas.incidence_rad))


# ------------------------------------------------------------------------------------------------ refocus
def image_entropy(image) -> float:
    """Shannon entropy of an image's normalized intensity (lower is sharper)."""
    return renyi_entropy(np.abs(image) ** 2, 1.0)


def refocus(pas: Pass | None = None, speed_kn: float = 14.0, heading_deg: float = 15.0, aperture_m: float = 18000.0,
            spacing_m: float = 40.0, search_ms=(-12.0, 12.0), steps: int = 13, rate_ms: float | None = None, seed: int = 8) -> dict:
    """A ship moving mostly along the track, imaged with a long aperture, then refocused by searching its
    along-track speed for the sharpest image.

    ``rate_ms`` is the ship's range rate if known (from ATI); with it the search also moves the ship
    back to where it is. The aperture is long (as in a spotlight dwell) so that the blur is plain.
    """
    pas = Pass(antenna_m=2.0) if pas is None else pas
    v = speed_kn * KNOT
    h = np.radians(heading_deg)
    vel = np.array([v * np.cos(h), v * np.sin(h), 0.0])
    centre = np.array([0.0, pas.ground_range_m, 0.0])
    sc = ship(centre, heading_deg=heading_deg, speed_ms=v, seed=seed)
    pos, times = pas.positions(0.0, aperture_m, spacing_m)
    hist = model.echoes(sc.points, sc.amplitudes, pos, pas.wavelength_m, pas.bandwidth_hz, margin_m=160.0,
                        velocities=sc.velocities, times=times, noise=0.3, seed=seed + 1)
    rate = pas.range_rate(vel) if rate_ms is None else rate_ms
    vy = rate * pas.slant_m / pas.ground_range_m
    shift = model.azimuth_shift_m(pas.slant_m, pas.range_rate(vel), pas.speed_ms)
    gy = np.arange(centre[1] - 90, centre[1] + 90, 1.5)
    gx_drawn = np.arange(shift - 110, shift + 110, 1.0)
    still = model.backproject(hist, gx_drawn, gy)
    gx = np.arange(-110, 110, 1.0)

    def at(vx):
        return model.backproject(hist, gx, gy, velocity=(vx, vy, 0.0), times=times)

    def best(values):
        ent = [image_entropy(at(vx)) for vx in values]
        return values[int(np.argmin(ent))], ent

    coarse = np.linspace(search_ms[0], search_ms[1], steps)
    v1, ent1 = best(coarse)
    step = coarse[1] - coarse[0]
    fine = np.linspace(v1 - step, v1 + step, 9)
    v2, ent2 = best(fine)
    sharp = at(v2)
    return dict(pas=pas, x_drawn=gx_drawn, x=gx, y=gy, still=still, sharp=sharp, velocity=vel, vx_found=float(v2),
                vy_used=float(vy), coarse=coarse, coarse_entropy=np.array(ent1), fine=fine, fine_entropy=np.array(ent2),
                entropy_still=image_entropy(still), entropy_sharp=image_entropy(sharp), shift_m=shift,
                speed_found_kn=float(np.hypot(v2, vy) / KNOT),
                heading_found_deg=float(np.degrees(np.arctan2(vy, v2))))
