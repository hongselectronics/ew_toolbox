"""Synthetic aperture radar (SAR) from first principles.

A side-looking radar measures range well: a pulse of bandwidth ``B`` separates echoes ``c / 2B``
apart. Along its track it measures badly: at range ``R`` an antenna ``D`` long lights a footprint
``lambda R / D`` wide, kilometres from orbit. SAR recovers the along-track detail by adding the
echoes from many positions in phase. An aperture of length ``L`` flown past a point at range
``R`` resolves ``lambda R / 2L`` across the line of sight; a strip-map radar can use the whole
footprint as its aperture, which gives the well-known limit ``D / 2``.

**Echoes.** :func:`echoes` writes the range-compressed echo of every scatterer for every pulse:
a sinc ``c / 2B`` wide at the scatterer's range, carrying the two-way phase
``exp(-j 4 pi R / lambda)``. Receiver noise and a noise jammer add complex Gaussian samples.

**Image.** :func:`backproject` forms the image the direct way. For each pixel and each pulse it
looks up the echo at the pixel's range, removes the phase a scatterer there would have had, and
adds. Echoes from that pixel add in phase; everything else averages away. It can return the
image after any number of pulses, which shows the cross-range detail sharpen as the aperture grows.

**Relief.** :func:`relief_image` is an image-level simulator for a whole swath: it does not make
echoes. Each cell of an elevation grid is placed at its slant range, so slopes that face the
radar pile up into bright lines and high ground leans toward the radar (layover); cells hidden
behind higher ground are dropped (shadow); brightness follows the local angle of incidence; and
the result carries multi-look speckle.

**Noise jamming.** The radar's echo falls as ``1 / R^4`` and is lifted by pulse compression and
by adding pulses in phase. A jammer in the beam arrives one way, ``1 / R^2``, and gains nothing
from the processing. :func:`jamming_to_signal_db` is that budget for one image cell.

Simplifications: flat earth, straight track, the radar stops for each pulse, isotropic
scatterers, no range ambiguities and no atmosphere.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

C = 299_792_458.0


def range_resolution(bandwidth_hz: float) -> float:
    """Slant-range resolution of a pulse of this bandwidth, metres."""
    return C / (2.0 * bandwidth_hz)


def cross_range_resolution(wavelength_m: float, range_m: float, aperture_m: float) -> float:
    """Cross-range resolution of a synthetic aperture ``aperture_m`` long at this range, metres."""
    return wavelength_m * range_m / (2.0 * aperture_m)


def aperture_for(wavelength_m: float, range_m: float, resolution_m: float) -> float:
    """Aperture length needed for this cross-range resolution, metres."""
    return wavelength_m * range_m / (2.0 * resolution_m)


def stripmap_limit(antenna_m: float) -> float:
    """Best along-track resolution of a strip-map radar: half its antenna length, at any range."""
    return antenna_m / 2.0


@dataclass
class History:
    """Range-compressed echoes: one row per pulse, one column per range bin."""

    pulses: np.ndarray            # complex, (n_pulses, n_bins)
    positions: np.ndarray         # radar position at each pulse, (n_pulses, 3) metres
    r0: float                     # range of bin 0, metres
    dr: float                     # range bin spacing, metres
    wavelength_m: float
    resolution_m: float           # slant-range resolution c / 2B
    receivers: np.ndarray | None = None   # receive phase centre at each pulse, where it is not the transmitter's


def echoes(scatterers, amplitudes, positions, wavelength_m: float, bandwidth_hz: float, margin_m: float = 60.0,
           oversample: float = 1.5, noise: float = 0.0, jam=0.0, seed: int = 0, velocities=None, times=None,
           range_offset_m=0.0, doppler_hz=0.0, receivers=None, antenna_m: float | None = None) -> History:
    """Range-compressed echoes of point scatterers, seen from each radar position.

    ``scatterers`` is (n, 3) and ``positions`` (n_pulses, 3), in metres. ``amplitudes`` may be
    complex. ``noise`` is the standard deviation of receiver noise per sample; ``jam`` is the same
    for a noise jammer, a number or one value per pulse (zero while the jammer is out of the beam).

    Three things make a scatterer other than a fixed point. ``velocities`` (n, 3), in m/s, with the
    time of each pulse in ``times``, move it. ``range_offset_m`` and ``doppler_hz``, one value each
    or one per scatterer, turn it into a repeater's copy: the pulse comes back from the repeater's
    place, later by the offset and turning in phase at the Doppler rate. ``receivers`` gives a
    receive antenna somewhere other than the transmitter, one position per pulse.

    ``antenna_m`` weights each echo by the two-way pattern of a uniform antenna that long, pointed
    broadside (perpendicular to the track, along x): ``sinc^2(D sin(theta) / lambda)``, with ``theta``
    the angle off broadside. Without it every echo has full strength, as if the antenna saw everywhere.
    Echoes from the pattern's sidelobes, sampled at the pulse rate, are what put azimuth-ambiguity
    ghosts in an image.
    """
    sc, pos = np.atleast_2d(np.asarray(scatterers, float)), np.atleast_2d(np.asarray(positions, float))
    amp = np.broadcast_to(np.asarray(amplitudes, complex), (len(sc),))
    res, half = range_resolution(bandwidth_hz), 8
    dr = res / oversample
    when = np.zeros(len(pos)) if times is None else np.asarray(times, float)
    where = sc[None, :, :] if velocities is None else sc[None, :, :] + when[:, None, None] * np.broadcast_to(np.asarray(velocities, float), sc.shape)[None, :, :]
    dist = np.linalg.norm(pos[:, None, :] - where, axis=2)                               # (pulses, scatterers)
    rx = None if receivers is None else np.atleast_2d(np.asarray(receivers, float))
    if rx is not None:
        dist = 0.5 * (dist + np.linalg.norm(rx[:, None, :] - where, axis=2))             # out from one antenna, back to the other
    dist = dist + np.broadcast_to(np.asarray(range_offset_m, float), (len(sc),))[None, :]
    turn = np.exp(2j * np.pi * np.broadcast_to(np.asarray(doppler_hz, float), (len(sc),))[None, :] * when[:, None])
    if antenna_m is not None:
        off = (where[..., 0] - pos[:, None, 0]) / np.maximum(np.linalg.norm(pos[:, None, :] - where, axis=2), 1.0)
        turn = turn * np.sinc(antenna_m * off / wavelength_m) ** 2                       # two-way pattern, sin(theta) = along / range
    r0 = float(dist.min() - margin_m)
    n_bins = int(np.ceil((dist.max() + margin_m - r0) / dr)) + 1
    out = np.zeros(len(pos) * n_bins, complex)
    block = max(1, int(2e6 // (len(sc) * 2 * half)))
    k = np.arange(-half + 1, half + 1)
    for a in range(0, len(pos), block):
        d = dist[a:a + block]
        u = (d - r0) / dr
        bins = np.floor(u).astype(int)[..., None] + k                                    # (pulses, scatterers, taps)
        value = (amp[None, :] * turn[a:a + block] * np.exp(-4j * np.pi * d / wavelength_m))[..., None] * np.sinc((bins - u[..., None]) * dr / res)
        ok = (bins >= 0) & (bins < n_bins)
        flat = (np.arange(a, a + len(d))[:, None, None] * n_bins + bins)[ok]
        out += np.bincount(flat, value.real[ok], len(out)) + 1j * np.bincount(flat, value.imag[ok], len(out))
    pulses = out.reshape(len(pos), n_bins)
    rng = np.random.default_rng(seed)
    level = np.hypot(noise, np.broadcast_to(np.asarray(jam, float), (len(pos),)))[:, None] / np.sqrt(2.0)
    if np.any(level > 0):
        pulses = pulses + level * (rng.standard_normal(pulses.shape) + 1j * rng.standard_normal(pulses.shape))
    return History(pulses, pos, r0, dr, wavelength_m, res, rx)


def backproject(history: History, x, y, z=0.0, snapshots=None, upsample: int = 8, beam_rad: float | None = None,
                velocity=None, times=None, pulses=None):
    """Form the image on the ground grid ``x`` (columns) by ``y`` (rows) at height ``z``, metres.

    Returns the complex image, (len(y), len(x)). With ``snapshots``, a list of pulse counts, it
    returns the list of images formed from the first so many pulses instead.

    ``beam_rad`` limits each pixel to the pulses that saw it within half that angle of broadside,
    the processed Doppler bandwidth of a real processor; without it every pulse counts everywhere.
    ``velocity`` (3,) in m/s, with the pulse ``times``, focuses on scatterers moving that way: each
    pixel is followed along the track it would have had. ``pulses`` (an index array or a slice)
    uses only those pulses, for sub-aperture looks.
    """
    h = history
    n_p, n_b = h.pulses.shape
    spec = np.fft.fft(h.pulses, axis=1)                                                  # finer range sampling, by zero padding
    pad = np.zeros((n_p, n_b * upsample), complex)
    half = n_b // 2
    pad[:, :half], pad[:, -(n_b - half):] = spec[:, :half], spec[:, half:]
    fine = np.fft.ifft(pad, axis=1) * upsample
    gx, gy = np.meshgrid(np.asarray(x, float), np.asarray(y, float))
    gz = np.broadcast_to(np.asarray(z, float), gx.shape)
    image, shots, last = np.zeros(gx.shape, complex), [], n_b * upsample - 2
    want = sorted(set(int(s) for s in snapshots)) if snapshots is not None else []
    use = np.arange(n_p)[pulses] if pulses is not None else np.arange(n_p)
    vel = None if velocity is None else np.asarray(velocity, float)
    for p in use:
        px, py, pz = h.positions[p]
        if vel is not None:
            t = float(times[p])
            ax, ay, az = gx + vel[0] * t, gy + vel[1] * t, gz + vel[2] * t
        else:
            ax, ay, az = gx, gy, gz
        d = np.sqrt((ax - px) ** 2 + (ay - py) ** 2 + (az - pz) ** 2)
        if h.receivers is not None:
            qx, qy, qz = h.receivers[p]
            d = 0.5 * (d + np.sqrt((ax - qx) ** 2 + (ay - qy) ** 2 + (az - qz) ** 2))
        u = np.clip((d - h.r0) / h.dr * upsample, 0, last)
        i = u.astype(int)
        f = u - i
        row = fine[p]
        term = ((1 - f) * row[i] + f * row[i + 1]) * np.exp(4j * np.pi * d / h.wavelength_m)
        if beam_rad is not None:
            term = term * (np.abs(ax - px) <= 0.5 * beam_rad * d)
        image += term
        if p + 1 in want:
            shots.append(image.copy())
    return shots if snapshots is not None else image


def width_3db(profile, spacing_m: float) -> float:
    """Width of the main peak of a cut through a point response where it is 3 dB down, metres."""
    p = np.abs(np.asarray(profile)) ** 2
    k, level = int(p.argmax()), p.max() / 2.0

    def edge(step: int) -> float:
        j = k
        while 0 < j + step < len(p) - 1 and p[j + step] > level:
            j += step
        a, b = p[j], p[j + step]
        return abs(j - k) + (a - level) / max(a - b, 1e-30)

    return (edge(-1) + edge(1)) * spacing_m


def jamming_to_signal_db(jammer_erp_w: float, range_m: float, peak_power_w: float, antenna_gain_db: float, sigma0_db: float,
                         cell_area_m2: float, time_bandwidth: float, pulses: int, bandwidth_ratio: float = 1.0) -> float:
    """Jamming-to-signal ratio in one image cell for a noise jammer in the radar's main beam, dB.

    Signal: the radar equation for a cell of ground ``cell_area_m2`` with reflectivity ``sigma0``,
    lifted by pulse compression (``time_bandwidth``) and by adding ``pulses`` echoes in phase.
    Jamming: one-way from ``jammer_erp_w``, the part inside the radar's band (``bandwidth_ratio``),
    with no processing gain. The radar's wavelength and receive gain are common and cancel.
    """
    g = 10 ** (antenna_gain_db / 10.0)
    rcs = 10 ** (sigma0_db / 10.0) * cell_area_m2
    signal = peak_power_w * g * rcs / (4 * np.pi * range_m ** 2) * time_bandwidth * pulses
    return float(10 * np.log10(jammer_erp_w * bandwidth_ratio / signal))


def relief_image(heights_m, step_m: float, altitude_m: float, near_m: float, looks: int = 4, sea_db: float = -17.0,
                 noise_db: float = -24.0, seed: int = 0):
    """Radar image of a relief grid, seen from a track along its left edge looking right.

    ``heights_m`` is (rows, columns): rows run along the track, columns away from it, the first
    column ``near_m`` from the point under the radar. Returns ``(power, visible)``. ``power`` is on
    the same grid with each cell's echo placed at the ground range its slant range implies on flat
    earth (how an image is laid out before any relief correction), relative to flat land at mid swath;
    ``visible`` is False where the ground is in radar shadow.
    """
    z = np.maximum(np.asarray(heights_m, float), 0.0)
    land = np.asarray(heights_m) > 0
    rows, cols = z.shape
    y = near_m + (np.arange(cols) + 0.5) * step_m
    slant = np.sqrt(y[None, :] ** 2 + (altitude_m - z) ** 2)
    off_nadir = np.arctan2(y[None, :], altitude_m - z)
    visible = off_nadir >= np.maximum.accumulate(off_nadir, axis=1) - 1e-12              # nothing nearer stands in the way
    dz_dy, dz_dx = np.gradient(z, step_m, axis=1), np.gradient(z, step_m, axis=0)
    norm = np.sqrt(1.0 + dz_dy ** 2 + dz_dx ** 2)
    cos_local = np.clip((dz_dy * y[None, :] + (altitude_m - z)) / (norm * slant), 0.0, 1.0)   # surface normal . direction to the radar
    sin_local = np.sqrt(1.0 - cos_local ** 2)
    sigma0 = 0.0133 * cos_local / (sin_local + 0.1 * cos_local) ** 3                     # Muhleman's empirical law for rough ground
    mid = np.arctan2(near_m + cols * step_m / 2.0, altitude_m)
    flat = 0.0133 * np.cos(mid) / (np.sin(mid) + 0.1 * np.cos(mid)) ** 3
    echo = np.where(land, sigma0 * norm / flat, 10 ** (sea_db / 10.0)) * visible          # sloping ground has more surface per cell
    col = (np.sqrt(np.maximum(slant ** 2 - altitude_m ** 2, 0.0)) - near_m) / step_m - 0.5
    i = np.floor(col).astype(int)
    f = col - i
    base = (np.arange(rows) * cols)[:, None]
    power = np.zeros(rows * cols)
    for idx, w in ((i, 1 - f), (i + 1, f)):
        ok = (idx >= 0) & (idx < cols)
        power += np.bincount((base + idx)[ok], (echo * w)[ok], rows * cols)
    rng = np.random.default_rng(seed)
    power = (power.reshape(rows, cols) + 10 ** (noise_db / 10.0)) * rng.gamma(looks, 1.0 / looks, (rows, cols))
    return power, visible


def azimuth_shift_m(range_m: float, range_rate_ms: float, platform_speed_ms: float) -> float:
    """How far along the track a moving scatterer is drawn from where it is: ``-R v_r / V``.

    The radar files an echo under the moment its Doppler shift passes through zero. A range rate
    ``v_r`` (positive opening) moves that moment, so the scatterer is drawn that far back along the track.
    """
    return -range_m * range_rate_ms / platform_speed_ms


def doppler_for_shift_hz(shift_m: float, range_m: float, platform_speed_ms: float, wavelength_m: float) -> float:
    """The Doppler shift a repeater adds to have its copy drawn ``shift_m`` along the track from itself."""
    return 2.0 * platform_speed_ms * shift_m / (wavelength_m * range_m)


def repeater_erp_w(rcs_m2: float, range_m: float, peak_power_w: float, antenna_gain_db: float) -> float:
    """Effective radiated power a repeater needs for its copy to pass for a target of ``rcs_m2``.

    The copy is the radar's own pulse, so it gains everything the processing gives a real echo. It
    only has to match what the target would scatter back: ``P G sigma / (4 pi R^2)``.
    """
    return peak_power_w * 10 ** (antenna_gain_db / 10.0) * rcs_m2 / (4 * np.pi * range_m ** 2)


def height_of_ambiguity(wavelength_m: float, range_m, off_nadir_rad, baseline_m: float, passes: int = 2):
    """Height that turns the phase between two passes through one cycle: ``lambda R sin(theta) / (p B)``.

    ``baseline_m`` is the distance between the passes at right angles to the line of sight. ``passes``
    is 2 when each pass transmits and receives for itself, 1 when one transmits and both receive.
    """
    return wavelength_m * np.asarray(range_m, float) * np.sin(off_nadir_rad) / (passes * baseline_m)


def phase_noise_rad(coherence, looks: int):
    """Standard deviation of interferometric phase for a given coherence and number of looks (the Cramer-Rao bound)."""
    g = np.clip(np.asarray(coherence, float), 1e-3, 1.0)
    return np.sqrt((1.0 - g ** 2) / (2.0 * looks * g ** 2))


def interferogram(heights_m, step_m: float, altitude_m: float, near_m: float, wavelength_m: float, baseline_m: float,
                  looks: int = 16, coherence: float = 0.85, seed: int = 0):
    """Wrapped phase between two passes ``baseline_m`` apart, over a relief grid, after the flat-earth part is removed.

    The grid is laid out as for :func:`relief_image`. Returns ``(phase, valid, ambiguity)``: the phase
    in radians from 0 to 2 pi, a mask, and the height of ambiguity at each cell. The sea does not
    hold its phase between passes, radar shadow returns nothing, and a slope steeper than the line
    of sight folds over itself, so those cells are not valid and their phase is random.
    """
    z = np.maximum(np.asarray(heights_m, float), 0.0)
    land = np.asarray(heights_m) > 0
    rows, cols = z.shape
    y = near_m + (np.arange(cols) + 0.5) * step_m
    slant = np.sqrt(y[None, :] ** 2 + (altitude_m - z) ** 2)
    off_nadir = np.arctan2(y[None, :], altitude_m - z)
    visible = off_nadir >= np.maximum.accumulate(off_nadir, axis=1) - 1e-12
    folded = np.gradient(z, step_m, axis=1) >= y[None, :] / (altitude_m - z)             # slant range no longer grows with ground range
    valid = land & visible & ~folded
    ambiguity = height_of_ambiguity(wavelength_m, slant, off_nadir, baseline_m)
    rng = np.random.default_rng(seed)
    phase = 2 * np.pi * z / ambiguity + phase_noise_rad(coherence, looks) * rng.standard_normal(z.shape)
    phase = np.where(valid, phase, rng.uniform(0.0, 2 * np.pi, z.shape))
    return np.mod(phase, 2 * np.pi), valid, ambiguity


def heights_from_phases(phases, ambiguities, floor: float = -0.1):
    """Height at each cell from wrapped phases at several baselines, with no unwrapping across the picture.

    Each pair is a wrapped phase and its height of ambiguity. The coarsest must span the whole relief:
    it gives a rough height directly (from ``floor`` of a cycle below zero upward). Each finer one
    then only has to say which of its own cycles that rough height falls in.
    """
    pairs = sorted(zip(phases, ambiguities), key=lambda pair: -float(np.mean(pair[1])))
    height = None
    for phase, ambiguity in pairs:
        frac = np.asarray(phase, float) / (2 * np.pi)
        if height is None:
            height = (np.mod(frac - floor, 1.0) + floor) * ambiguity
        else:
            height = (frac + np.round(height / ambiguity - frac)) * ambiguity
    return height
