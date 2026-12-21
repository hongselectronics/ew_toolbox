"""Inverse SAR of a ship at sea: a rolling, pitching, yawing hull imaged by its own rotation.

The radar stands still; the ship's rotation turns it in front of the radar, and the Doppler that turning
gives each scatterer sorts them across the range direction. A scatterer at ``p`` on a body rotating at
``omega`` has Doppler ``(2 / lambda) u . (omega x p)``, with ``u`` the unit vector toward the radar; only the
part of ``omega`` across the line of sight counts, ``omega_e``, and cross-range is ``f lambda / (2 |omega_e|)``.
A ship's rotation comes from the sea: roll, pitch and yaw, each a slow oscillation, so ``omega_e`` swings in
size and direction. An image is only sharp over a window where it holds steady (Zhou et al., 2019): there each
scatterer's Doppler changes slowly. Translational motion is taken as already compensated.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

C = 299_792_458.0


@dataclass
class Ship:
    """Point scatterers in the ship's frame (x forward, y to port, z up, metres) with amplitudes."""

    points: np.ndarray
    amplitudes: np.ndarray
    length_m: float = 120.0

    @classmethod
    def frigate(cls, length_m: float = 120.0, seed: int = 4) -> "Ship":
        """A generic warship-like hull: deck edge, a superstructure block, a mast, a funnel and a few deck fittings."""
        rng = np.random.default_rng(seed)
        pts, amp = [], []
        xs = np.linspace(-length_m / 2, length_m / 2, 40)
        half = 7.0 * np.sqrt(np.clip(1 - (2 * xs / length_m) ** 6, 0, 1))
        for x, b in zip(xs, half):                                          # the deck edge, both sides, 4 m above the water
            pts += [(x, b, 4.0), (x, -b, 4.0)]
            amp += [0.4, 0.4]
        for x in np.linspace(-12, 18, 7):                                   # superstructure, 4 to 14 m
            for z in (8.0, 14.0):
                pts += [(x, 5.0, z), (x, -5.0, z)]
                amp += [0.8, 0.8]
        for z in np.linspace(14, 32, 7):                                    # the mast
            pts.append((6.0, 0.0, z))
            amp.append(1.0)
        pts += [(-20.0, 0.0, 18.0), (35.0, 0.0, 8.0), (-45.0, 3.0, 6.0), (-45.0, -3.0, 6.0), (50.0, 0.0, 6.0)]
        amp += [2.0, 1.5, 0.9, 0.9, 1.2]                                     # funnel, gun mount, deck fittings
        a = np.asarray(amp) * np.exp(2j * np.pi * rng.uniform(size=len(amp)))
        return cls(np.asarray(pts, float), a, length_m)


@dataclass
class Motion:
    """Roll, pitch and yaw as sinusoids: amplitudes (deg), periods (s) and phases (rad)."""

    roll_deg: float = 5.0
    roll_s: float = 10.0
    pitch_deg: float = 2.0
    pitch_s: float = 7.0
    yaw_deg: float = 1.5
    yaw_s: float = 13.0
    phases: tuple = (0.0, 1.1, 2.3)

    def angles(self, t):
        """(roll, pitch, yaw) in radians at times ``t``, each shaped like ``t``."""
        t = np.asarray(t, float)
        r = np.radians(self.roll_deg) * np.sin(2 * np.pi * t / self.roll_s + self.phases[0])
        p = np.radians(self.pitch_deg) * np.sin(2 * np.pi * t / self.pitch_s + self.phases[1])
        y = np.radians(self.yaw_deg) * np.sin(2 * np.pi * t / self.yaw_s + self.phases[2])
        return r, p, y

    def rates(self, t):
        """(roll, pitch, yaw) rates in rad/s."""
        t = np.asarray(t, float)
        r = np.radians(self.roll_deg) * 2 * np.pi / self.roll_s * np.cos(2 * np.pi * t / self.roll_s + self.phases[0])
        p = np.radians(self.pitch_deg) * 2 * np.pi / self.pitch_s * np.cos(2 * np.pi * t / self.pitch_s + self.phases[1])
        y = np.radians(self.yaw_deg) * 2 * np.pi / self.yaw_s * np.cos(2 * np.pi * t / self.yaw_s + self.phases[2])
        return r, p, y


def rotation(roll, pitch, yaw) -> np.ndarray:
    """Body-to-world rotation ``Rz(yaw) Ry(pitch) Rx(roll)`` for arrays of angles: shape (..., 3, 3)."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    out = np.empty(np.shape(roll) + (3, 3))
    out[..., 0, 0] = cy * cp
    out[..., 0, 1] = cy * sp * sr - sy * cr
    out[..., 0, 2] = cy * sp * cr + sy * sr
    out[..., 1, 0] = sy * cp
    out[..., 1, 1] = sy * sp * sr + cy * cr
    out[..., 1, 2] = sy * sp * cr - cy * sr
    out[..., 2, 0] = -sp
    out[..., 2, 1] = cp * sr
    out[..., 2, 2] = cp * cr
    return out


def look(bearing_deg: float, elevation_deg: float) -> np.ndarray:
    """Unit vector from the ship toward the radar: ``bearing_deg`` off the bow (to port positive), ``elevation_deg`` up."""
    b, e = np.radians(bearing_deg), np.radians(elevation_deg)
    return np.array([np.cos(e) * np.cos(b), np.cos(e) * np.sin(b), np.sin(e)])


def effective_rotation(motion: Motion, u, t) -> np.ndarray:
    """The rotation vector across the line of sight, ``omega - (omega . u) u``, in the world frame: (len(t), 3).

    The rates are taken as the rotation vector's components, adequate for the small angles of a ship's motion.
    """
    r, p, y = motion.rates(t)
    w = np.stack([r, p, y], -1)
    u = np.asarray(u, float)
    return w - (w @ u)[:, None] * u[None, :]


@dataclass
class Radar:
    """A coherent radar: ``freq_hz``, ``bandwidth_hz`` (range resolution c / 2B), ``prf_hz``."""

    freq_hz: float = 9.4e9
    bandwidth_hz: float = 150e6
    prf_hz: float = 400.0

    @property
    def wavelength_m(self) -> float:
        return C / self.freq_hz

    @property
    def resolution_m(self) -> float:
        return C / (2 * self.bandwidth_hz)


@dataclass
class Echoes:
    """Range-compressed echoes after translational compensation: (pulses, range bins), with their times and ranges."""

    data: np.ndarray
    times: np.ndarray
    ranges_m: np.ndarray
    radar: Radar
    extra: dict = field(default_factory=dict)


def echoes(ship: Ship, motion: Motion, radar: Radar, u, duration_s: float = 30.0, bins: int = 256, oversample: float = 2.0,
           rotor=None, snr_db: float = 20.0, seed: int = 0) -> Echoes:
    """Range profiles of the moving ship for every pulse.

    ``rotor``, if given, is a dict with ``at`` (the antenna's axis on the ship, m), ``radius_m``, ``rpm``, and
    optionally ``aperture_m`` (2), ``height_m`` (0.08, a fan beam tens of degrees tall), ``amplitude`` (15) and ``edge`` (0.3): a rotating search-radar
    antenna. Its flat face is a mirror: as it sweeps past the radar it flashes, with the pattern of a ``aperture_m`` by
    ``height_m`` plate (``|sinc(L a / lambda) sinc(H c / lambda)|``, ``a`` and ``c`` the components of the line of sight
    along the face, across and up), peak ``amplitude`` (a mirror metres across outshines any single
    part of the hull); its tip, at ``edge``, gives the micro-Doppler of its turning. Noise is complex Gaussian with ``snr_db`` per pulse for a unit scatterer.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, duration_s, 1.0 / radar.prf_hz)
    R = rotation(*motion.angles(t))                                         # (T, 3, 3)
    pts = np.einsum("tij,nj->tni", R, ship.points)                          # (T, N, 3)
    amp = np.broadcast_to(ship.amplitudes, (len(t), len(ship.amplitudes)))
    if rotor is not None:
        ang = 2 * np.pi * rotor["rpm"] / 60.0 * t
        tip_body = np.asarray(rotor["at"], float)[None, :] + rotor["radius_m"] * np.stack([np.cos(ang), np.sin(ang), 0 * ang], -1)
        tip = np.einsum("tij,tj->ti", R, tip_body)
        face = np.einsum("tij,tj->ti", R, np.stack([np.cos(ang), np.sin(ang), 0 * ang], -1))
        across = np.einsum("tij,tj->ti", R, np.stack([-np.sin(ang), np.cos(ang), 0 * ang], -1))
        up = R[:, :, 2]
        uu = np.asarray(u, float)
        lam = radar.wavelength_m
        lobe = np.where(face @ uu > 0, np.abs(np.sinc(rotor.get("aperture_m", 2.0) / lam * (across @ uu))
                                              * np.sinc(rotor.get("height_m", 0.08) / lam * (up @ uu))), 0.0)
        pts = np.concatenate([pts, tip[:, None, :]], axis=1)
        amp = np.concatenate([amp, (rotor.get("amplitude", 15.0) * lobe + rotor.get("edge", 0.3))[:, None]], axis=1)
    rr = -(pts @ np.asarray(u, float))                                       # range relative to the ship's centre (closer is less)
    dr = radar.resolution_m / oversample
    ranges = (np.arange(bins) - bins / 2) * dr
    k = 4 * np.pi / radar.wavelength_m
    data = np.zeros((len(t), bins), complex)
    for i0 in range(0, len(t), 512):
        sl = slice(i0, min(i0 + 512, len(t)))
        x = (ranges[None, None, :] - rr[sl, :, None]) / radar.resolution_m      # (t, n, bins)
        data[sl] = np.einsum("tn,tnb->tb", amp[sl] * np.exp(-1j * k * rr[sl]), np.sinc(x))
    sigma = 10 ** (-snr_db / 20)
    data += sigma / np.sqrt(2) * (rng.standard_normal(data.shape) + 1j * rng.standard_normal(data.shape))
    return Echoes(data, t, ranges, radar)


def image(e: Echoes, start_s: float, window_s: float, pad: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Range-Doppler image over ``[start_s, start_s + window_s)``: FFT across pulses with a Hann window.

    Returns (power, Doppler frequencies Hz); power is (Doppler, range bins), Doppler centred.
    """
    i0 = int(round(start_s * e.radar.prf_hz))
    n = int(round(window_s * e.radar.prf_hz))
    seg = e.data[i0:i0 + n] * np.hanning(n)[:, None]
    nfft = pad * n
    spec = np.fft.fftshift(np.fft.fft(seg, nfft, axis=0), axes=0)
    f = np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / e.radar.prf_hz))
    return np.abs(spec) ** 2, f


def contrast(power) -> float:
    """Image contrast: standard deviation of intensity over its mean. Sharper images score higher."""
    a = np.sqrt(np.asarray(power))
    return float(a.std() / a.mean())


def entropy(power) -> float:
    p = np.asarray(power, float)
    p = p / p.sum()
    return float(-np.sum(p * np.log(p + 1e-300)))


def doppler_tracks(e: Echoes, bins_to_track: int = 10, stft_s: float = 0.5, hop_s: float = 0.05):
    """Instantaneous Doppler of the strongest range bins, from short-time FFTs: (times, Doppler Hz per bin, bins).

    The brightest ``bins_to_track`` range bins (by total power, at least three resolution cells apart) stand for the
    ship's main scatterers. In each short window the Doppler of the strongest line in each bin is taken.
    """
    power = np.sum(np.abs(e.data) ** 2, axis=0)
    order = np.argsort(power)[::-1]
    chosen = []
    gap = 6
    for b in order:
        if all(abs(b - c) >= gap for c in chosen):
            chosen.append(int(b))
        if len(chosen) == bins_to_track:
            break
    n = int(round(stft_s * e.radar.prf_hz))
    hop = int(round(hop_s * e.radar.prf_hz))
    starts = np.arange(0, len(e.times) - n, hop)
    nfft = 4 * n
    f = np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / e.radar.prf_hz))
    out = np.empty((len(starts), len(chosen)))
    w = np.hanning(n)
    for k, s in enumerate(starts):
        seg = e.data[s:s + n][:, chosen] * w[:, None]
        spec = np.abs(np.fft.fftshift(np.fft.fft(seg, nfft, axis=0), axes=0))
        out[k] = f[np.argmax(spec, axis=0)]
    return e.times[starts + n // 2], out, np.array(chosen)


def steadiness(times, tracks, start_s: float, window_s: float) -> float:
    """How far the scatterers' Doppler wanders within a window, over how far apart they are: lower is sharper.

    Each track gets a straight-line fit in the window (over a short time a ship's rotation makes each scatterer's
    Doppler a linear-FM chirp; Zhou et al.). The wander is the median chirp times the window plus the median
    residual; the spread is the standard deviation of the scatterers' mean Doppler, which grows with the rotation
    across the line of sight and so with cross-range resolution.
    """
    m = (times >= start_s) & (times < start_s + window_s)
    tt, dd = times[m], tracks[m]
    if len(tt) < 4:
        return float("inf")
    fits = [np.polyfit(tt, dd[:, j], 1) for j in range(dd.shape[1])]
    chirp = np.median([abs(f[0]) for f in fits])
    resid = np.median([np.median(np.abs(dd[:, j] - np.polyval(f, tt))) for j, f in enumerate(fits)])
    spread = float(np.std(dd.mean(axis=0))) + 1e-9
    return float((chirp * window_s + resid) / spread)


def window_scores(e: Echoes, window_s: float, step_s: float = 0.25, tracks=None) -> dict:
    """Score every candidate imaging window two ways: ``steady`` (:func:`steadiness`, lower is better) and
    ``contrast`` (of the image formed over the window, higher is better)."""
    t, d, _ = doppler_tracks(e) if tracks is None else tracks
    starts = np.arange(0.0, e.times[-1] - window_s, step_s)
    steady = np.array([steadiness(t, d, s, window_s) for s in starts])
    con = np.array([contrast(image(e, s, window_s)[0]) for s in starts])
    return dict(starts=starts, steady=steady, contrast=con)


def truth_variation(motion: Motion, u, start_s: float, window_s: float, dt: float = 0.01) -> tuple[float, float]:
    """From the known motion: how much the rotation across the line of sight changes in the window, over its mean
    (small is sharp), and the angle it sweeps in degrees (large is fine cross-range resolution)."""
    t = np.arange(start_s, start_s + window_s, dt)
    w = effective_rotation(motion, u, t)
    mean = w.mean(axis=0)
    return float(np.linalg.norm(w - mean, axis=1).mean() / np.linalg.norm(mean)), float(np.degrees(np.linalg.norm(mean) * window_s))


def flashes(e: Echoes, frac: float = 0.5, max_hz: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    """Times (s) and powers of a rotating antenna's flashes: the pulses whose strongest range cell is at least
    ``frac`` of the brightest, one per quarter of the shortest turn considered (``1 / max_hz``)."""
    env = (np.abs(e.data) ** 2).max(axis=1)
    gap = max(1, int(e.radar.prf_hz / max_hz / 4))
    order = np.argsort(env)[::-1]
    picks: list[int] = []
    for i in order:
        if env[i] < frac * env[order[0]]:
            break
        if all(abs(i - j) > gap for j in picks):
            picks.append(int(i))
    picks.sort()
    return e.times[picks], env[picks]


def rotation_spectrum(e: Echoes, min_hz: float = 0.15, max_hz: float = 1.5, harmonics: int = 5, frac: float = 0.5,
                      step_hz: float = 0.001) -> tuple[np.ndarray, np.ndarray]:
    """How well each rotation rate fits the flash times: candidate rates (Hz; the default spans 9 to 90 rpm) and a score
    from 0 to 1.

    A flat antenna face is a mirror that flashes once a turn as it sweeps past the radar, far brighter than any single
    part of the hull. The flashes found by :func:`flashes` are treated as a spike train; the score at rate ``f`` is the
    power of that train at ``f`` and its first ``harmonics`` multiples (a periodogram of the spike times).
    """
    t, w = flashes(e, frac, max_hz)
    f = np.arange(min_hz, max_hz + step_hz / 2, step_hz)
    score = np.zeros_like(f)
    for k in range(1, harmonics + 1):
        score += np.abs(np.exp(2j * np.pi * k * f[:, None] * t[None, :]) @ w) ** 2
    return f, score / score.max()


def rotation_rate(e: Echoes, min_hz: float = 0.15, max_hz: float = 1.5, harmonics: int = 5, frac: float = 0.5) -> float:
    """How fast a rotating antenna on the ship turns, in revolutions per second: the best fit of :func:`rotation_spectrum`.

    With only two flashes every multiple of ``1 / gap`` fits equally; the slowest is taken, as it is when any slower rate
    scores within 2 % of the best. Returns 0 with fewer than two flashes.
    """
    t, _ = flashes(e, frac, max_hz)
    if len(t) < 2:
        return 0.0
    f, score = rotation_spectrum(e, min_hz, max_hz, harmonics, frac)
    return float(f[np.argmax(score >= 0.98)])
