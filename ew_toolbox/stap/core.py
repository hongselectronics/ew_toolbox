"""Space-time adaptive processing (STAP) for an airborne GMTI radar.

A side-looking airborne radar sees the ground's echo spread in Doppler by its own motion: a ground patch at
azimuth ``az`` off broadside returns at the spatial frequency ``theta = (d / lambda) sin(az)`` across the array
and the Doppler ``f = (2 v / lambda) sin(az)``. The clutter lies on a ridge ``f / PRF = beta theta`` in the
angle-Doppler plane, with ``beta = 2 v T / d``. A slow target sits close to that ridge, inside the mainbeam
clutter's Doppler spread, where Doppler filtering alone cannot see it. STAP weights the ``N`` channels and ``M``
pulses together, ``w = R^-1 s``, and places a null along the ridge while keeping gain at the target's angle and
Doppler.

This module builds the space-time covariance of clutter (with intrinsic clutter motion), barrage jamming and
noise for a uniform line array (:func:`covariance`), and computes:

* the clutter's eigenvalues and Brennan's rule for their number, ``N + (M - 1) beta`` (:func:`brennan_rank`);
* the SINR loss of the optimum processor against Doppler at the look angle (:func:`sinr_loss`), and of reduced
  processors: Doppler filtering with a fixed beam, displaced phase centre antenna (DPCA), and factored
  post-Doppler STAP (adapting the channels in each Doppler bin alone, :func:`factored_weights`);
* the minimum detectable velocity, where the SINR loss climbs back above a limit (:func:`mdv`);
* sample-matrix inversion from ``K`` training range cells (:func:`smi_weights`), whose average loss follows
  Reed, Mallett and Brennan, ``(K + 2 - NM) / (K + 1)``;
* data cubes of clutter, jamming and noise with a moving target, to form a GMTI range-Doppler map (:func:`cube`).

References
----------
* J. Ward, *Space-Time Adaptive Processing for Airborne Radar*, MIT Lincoln Laboratory Technical Report 1015,
  1994 (public release). The clutter model, Brennan's rule, the reduced-dimension processors.
* W. L. Melvin, "A STAP overview," *IEEE Aerosp. Electron. Syst. Mag.*, 19(1), 19-35, 2004.
* I. S. Reed, J. D. Mallett and L. E. Brennan, "Rapid convergence rate in adaptive arrays," *IEEE Trans. AES*,
  10(6), 853-863, 1974.
* M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014, chapter 9.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

C = 299_792_458.0


@dataclass(frozen=True)
class Radar:
    """A side-looking airborne pulse-Doppler radar with a uniform line array along the flight path."""

    n: int = 8                       # channels (array columns)
    m: int = 10                      # pulses in the coherent interval
    freq_hz: float = 450e6
    prf_hz: float = 300.0
    speed_ms: float = 50.0
    spacing_m: float | None = None   # default: half a wavelength
    cnr_db: float = 40.0             # clutter-to-noise ratio per element and pulse
    jnr_db: float = 0.0              # per jammer, per element (0 or less: no jammer when jammers is empty)
    jammers_deg: tuple = ()
    icm_sigma_v: float = 0.0         # intrinsic clutter motion: rms velocity of the ground scatterers (m/s)
    crab_deg: float = 0.0            # array axis turned off the velocity vector
    patches: int = 361               # clutter patches round the range ring
    backlobe_db: float = -30.0       # element pattern behind the array

    @property
    def wavelength(self) -> float:
        return C / self.freq_hz

    @property
    def d(self) -> float:
        return self.wavelength / 2 if self.spacing_m is None else self.spacing_m

    @property
    def beta(self) -> float:
        """Clutter ridge slope: half-wavelengths the platform moves between pulses, per element spacing."""
        return 2 * self.speed_ms / self.prf_hz / self.d

    def dpca(self) -> "Radar":
        """The same radar with the PRF that makes beta 1 (the platform moves half an element spacing a pulse)."""
        return replace(self, prf_hz=2 * self.speed_ms / self.d)


def spatial(r: Radar, az_rad) -> np.ndarray:
    """Spatial steering vectors (n,) or (n, k) for azimuths off broadside."""
    th = np.asarray(az_rad, float)
    phase = 2 * np.pi * r.d / r.wavelength * np.sin(th)
    return np.exp(1j * np.multiply.outer(np.arange(r.n), phase))


def temporal(r: Radar, doppler_hz) -> np.ndarray:
    """Temporal steering vectors (m,) or (m, k) for Dopplers in Hz."""
    f = np.asarray(doppler_hz, float) / r.prf_hz
    return np.exp(2j * np.pi * np.multiply.outer(np.arange(r.m), f))


def steering(r: Radar, az_rad: float, doppler_hz: float) -> np.ndarray:
    """Space-time steering vector, pulse-major (the channels of pulse 0, then pulse 1, ...)."""
    return np.kron(temporal(r, doppler_hz), spatial(r, az_rad))


def radial_speed_to_doppler(r: Radar, v_ms) -> np.ndarray:
    return 2 * np.asarray(v_ms, float) / r.wavelength


def clutter_covariance(r: Radar) -> np.ndarray:
    """Clutter covariance (nm, nm) of one range ring at the horizon (elevation 0), patches evenly in azimuth.

    Each patch has an element-pattern gain of ``cos(az)`` in front of the array and ``backlobe_db`` behind it, scaled
    so the clutter-to-noise ratio per element and pulse is ``cnr_db``. Its Doppler is set by the velocity
    vector; the array is turned ``crab_deg`` from it. Intrinsic clutter motion multiplies the covariance by a
    Gaussian temporal taper (Billingsley's Gaussian approximation, as in Ward, section 2.6.2).
    """
    az = np.linspace(-np.pi, np.pi, r.patches, endpoint=False)
    gain = np.where(np.cos(az) > 0, np.abs(np.cos(az)), 10 ** (r.backlobe_db / 20) * np.abs(np.cos(az)))
    pw = gain ** 2
    pw = pw / pw.sum() * 10 ** (r.cnr_db / 10)
    look = az - np.radians(r.crab_deg)                 # angle off the array's broadside
    dop = 2 * r.speed_ms / r.wavelength * np.sin(az)   # set by the velocity, along the flight path
    a = spatial(r, look)
    b = temporal(r, dop)
    v = (b[:, None, :] * a[None, :, :]).reshape(r.n * r.m, -1)
    rc = (v * pw) @ v.conj().T
    if r.icm_sigma_v > 0:
        lag = np.subtract.outer(np.arange(r.m), np.arange(r.m)) / r.prf_hz
        taper = np.exp(-0.5 * (4 * np.pi * r.icm_sigma_v * lag / r.wavelength) ** 2)
        rc = rc * np.kron(taper, np.ones((r.n, r.n)))
    return rc


def jammer_covariance(r: Radar) -> np.ndarray:
    """Barrage noise jammers: coherent across the channels, white from pulse to pulse."""
    out = np.zeros((r.n * r.m,) * 2, complex)
    for az in r.jammers_deg:
        a = spatial(r, np.radians(az))
        out += 10 ** (r.jnr_db / 10) * np.kron(np.eye(r.m), np.outer(a, a.conj()))
    return out


def covariance(r: Radar) -> np.ndarray:
    """Interference plus noise covariance (noise power 1)."""
    return clutter_covariance(r) + jammer_covariance(r) + np.eye(r.n * r.m)


def brennan_rank(r: Radar) -> float:
    """Brennan's rule for the number of clutter eigenvalues above noise: ``N + (M - 1) beta``."""
    return r.n + (r.m - 1) * r.beta


def clutter_rank(r: Radar, above_db: float = 10.0) -> int:
    """Eigenvalues of the clutter covariance more than ``above_db`` over the noise."""
    ev = np.linalg.eigvalsh(clutter_covariance(r))
    return int(np.sum(ev > 10 ** (above_db / 10)))


def dopplers(r: Radar, k: int = 241) -> np.ndarray:
    """Doppler grid over one PRF, centred on zero (Hz)."""
    return np.linspace(-r.prf_hz / 2, r.prf_hz / 2, k)


def sinr_loss(r: Radar, w_fn=None, az_deg: float = 0.0, dop=None, cov=None) -> np.ndarray:
    """SINR loss (linear, at most 1) against Doppler at azimuth ``az_deg``: the SINR the weights reach, over the
    noise-only SINR ``NM``. ``w_fn(s)`` gives the weights for steering vector ``s``; by default the optimum ``R^-1 s``."""
    dop = dopplers(r) if dop is None else np.asarray(dop, float)
    rr = covariance(r) if cov is None else cov
    rinv = np.linalg.inv(rr)
    out = np.empty(len(dop))
    nm = r.n * r.m
    for i, f in enumerate(dop):
        s = steering(r, np.radians(az_deg), f)
        if w_fn is None:
            out[i] = np.real(s.conj() @ rinv @ s) / nm
        else:
            w = w_fn(s, f)
            out[i] = abs(w.conj() @ s) ** 2 / np.real(w.conj() @ rr @ w) / nm
    return out


def conventional_weights(r: Radar, az_deg: float = 0.0, taper_db: float = 60.0, spatial_db: float = 40.0):
    """A fixed beam at ``az_deg`` (Chebyshev, ``spatial_db``) and a Chebyshev Doppler filter (``taper_db``): no adaptation."""
    from ..array.core import chebyshev

    tw = chebyshev(r.m, taper_db) if r.m > 2 else np.ones(r.m)
    tc = chebyshev(r.n, spatial_db) if r.n > 2 else np.ones(r.n)

    def w_fn(s, f):
        return np.kron(tw * temporal(r, f), tc * spatial(r, np.radians(az_deg)))
    return w_fn


def dpca_weights(r: Radar, az_deg: float = 0.0):
    """Two-pulse DPCA: channel ``n + 1`` on pulse ``k`` minus channel ``n`` on pulse ``k + 1``, then a beam and a
    Doppler filter over the differences. When ``beta`` is 1 the platform carries channel ``n`` in one pulse to
    where channel ``n + 1`` was, the clutter in the two is identical and cancels; otherwise it does not."""
    a = spatial(r, np.radians(az_deg))

    def w_fn(s, f):
        w = np.zeros((r.m, r.n), complex)
        ts = temporal(r, f)
        for k in range(r.m - 1):
            c = ts[k] * a[:-1]
            w[k, 1:] += c
            w[k + 1, :-1] -= c
        return w.ravel()
    return w_fn


def post_doppler_transform(r: Radar, doppler_hz: float, bins: int = 3, taper_db: float = 0.0) -> np.ndarray:
    """(nm, bins n) matrix: ``bins`` adjacent Doppler filters, centred on ``doppler_hz`` and a bin (PRF / M) apart, each
    applied to every channel. ``taper_db`` > 0 tapers them (Chebyshev)."""
    from ..array.core import chebyshev

    tw = chebyshev(r.m, taper_db) if (taper_db and r.m > 2) else np.ones(r.m)
    cols = [np.kron((tw * temporal(r, doppler_hz + k * r.prf_hz / r.m))[:, None], np.eye(r.n))
            for k in range(-(bins // 2), bins // 2 + 1)]
    return np.hstack(cols)


def post_doppler_weights(r: Radar, bins: int = 3, taper_db: float = 0.0, cov=None):
    """Post-Doppler STAP (Ward's mDT, also called extended factored): Doppler filter every channel, then adapt the
    channels of ``bins`` adjacent Doppler bins together, ``bins N`` degrees of freedom instead of ``NM``.

    With ``bins = 1`` (factored, 1DT) a bin's clutter arrives from every angle its Doppler filter's mainlobe and
    sidelobes cover, more directions than ``N`` channels can null; adding the neighbouring bins lets the weights
    shape the Doppler response too, and three bins come within a couple of dB of the full processor.
    """
    rr = covariance(r) if cov is None else cov

    def w_fn(s, f):
        t = post_doppler_transform(r, f, bins, taper_db)
        wd = np.linalg.solve(t.conj().T @ rr @ t, t.conj().T @ s)
        return t @ wd
    return w_fn


def factored_weights(r: Radar, cov=None, taper_db: float = 60.0):
    """Factored post-Doppler STAP (1DT): :func:`post_doppler_weights` with one bin and a 60 dB Chebyshev filter."""
    return post_doppler_weights(r, 1, taper_db, cov)


def mdv(r: Radar, loss_db, dop, limit_db: float = -5.0) -> float:
    """Minimum detectable radial speed (m/s): the smallest |Doppler| from the clutter notch at which the SINR loss is
    better than ``limit_db``, on the positive side."""
    loss_db = np.asarray(loss_db)
    dop = np.asarray(dop)
    pos = (dop > 0) & (loss_db > limit_db)
    if not pos.any():
        return np.inf
    return float(dop[pos].min() * r.wavelength / 2)


def smi_weights(training: np.ndarray, s: np.ndarray, loading: float = 0.0) -> np.ndarray:
    """Sample-matrix-inversion weights from ``training`` snapshots (nm, K): ``(R_hat + loading I)^-1 s``."""
    k = training.shape[1]
    rh = training @ training.conj().T / k
    if loading:
        rh = rh + loading * np.eye(len(rh))
    return np.linalg.solve(rh, s)


def draw(r: Radar, k: int, cov=None, rng=None) -> np.ndarray:
    """``k`` independent snapshots (nm, k) of interference and noise with covariance ``cov``."""
    rng = np.random.default_rng(rng)
    rr = covariance(r) if cov is None else cov
    lchol = np.linalg.cholesky(rr + 1e-9 * np.eye(len(rr)))
    z = (rng.standard_normal((len(rr), k)) + 1j * rng.standard_normal((len(rr), k))) / np.sqrt(2)
    return lchol @ z


def cube(r: Radar, ranges: int = 120, targets=(), cov=None, rng=None) -> np.ndarray:
    """A data cube (range cells, nm) of interference and noise, with targets added as ``(cell, az_deg, speed_ms, snr_db)``
    (SNR per element and pulse). Every range cell's interference is independent with the same covariance."""
    x = draw(r, ranges, cov, rng).T.copy()
    for cell, az, v, snr in targets:
        x[cell] += 10 ** (snr / 20) * steering(r, np.radians(az), radial_speed_to_doppler(r, v))
    return x


def range_doppler(r: Radar, x: np.ndarray, mode: str = "stap", az_deg: float = 0.0, guard: int = 2,
                  train: int | None = None, dop=None, loading_db: float = 0.0, bins: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Output power (range cells, Dopplers) from a cube, with weights per Doppler.

    ``mode`` is ``conventional`` (fixed beam and Doppler filter), ``post-doppler`` (``bins`` adjacent bins,
    :func:`post_doppler_weights`) or ``stap`` (full ``NM``). For the adaptive modes the covariance of each cell is
    estimated from ``train`` cells either side (default ``NM`` each side, so up to ``2 NM`` in all), skipping
    ``guard`` cells round the cell under test. Each output is normalised
    by the noise it would pass, ``w^H w``, so the map reads in SNR.
    """
    dop = np.linspace(-r.prf_hz / 2, r.prf_hz / 2, 4 * r.m + 1)[:-1] if dop is None else np.asarray(dop, float)
    nc, nm = x.shape
    train = nm if train is None else train
    out = np.zeros((nc, len(dop)))
    load = 10 ** (loading_db / 10)
    s_all = [steering(r, np.radians(az_deg), f) for f in dop]
    if mode == "conventional":
        fn = conventional_weights(r, az_deg)
        for j, f in enumerate(dop):
            w = fn(s_all[j], f)
            out[:, j] = np.abs(x.conj() @ w) ** 2 / np.real(w.conj() @ w)
        return out, dop
    for c in range(nc):
        idx = [i for i in range(c - guard - train, c + guard + train + 1)
               if abs(i - c) > guard and 0 <= i < nc]
        z = x[idx].T                                           # (nm, K)
        rh = z @ z.conj().T / z.shape[1] + load * np.eye(nm)
        if mode == "stap":
            rinv = np.linalg.inv(rh)
            for j in range(len(dop)):
                w = rinv @ s_all[j]
                out[c, j] = abs(w.conj() @ x[c]) ** 2 / np.real(w.conj() @ w)
        else:
            for j, f in enumerate(dop):
                t = post_doppler_transform(r, f, bins)
                wd = np.linalg.solve(t.conj().T @ rh @ t, t.conj().T @ s_all[j])
                w = t @ wd
                out[c, j] = abs(w.conj() @ x[c]) ** 2 / np.real(w.conj() @ w)
    return out, dop
