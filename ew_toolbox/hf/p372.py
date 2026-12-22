"""HF radio noise by place, month and time of day: ITU-R P.372 as VOACAP computes it.

Atmospheric noise (lightning, carried round the world by the ionosphere) is the dominant HF noise at night and
below about 10 MHz, and it varies by a factor of 1000 between a quiet polar site and the tropics. ITU-R P.372
gives it as maps of F_am, the median noise factor at 1 MHz, for each season and each four-hour block of local
time, and curves that carry it to other frequencies. This module evaluates those maps and curves as VOACAP does
(routines NOISY, GENFAM, ANOIS1 and GENOIS of the US Government's VOACAP, NTIA/ITS, public domain), with:

* **F_am at 1 MHz** from a double Fourier series in latitude and longitude, one per month and time block;
* **frequency dependence** (GENFAM) as a polynomial in log frequency whose coefficients depend on F_am, with
  the upper and lower deciles D_u, D_l of the noise from the same tables;
* **local time** interpolated linearly between the centres of the two nearest four-hour blocks;
* **galactic** noise 52 - 23 log f, dropped when the frequency is at or below foF2 (it cannot get down
  through the ionosphere);
* **man-made** noise from P.372's environment lines;
* the three combined by Spaulding's lognormal power sum (ITS Report 87-212, with the 2007 Caruana change
  that VOACAP uses), which gives the median of the total, not just the power sum of the medians.

The coefficients in ``data/p372_noise.npz`` are VOACAP's ``coeffMM.asc`` noise arrays (FAKP, FAKABP, FAM, DUD),
repacked without change from the voacapl distribution. The tests check the result against VOACAP's own output
for its bundled test circuit.

References: ITU-R P.372-16 (2022) "Radio noise". Spaulding, A. D. & Stewart, F. G. (1987) "An updated noise
model for use in IONCAP", NTIA Report 87-212. Lane, G. (2001) "Signal-to-noise predictions using VOACAP",
Rockwell Collins (VOACAP's documentation).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

_DATA = Path(__file__).resolve().parent.parent / "data" / "p372_noise.npz"

# P.372 man-made noise lines: F_a = c - d log10(f_MHz), and VOACAP's names for them
MAN_MADE = {
    "business": (76.8, 27.7),
    "industrial": (76.8, 27.7),
    "residential": (72.5, 27.7),
    "rural": (67.2, 27.7),
    "quiet rural": (53.6, 28.6),
    "remote": (53.6, 28.6),
}

_DFAC, _BFAC, _CFAC = 7.87384, 30.99872, 5.56765
_DB = 4.34294   # 10 / ln 10


@lru_cache(maxsize=1)
def _coef() -> dict:
    with np.load(_DATA) as z:
        return {k: z[k] for k in z.files}


def fam_1mhz(lat_deg, lon_deg, month: int, block: int):
    """Median atmospheric F_am at 1 MHz (dB above kT0B) for a month (1-12) and local-time block (1-6, centred
    on 02, 06, ..., 22 h): VOACAP's NOISY."""
    c = _coef()
    p = c["fakp"][month - 1][:, :, block - 1]          # (29, 16)
    alf, bet = c["fakabp"][month - 1][:, block - 1]
    lat = np.asarray(lat_deg, dtype=float)
    ceg = np.mod(np.asarray(lon_deg, dtype=float), 360.0)
    q = 0.0087266466 * ceg
    k = np.arange(1, 16)
    sx = np.sin(np.multiply.outer(q, k))               # (..., 15)
    zz = sx @ p[:, :15].T + p[:, 15]                  # (..., 29)
    q2 = 0.01745329252 * (lat + 90.0)
    j = np.arange(1, 30)
    r = (np.sin(np.multiply.outer(q2, j)) * zz).sum(axis=-1)
    return r + alf + bet * q2


def _genfam(lat, block: int, f_mhz, z, month: int):
    """F_a at ``f_mhz`` from F_am ``z``, and the deciles D_u, D_l: VOACAP's GENFAM."""
    c = _coef()
    lat = np.asarray(lat, dtype=float)
    ibk = np.where(lat < 0.0, block - 1 + 6, block - 1)
    fam = c["fam"][month - 1][:, ibk]                  # (14, ...)
    dud = c["dud"][month - 1][:, ibk, :]               # (5, ..., 5)
    f = np.asarray(f_mhz, dtype=float)
    x = np.log10(f)

    def poly(u):
        pz = u * fam[0] + fam[1]
        px = u * fam[7] + fam[8]
        for i in range(2, 7):
            pz = u * pz + fam[i]
            px = u * px + fam[i + 7]
        return pz, px

    pz, px = poly(-0.75)
    cz = 2.0 * z - (z * pz + px)
    pz, px = poly((8.0 * 2.0 ** x - 11.0) / 4.0)
    fa = cz * pz + px
    xd = np.where(f > 20.0, np.log10(20.0), x)
    v = []
    for i in range(5):
        xi = np.where(f > 10.0, 1.0, xd) if i == 4 else xd
        y = dud[0, ..., i]
        for jj in range(1, 5):
            y = y * xi + dud[jj, ..., i]
        v.append(y)
    return fa, v[0], v[1]


def _blocks(local_hour):
    """VOACAP's ANOIS1: the block the hour is in, the neighbouring block to interpolate toward, and the weight."""
    cc = np.mod(np.asarray(local_hour, dtype=float), 24.0)
    kj = np.where(cc >= 22.0, 6, (cc / 4.0).astype(int) + 1)
    tm = 4 * kj - 2
    jk = np.where(cc < tm, kj - 1, np.where(cc > tm, kj + 1, kj))
    jk = np.where(jk <= 0, 6, np.where(jk > 6, 1, jk))
    return kj, jk, np.abs(cc - tm) / 4.0


@dataclass
class Noise:
    """Median noise factors in dB above kT0B (F_a), and the total's deciles."""

    atmospheric: np.ndarray
    galactic: np.ndarray        # -inf where it cannot get through the ionosphere
    man_made: np.ndarray
    total: np.ndarray           # median of the lognormal sum
    upper_decile_db: np.ndarray
    lower_decile_db: np.ndarray

    def dbw_hz(self):
        """Total median noise power in a 1 Hz bandwidth, dBW (VOACAP's 'N DBW')."""
        return self.total - 204.0


def atmospheric_fa_db(f_mhz, lat_deg, lon_deg, month: int, local_hour):
    """Median atmospheric F_a at ``f_mhz`` (scalar or array) for one place, month and local time, with its
    upper and lower deciles (dB)."""
    f = np.minimum(np.asarray(f_mhz, dtype=float), 55.0)
    kj, jk, w = _blocks(local_hour)
    kj, jk, w = int(kj), int(jk), float(w)
    a1 = fam_1mhz(lat_deg, lon_deg, month, kj)
    a2 = fam_1mhz(lat_deg, lon_deg, month, jk)
    fa1, du1, dl1 = _genfam(lat_deg, kj, f, a1, month)
    fa2, du2, dl2 = _genfam(lat_deg, jk, f, a2, month)
    return fa1 + (fa2 - fa1) * w, du1 + (du2 - du1) * w, dl1 + (dl2 - dl1) * w


def noise(f_mhz, lat_deg: float, lon_deg: float, month: int, local_hour: float, environment="rural",
          fo_mhz: float = 0.0) -> Noise:
    """All three sources at a receiver and their median total (Spaulding's lognormal power sum, as VOACAP).

    ``environment`` is a P.372 line name or a number: the man-made noise in dBW per Hz at 3 MHz, VOACAP's
    SYSTEM-card convention (e.g. 145 for -145 dBW/Hz, the residential line). ``fo_mhz`` is foF2 over the
    receiver: galactic noise is left out at and below it.
    """
    f = np.atleast_1d(np.asarray(f_mhz, dtype=float))
    atn, dua, dla = atmospheric_fa_db(f, lat_deg, lon_deg, month, local_hour)
    gal = 52.0 - 23.0 * np.log10(f)
    gal_on = f > fo_mhz
    if isinstance(environment, str):
        cc, dd = MAN_MADE[environment]
        man = cc - dd * np.log10(f)
    else:
        man = 204.0 - float(environment) + 13.22 - 27.7 * np.log10(f)

    def moments(med, du, dl):
        au = np.exp((du / _DFAC) ** 2 + med / _DB)
        al = np.exp((dl / _DFAC) ** 2 + med / _DB)
        return au, au * au * (np.exp(du * du / _BFAC) - 1.0), al, al * al * (np.exp(dl * dl / _BFAC) - 1.0)

    au1, vu1, al1, vl1 = moments(atn, dua, dla)
    au2, vu2, al2, vl2 = moments(gal, 2.0, 2.0)
    au2, vu2, al2, vl2 = (np.where(gal_on, v, 0.0) for v in (au2, vu2, al2, vl2))
    au3, vu3, al3, vl3 = moments(man, 9.7, 6.0)
    au, vu, al, vl = au1 + au2 + au3, vu1 + vu2 + vu3, al1 + al2 + al3, vl1 + vl2 + vl3
    sigu = np.log(1.0 + vu / (au * au))
    sigl = np.log(1.0 + vl / (al * al))
    simple = _DB * np.log(10 ** (atn / 10) + np.where(gal_on, 10 ** (gal / 10), 0.0) + 10 ** (man / 10))
    big = ~((dua <= 12.0) & (dla <= 12.0))            # the 2007 change: limit Spaulding where it misbehaves
    lim_u = 2.0 * (np.log(au) - simple / _DB)
    lim_l = 2.0 * (np.log(al) - simple / _DB)
    sigu = np.where(big & (sigu > lim_u) & (lim_u > 0), lim_u, sigu)
    sigl = np.where(big & (sigl > lim_l) & (lim_l > 0), lim_l, sigl)
    total = _DB * (np.log(au) - sigu / 2.0)
    scalar = np.ndim(f_mhz) == 0

    def out(v):
        v = np.asarray(v, dtype=float)
        return float(v[0]) if scalar else v

    return Noise(out(atn), out(np.where(gal_on, gal, -np.inf)), out(man), out(total),
                 out(_CFAC * np.sqrt(sigu)), out(_CFAC * np.sqrt(sigl)))


def world_map(f_mhz: float, month: int, ut_hour: float, step_deg: float = 3.0):
    """Atmospheric F_a over the world at one UT (local time follows longitude). Returns (lat, lon, F_a)."""
    lat = np.arange(-87.0, 87.0 + 1e-9, step_deg)
    lon = np.arange(-180.0, 180.0 + 1e-9, step_deg)
    out = np.zeros((lat.size, lon.size))
    for j, lo in enumerate(lon):
        hour = (ut_hour + lo / 15.0) % 24.0
        for i, la in enumerate(lat):
            out[i, j] = atmospheric_fa_db(f_mhz, la, lo, month, hour)[0]
    return lat, lon, out


def plot_world(f_mhz: float, month: int, ut_hour: float, mark=None):
    """Atmospheric noise at ``f_mhz`` over the world: the thunderstorm regions on the night side stand out."""
    import matplotlib.pyplot as plt

    from .area import world_outlines

    lat, lon, fa = world_map(f_mhz, month, ut_hour)
    fig, ax = plt.subplots(figsize=(10, 5.2), constrained_layout=True)
    cs = ax.contourf(lon, lat, fa, levels=np.arange(np.floor(fa.min() / 5) * 5, fa.max() + 5, 5), cmap="magma")
    fig.colorbar(cs, ax=ax, label=f"atmospheric F_a at {f_mhz:g} MHz, dB above kT0B", shrink=0.9)
    for ring in world_outlines():
        ax.plot(ring[:, 0], ring[:, 1], color="#ffffff", lw=0.4, alpha=0.7)
    if mark is not None:
        ax.plot(mark[1], mark[0], marker="o", ms=6, mfc="white", mec="black")
    ax.set_xlim(-180, 180)
    ax.set_ylim(lat[0], lat[-1])
    ax.set_xlabel("Longitude, deg")
    ax.set_ylabel("Latitude, deg")
    months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    ax.set_title(f"ITU-R P.372 atmospheric noise (VOACAP's maps), {months[month - 1]}, {ut_hour:g} UT", fontsize=10)
    return fig


# ---------------------------------------------------------------------------
# VOACAP's excess system loss and its deciles (SYSSY)
# ---------------------------------------------------------------------------

def geomagnetic_latitude(lat_deg, lon_deg, when=2025.0):
    """Dipole (geomagnetic) latitude in degrees, from the first-degree IGRF-14 coefficients."""
    from .. import geomag

    g, h = geomag.coefficients(geomag.decimal_year(when))
    g10, g11, h11 = g[1, 0], g[1, 1], h[1, 1]
    b0 = np.sqrt(g10 ** 2 + g11 ** 2 + h11 ** 2)
    pole_colat = np.arccos(-g10 / b0)                  # the boreal geomagnetic pole
    pole_lon = np.arctan2(-h11, -g11)
    la, lo = np.radians(lat_deg), np.radians(lon_deg)
    s = np.sin(la) * np.cos(pole_colat) + np.cos(la) * np.sin(pole_colat) * np.cos(lo - pole_lon)
    return np.degrees(np.arcsin(np.clip(s, -1.0, 1.0)))


def excess_loss(gm_lat_deg, local_hour, month: int, path_km: float):
    """VOACAP's excess system loss at a control point (median, lower and upper decile, dB): the part of the path
    loss that ray theory and absorption leave out, from measurements, by geomagnetic latitude (5 degree bands
    from 40 to 80) and three-hour block of local time. Paths over 2500 km use the long-path set."""
    s = _coef()["sys"][month - 1]
    g = np.abs(np.asarray(gm_lat_deg, dtype=float))
    kj = np.clip(((g - 40.0) / 5.0 + 1.5).astype(int), 1, 9)
    j = (np.asarray(local_hour, dtype=float) + 0.5).astype(int)
    lj = (j / 3.0 + 0.67).astype(int)
    lj = np.where(lj < 1, 8, lj)
    lol = lj + np.where(np.asarray(gm_lat_deg) < 0, 8, 0)
    nn = 5 if path_km > 2500.0 else 2
    return s[kj - 1, lol - 1, nn - 1], s[kj - 1, lol - 1, nn - 2], s[kj - 1, lol - 1, nn]
