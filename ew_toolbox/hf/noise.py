"""External HF noise: the real noise floor of an HF radar.

At HF the receiver's own noise hardly matters; the floor is set by
atmospheric noise from lightning (propagated worldwide by the ionosphere),
galactic noise, and man-made noise. All are expressed as an external noise
factor F_a in dB above k T0 B.

* For a real place and month, ``external_noise_fa_db(..., lat_deg=, lon_deg=, month=)`` uses ITU-R P.372's
  world maps instead (:mod:`ew_toolbox.hf.p372`, checked against VOACAP); the rest of this note is the
  fallback used without a place.
* **Atmospheric** noise is a coarse digitization of Kolosov et al. (1987),
  Fig. 5.3 (summer, a mid-latitude European site, after CCIR Report 322):
  F_a against local time for 1-25 MHz. It is strongest at night and at low
  frequency. The values are read off a printed curve and are good to a few dB.
  They describe one site and season, not the whole globe.
* **Galactic** noise: ITU-R P.372, F_a = 52 - 23 log10 f. It only reaches
  the ground when f is above the ionosphere's critical frequency, so it is
  dropped below ``fo_mhz``.
* **Man-made** noise: ITU-R P.372 environment lines,
  F_a = c - d log10 f.

The total is the power sum. Use it to scale a calibrated SNR from one
frequency and hour to another.

References
----------
Kolosov, A. A. et al., *Over-the-Horizon Radar*, Artech House, 1987
(transl. W. F. Barton), ch. 5.
ITU-R Recommendation P.372, Radio noise.
"""

from __future__ import annotations

import numpy as np

# Kolosov et al. 1987, Fig. 5.3 (approximate digitization): F_a (dB above kT0B)
_ATM_HOURS = np.array([2.0, 6.0, 10.0, 15.0, 19.0, 23.0])
_ATM_FREQS = np.array([1.0, 5.0, 10.0, 15.0, 20.0, 25.0])
_ATM_FA = np.array([
    [74, 45, 40, 60, 62, 80],   # 1 MHz
    [57, 42, 31, 36, 48, 58],   # 5 MHz
    [43, 39, 31, 33, 41, 45],   # 10 MHz
    [30, 23, 26, 32, 33, 30],   # 15 MHz
    [20, 20, 20, 25, 20, 18],   # 20 MHz
    [10, 10, 15, 12, 10, 10],   # 25 MHz
], dtype=float)

MAN_MADE = {                    # ITU-R P.372: F_a = c - d log10(f_MHz)
    "business": (76.8, 27.7),
    "residential": (72.5, 27.7),
    "rural": (67.2, 27.7),
    "quiet rural": (53.6, 28.6),
}


def atmospheric_fa_db(f_mhz, hour: float = 12.0):
    """Atmospheric noise factor (dB) at local ``hour``, interpolated in hour (periodic) and log frequency."""
    f = np.clip(np.atleast_1d(np.asarray(f_mhz, dtype=float)), _ATM_FREQS[0], _ATM_FREQS[-1])
    hrs = np.r_[_ATM_HOURS - 24, _ATM_HOURS, _ATM_HOURS + 24]
    per_f = np.array([np.interp(hour % 24, hrs, np.tile(row, 3)) for row in _ATM_FA])
    out = np.interp(np.log10(f), np.log10(_ATM_FREQS), per_f)
    return out if np.ndim(f_mhz) else float(out[0])


def galactic_fa_db(f_mhz, fo_mhz: float = 0.0, width_mhz: float = 0.7):
    """ITU-R P.372 galactic noise, faded out (smoothly, over ~width_mhz) below the critical frequency fo."""
    f = np.asarray(f_mhz, dtype=float)
    reach = 1.0 / (1.0 + np.exp(-(f - fo_mhz) / width_mhz)) if fo_mhz > 0 else 1.0
    return 52.0 - 23.0 * np.log10(f) + 10 * np.log10(np.maximum(reach, 1e-12))


def man_made_fa_db(f_mhz, environment: str = "quiet rural"):
    c, d = MAN_MADE[environment]
    return c - d * np.log10(np.asarray(f_mhz, dtype=float))


def external_noise_fa_db(f_mhz, hour: float = 12.0, environment: str = "quiet rural", fo_mhz: float = 7.0,
                         lat_deg: float | None = None, lon_deg: float | None = None, month: int | None = None):
    """Total external noise factor (dB above kT0B).

    With ``lat_deg``, ``lon_deg`` and ``month`` it is ITU-R P.372 for that place and season, as VOACAP computes
    it (:mod:`ew_toolbox.hf.p372`; ``hour`` is local time there). Without them it is the power sum of the
    one-site atmospheric curve above, galactic and man-made noise.
    """
    if lat_deg is not None and lon_deg is not None and month is not None:
        from .p372 import noise

        return noise(f_mhz, lat_deg, lon_deg, month, hour, environment, fo_mhz).total
    parts = [atmospheric_fa_db(f_mhz, hour), galactic_fa_db(f_mhz, fo_mhz), man_made_fa_db(f_mhz, environment)]
    tot = 10 * np.log10(sum(10 ** (np.asarray(p) / 10) for p in parts))
    return tot if np.ndim(f_mhz) else float(tot)


def plot_noise(hours=(2, 12, 22), environment: str = "quiet rural", width_in: float = 7.5):
    """F_a vs frequency for a few local times, with the galactic and man-made lines."""
    import matplotlib.pyplot as plt

    from .plots import INK, INK2, _style
    f = np.logspace(np.log10(1.5), np.log10(30), 200)
    fig, ax = plt.subplots(figsize=(width_in, width_in * 0.6), facecolor="white")
    cols = plt.get_cmap("viridis")(np.linspace(0.1, 0.8, len(hours)))
    for h, c in zip(hours, cols):
        ax.plot(f, external_noise_fa_db(f, h, environment), color=c, lw=1.8, label=f"total, {h:02d}:00 local")
    ax.plot(f, man_made_fa_db(f, environment), color=INK2, lw=1, ls="--", label=f"man-made ({environment})")
    ax.plot(f, 52 - 23 * np.log10(f), color=INK2, lw=1, ls=":", label="galactic (reaches the ground above foF2)")
    ax.set_xscale("log")
    ax.set_xticks([2, 3, 5, 7, 10, 15, 20, 30])
    ax.set_xticklabels(["2", "3", "5", "7", "10", "15", "20", "30"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("frequency (MHz)")
    ax.set_ylabel("F_a (dB above kT0B)")
    ax.set_title("External HF noise: atmospheric (summer, mid-latitude) + galactic + man-made",
                 fontsize=10, loc="left", color=INK)
    ax.legend(fontsize=8, frameon=False)
    _style(ax)
    fig.tight_layout()
    return fig
