"""Figures for terrain: a path profile with its Fresnel zone, and a map of what a site can see."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .model import Clearance, Terrain, Viewshed

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
GROUND, RAY, ZONE, BLOCK = "#b08d57", "#1f77b4", "#9ecae1", "#d62728"


def _style(ax):
    ax.grid(color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors=INK2, labelsize=8)


def plot_profile(c: Clearance, ax=None, title: str | None = None):
    """Ground along the path (with the Earth's bulge added), the straight ray and its first Fresnel zone."""
    ax = ax or plt.subplots(figsize=(8, 3.6), facecolor="white")[1]
    surface = c.ground_m + c.bulge_m
    ax.fill_between(c.d_km, surface.min() - 30, surface, color=GROUND, alpha=0.55, lw=0, label="ground on a 4/3 Earth")
    ax.fill_between(c.d_km, c.ray_m - c.fresnel_m, c.ray_m + c.fresnel_m, color=ZONE, alpha=0.5, lw=0,
                    label="first Fresnel zone")
    ax.plot(c.d_km, c.ray_m, color=RAY, lw=1.5, label="straight ray")
    i = c.index
    ax.plot([c.d_km[i]] * 2, [surface[i], c.ray_m[i]], color=BLOCK if not c.visible else INK2, lw=1.4)
    ax.plot(c.d_km[i], surface[i], "v", color=BLOCK if not c.visible else INK2, ms=7,
            label=f"dominant ridge at {c.d_km[i]:.1f} km")
    verdict = ("line of sight" if c.visible else "blocked") + f": ray {abs(c.clearance_m):.0f} m " + (
        "above" if c.clearance_m >= 0 else "below") + f" the ridge ({c.fresnel_fraction:+.1f} Fresnel radii), " \
        f"knife-edge loss {c.loss_db:.1f} dB at {c.f_mhz:g} MHz"
    ax.set(xlabel="distance along the path (km)", ylabel="height (m)", xlim=(c.d_km[0], c.d_km[-1]),
           ylim=(surface.min() - 30, max(surface.max(), c.ray_m.max() + c.fresnel_m.max()) + 40))
    ax.set_title(title or verdict, fontsize=9.5, loc="left")
    ax.legend(fontsize=7.5, loc="lower right", ncol=2)
    _style(ax)
    return ax


def plot_viewshed(terrain: Terrain, vs: Viewshed, ax=None, path=None, title: str | None = None):
    """Shaded terrain with the ground in view of the site left clear and the rest greyed out.

    ``path`` is an optional ((lat, lon), (lat, lon)) pair drawn as a line, for the profile's path.
    """
    ax = ax or plt.subplots(figsize=(6.4, 6), facecolor="white")[1]
    w, e, s, n = terrain.extent
    im = ax.imshow(terrain.z, origin="lower", extent=(w, e, s, n), cmap="terrain", aspect="auto",
                   vmin=terrain.z.min() - 0.35 * np.ptp(terrain.z))
    lon = terrain.lon0 + terrain.dlon * np.arange(terrain.z.shape[1])
    lat = terrain.lat0 + terrain.dlat * np.arange(terrain.z.shape[0])
    inside, seen, _ = vs.lookup(*np.meshgrid(lat, lon, indexing="ij"))
    veil = np.zeros(terrain.z.shape + (4,))
    veil[..., :3] = 0.35
    veil[..., 3] = np.where(inside & ~seen, 0.62, 0.0)
    ax.imshow(veil, origin="lower", extent=(w, e, s, n), aspect="auto", interpolation="nearest")
    ring = np.linspace(0, 2 * np.pi, 241)
    rim_lat = vs.site[0] + vs.r_km[-1] / 111.195 * np.cos(ring)
    ax.plot(vs.site[1] + vs.r_km[-1] / 111.195 * np.sin(ring) / np.cos(np.radians(vs.site[0])), rim_lat, color=INK2, lw=0.8,
            ls=":")
    ax.plot(vs.site[1], vs.site[0], "^", color="white", mec=INK, ms=10, label=f"site, antenna {vs.site[2]:g} m up")
    if path is not None:
        (la1, lo1), (la2, lo2) = path
        ax.plot([lo1, lo2], [la1, la2], color=INK, lw=1.3, ls="--", label="path of the profile")
        ax.plot(lo2, la2, "*", color=BLOCK, mec="white", ms=13, label="emitter")
    ax.set(xlabel="longitude (deg)", ylabel="latitude (deg)", xlim=(w, e), ylim=(s, n))
    ax.set_aspect(1.0 / np.cos(np.radians((s + n) / 2)))
    ax.set_title(title or f"In view of the site: {vs.visible_fraction * 100:.0f} % of the ground within "
                 f"{vs.r_km[-1]:.0f} km (clear), the rest hidden (grey)", fontsize=9.5, loc="left")
    ax.legend(fontsize=7.5, loc="lower left")
    cb = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("ground height (m)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    ax.tick_params(colors=INK2, labelsize=8)
    return ax
