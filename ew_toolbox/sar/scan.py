"""Find emitters from interference stripes across many radar images of one area: ``ew-toolbox sar-rfi-scan``.

One stripe puts its emitter somewhere on a line across the swath (:mod:`ew_toolbox.sar.products`). Over a few
weeks an area is imaged a dozen times or more, from ascending and descending passes, and a radar that radiates
often leaves a stripe in many of them. Every ascending line crosses every descending one somewhere, so a crossing
alone means little; what marks an emitter is many lines, from different images, passing through one point.

:func:`candidates`:

1. crosses every stripe line with every line from another image at least ``min_angle`` away in direction (the
   crossing has to fall on both lines, allowing ``extend`` of a swath width past each edge for emitters heard
   from outside the swath);
2. takes the crossing with the most images among its neighbours within ``cluster_km``, refines the point by least
   squares over those lines, then gathers every line passing within ``cluster_km`` of it (one per image, the
   closest) and refines again;
3. keeps it if lines from at least ``min_passes`` passes go through it (slices of one pass count once), with
   both directions among them, and if the lines beyond the first two (any two cross somewhere) would come that
   close by chance (as close as the farthest of them, at least 0.5 km) with probability at most ``max_p``; then
   drops the crossings those lines made and repeats.

Each candidate says how many passes' lines go through it, about how many lines would pass that close to a point by
chance (lines scattered evenly across the area), and the Poisson chance that the lines beyond the first two would
come that close anyway. The best point is chosen from many, so treat that chance as a guide, not a test. Several emitters close together, or one emitter heard only from one direction, aren't separated.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .products import RE_M, cross


@dataclass
class Candidate:
    lat: float
    lon: float
    cov: np.ndarray                   # m^2, east/north
    members: list = field(default_factory=list)   # (image index, stripe), one per pass
    ascending: int = 0
    descending: int = 0
    chance: float = 0.0               # lines expected this close to a point by chance
    p_chance: float = 1.0             # Poisson chance of at least this many lines that close anyway

    @property
    def passes(self) -> int:
        return len(self.members)

    def ellipse_km(self) -> tuple:
        ax = np.sqrt(np.maximum(np.linalg.eigvalsh(self.cov), 0)) / 1e3
        return float(ax[1]), float(ax[0])


def pass_key(name: str) -> str:
    """Which pass an image came from: a Sentinel-1 name's satellite, absolute orbit and datatake (adjacent
    slices of one pass share them), else the name itself."""
    m = re.match(r"(S1[A-D])_.*?_(\d{6})_([0-9A-F]{6})", name)
    return f"{m[1]}_{m[2]}_{m[3]}" if m else name


def _xy(lat, lon, lat0, lon0):
    return np.c_[RE_M * np.radians(np.asarray(lon) - lon0) * np.cos(np.radians(lat0)),
                 RE_M * np.radians(np.asarray(lat) - lat0)] / 1e3


def _direction(p) -> str:
    d = (p.pass_dir or "").lower()
    if d.startswith("asc"):
        return "asc"
    if d.startswith("desc"):
        return "desc"
    if p.heading_deg is not None:
        return "asc" if np.cos(np.radians(p.heading_deg)) > 0 else "desc"
    return "?"


def candidates(products, found, centre=None, radius_km: float | None = None, per_scene: int = 8,
               cluster_km: float = 6.0, min_passes: int = 3, min_angle: float = 20.0, extend: float = 0.6,
               max_p: float = 0.01):
    """Emitter candidates, most-supported first. ``found`` is :func:`ew_toolbox.sar.products.find_stripes` for
    each product; ``centre=(lat, lon)`` and ``radius_km`` keep only crossings inside a search circle."""
    lines = [(i, s) for i, (st, _) in enumerate(found) for s in st[:per_scene]]
    if len(lines) < 2:
        return []
    allpts = np.vstack([s.line for _, s in lines])
    lat0, lon0 = (centre if centre is not None else (float(allpts[:, 0].mean()), float(allpts[:, 1].mean())))
    ends = np.array([[_xy(s.line[0, 0], s.line[0, 1], lat0, lon0)[0], _xy(s.line[-1, 0], s.line[-1, 1], lat0, lon0)[0]]
                     for _, s in lines])                                        # (n, 2 ends, xy) km
    p0, d = ends[:, 0], ends[:, 1] - ends[:, 0]
    length = np.linalg.norm(d, axis=1)
    u = d / np.maximum(length, 1e-9)[:, None]
    keys = {}
    group = [keys.setdefault(pass_key(p.name), len(keys)) for p in products]
    img = np.array([group[i] for i, _ in lines])          # pass of each line: slices of one pass count once
    dirs = [_direction(products[i]) for i in img]
    # every pair of lines from different images, far enough apart in direction
    a_idx, b_idx = np.triu_indices(len(lines), 1)
    keep = img[a_idx] != img[b_idx]
    cosang = np.abs(np.sum(u[a_idx] * u[b_idx], axis=1))
    keep &= cosang < np.cos(np.radians(min_angle))
    a_idx, b_idx = a_idx[keep], b_idx[keep]
    if a_idx.size == 0:
        return []
    den = d[a_idx, 0] * d[b_idx, 1] - d[a_idx, 1] * d[b_idx, 0]
    w = p0[b_idx] - p0[a_idx]
    ta = (w[:, 0] * d[b_idx, 1] - w[:, 1] * d[b_idx, 0]) / den
    tb = (w[:, 0] * d[a_idx, 1] - w[:, 1] * d[a_idx, 0]) / den
    ok = (ta > -extend) & (ta < 1 + extend) & (tb > -extend) & (tb < 1 + extend)
    pts = p0[a_idx] + ta[:, None] * d[a_idx]
    if centre is not None and radius_km:
        ok &= np.hypot(pts[:, 0], pts[:, 1]) <= radius_km
    a_idx, b_idx, pts = a_idx[ok], b_idx[ok], pts[ok]
    # how far across the searched area, for the chance count
    span = 2 * radius_km if (centre is not None and radius_km) else float(np.ptp(np.vstack([p0, p0 + d]), axis=0).max())
    span = max(span, 4 * cluster_km)
    used = np.zeros(len(lines), bool)
    out = []
    while pts.shape[0]:
        live = ~(used[a_idx] | used[b_idx])
        if not live.any():
            break
        a_idx, b_idx, pts = a_idx[live], b_idx[live], pts[live]
        dist = np.hypot(pts[:, None, 0] - pts[None, :, 0], pts[:, None, 1] - pts[None, :, 1]) \
            if pts.shape[0] <= 4000 else None
        best_n, best_set = 0, None
        for k in range(pts.shape[0]):
            near = np.flatnonzero(dist[k] <= cluster_km) if dist is not None else \
                np.flatnonzero(np.hypot(*(pts - pts[k]).T) <= cluster_km)
            ids = np.unique(np.r_[a_idx[near], b_idx[near]])
            n = np.unique(img[ids]).size
            if n > best_n:
                best_n, best_set = n, ids
        if best_n < min_passes:
            break
        cand = _refine([lines[j] for j in best_set], img[best_set])
        if cand is None:
            used[best_set] = True
            continue
        clat, clon = cand
        # every line passing close to the point: one per pass, the closest
        q = _xy(clat, clon, lat0, lon0)[0]
        perp = np.abs((q[0] - p0[:, 0]) * u[:, 1] - (q[1] - p0[:, 1]) * u[:, 0])
        along = ((q - p0) * u).sum(axis=1) / np.maximum(length, 1e-9)
        close = (perp <= cluster_km) & (along > -extend) & (along < 1 + extend) & ~used
        chosen = {}
        for j in np.flatnonzero(close):
            if img[j] not in chosen or perp[j] < perp[chosen[img[j]]]:
                chosen[img[j]] = j
        sel = np.array(sorted(chosen.values()))           # one line per pass
        kinds = [dirs[j] for j in sel]
        if len(sel) >= min_passes and "asc" in kinds and "desc" in kinds:
            try:
                lat, lon, cov, _ = cross([lines[j][1] for j in sel])
            except (ValueError, np.linalg.LinAlgError):
                lat, lon, cov = clat, clon, np.eye(2) * (cluster_km * 1e3) ** 2
            # chance: other lines landing as close as the farthest member did (at least 1 km), spread evenly
            qq = _xy(lat, lon, lat0, lon0)[0]
            near_km = float(np.max(np.abs((qq[0] - p0[sel, 0]) * u[sel, 1] - (qq[1] - p0[sel, 1]) * u[sel, 0])))
            chance = (len(lines) - 2) * 2 * min(max(near_km, 0.5), cluster_km) / span
            p = _poisson_tail(len(sel) - 2, chance)     # any two lines cross somewhere: the rest are the evidence
            if p <= max_p:
                out.append(Candidate(lat, lon, cov, [(lines[j][0], lines[j][1]) for j in sel], kinds.count("asc"),
                                     kinds.count("desc"), float(chance), float(p)))
                used[sel] = True
        used[best_set] = True
    out.sort(key=lambda c: (-c.passes, np.trace(c.cov)))
    return out


def _poisson_tail(n: int, lam: float) -> float:
    """P(N >= n) for a Poisson count with mean ``lam``."""
    import math
    if lam <= 0:
        return 0.0 if n > 0 else 1.0
    term, cdf = math.exp(-lam), 0.0
    for k in range(n):
        cdf += term
        term *= lam / (k + 1)
    return max(0.0, 1.0 - cdf)


def _refine(members, imgs):
    """Least-squares point of the lines (at most one per image: the first), or None if they don't cross."""
    seen, ls = set(), []
    for (i, s), k in zip(members, imgs):
        if k not in seen:
            seen.add(k)
            ls.append(s)
    if len(ls) < 2:
        return None
    try:
        lat, lon, _, ang = cross(ls)
    except (ValueError, np.linalg.LinAlgError):
        return None
    return (lat, lon) if ang > 1.0 else None


def report(products, found, cands, notes=None) -> list:
    """Lines of text: each image with its stripes, then the candidates."""
    out = []
    asc = sum(_direction(p) == "asc" for p in products)
    npass = len({pass_key(p.name) for p in products})
    out.append(f"{len(products)} images from {npass} passes: {asc} ascending, {len(products) - asc} descending")
    for k, (p, (st, _)) in enumerate(zip(products, found)):
        best = f", strongest +{st[0].strength_db:.1f} dB" if st else ""
        extra = f"  [{notes[k]}]" if notes and notes[k] else ""
        out.append(f"  {k:2d} {p.name[:62]:62s} {_direction(p):4s} {len(st):2d} stripes{best}{extra}")
    if not cands:
        out.append("No point where lines from enough passes cross (try more images, a longer period, or a lower "
                   "--min-passes).")
        return out
    out.append("")
    out.append(" #   latitude  longitude  passes  asc/desc  ellipse (1 sigma)  by chance  chance of that many")
    for k, c in enumerate(cands, 1):
        a, b = c.ellipse_km()
        out.append(f"{k:2d}  {c.lat:9.4f}  {c.lon:9.4f}   {c.passes:3d}     {c.ascending:2d}/{c.descending:<2d}    "
                   f"{a:5.1f} x {b:4.1f} km      {c.chance:5.2f}       {c.p_chance:.0e}")
    out.append("'by chance': how many lines would pass as close to that point as its own do, if they were scattered "
               "evenly over the area; the last column is the chance of all but two of its lines doing so (any two "
               "cross somewhere).")
    return out


def plot(products, found, cands, centre=None, radius_km=None, per_scene: int = 8, title: str = ""):
    """A map: image footprints, stripe lines by pass direction, candidates numbered, the search circle."""
    import matplotlib.pyplot as plt

    from ..hf.area import destination, world_outlines

    fig, ax = plt.subplots(figsize=(10, 8.5))
    lats, lons = [], []
    for p in products:
        e = p.latlon(np.array([0, 0, p.lines - 1, p.lines - 1, 0], float),
                     np.array([0, p.samples - 1, p.samples - 1, 0, 0], float))
        ax.plot(e[1], e[0], lw=0.5, color="0.6")
        lats += list(e[0])
        lons += list(e[1])
    colors = {"asc": "#1f6fb4", "desc": "#d9600b", "?": "0.4"}
    for p, (st, _) in zip(products, found):
        c = colors[_direction(p)]
        for s in st[:per_scene]:
            ext = s.line[0] + np.outer(np.linspace(-0.6, 1.6, 23), s.line[-1] - s.line[0])
            ax.plot(ext[:, 1], ext[:, 0], lw=0.5, ls=":", color=c, alpha=0.5)
            ax.plot(s.line[:, 1], s.line[:, 0], lw=1.0, color=c, alpha=0.8)
    if centre is not None and radius_km:
        b = np.linspace(0, 360, 73)
        la, lo = destination(centre[0], centre[1], b, radius_km)
        ax.plot(lo, la, ls="--", lw=0.8, color="0.3")
        lats += list(la)
        lons += list(lo)
    if lats:
        pad = 0.3
        y0, y1 = min(lats) - pad, max(lats) + pad
        x0, x1 = min(lons) - pad, max(lons) + pad
    else:
        y0, y1, x0, x1 = -90, 90, -180, 180
    for seg in world_outlines():
        if seg[:, 0].max() >= x0 - 5 and seg[:, 0].min() <= x1 + 5 and seg[:, 1].max() >= y0 - 5 and seg[:, 1].min() <= y1 + 5:
            ax.plot(seg[:, 0], seg[:, 1], lw=0.6, color="0.35")
    from .rfi import ellipse
    for k, c in enumerate(cands, 1):
        e = ellipse(c.cov)
        ax.fill(c.lon + np.degrees(e[:, 0] / (RE_M * np.cos(np.radians(c.lat)))), c.lat + np.degrees(e[:, 1] / RE_M),
                color="#c62828", alpha=0.35, lw=0)
        ax.plot(c.lon, c.lat, "o", ms=5 + 1.5 * c.passes, mfc="none", mec="#c62828", mew=1.6)
        ax.annotate(f"{k}: {c.passes} passes", (c.lon, c.lat), xytext=(8, 6), textcoords="offset points", fontsize=8,
                    color="#8e1b1b", bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.8})
    ax.plot([], [], color=colors["asc"], label="stripe line, ascending pass")
    ax.plot([], [], color=colors["desc"], label="stripe line, descending pass")
    ax.plot([], [], "o", mfc="none", mec="#c62828", label="emitter candidate (lines from several passes cross)")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect(1 / np.cos(np.radians((y0 + y1) / 2)))
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.25)
    ax.set_title(title or f"Interference stripes in {len(products)} images: {len(cands)} emitter candidates",
                 fontsize=10, loc="left")
    fig.tight_layout()
    return fig


def demo_products(folder, decimate: int = 2):
    """Synthetic images of two invented emitters (50.0 N 100.0 W, imaged three times each way, and 50.6 N 99.2 W,
    twice each way), written as Sentinel-1-style products and read back: a scan with known answers."""
    from pathlib import Path

    from .products import read_product, synthetic_safe
    from .rfi import run

    folder = Path(folder)
    paths = []
    for name, (lat, lon), each, seed in (("a", (50.0, -100.0), 3, 11), ("b", (50.6, -99.2), 2, 12)):
        sub = folder / name
        sub.mkdir(parents=True, exist_ok=True)
        for pth in synthetic_safe(sub, run(passes_each=each, seed=seed, lat_deg=lat), lat0=lat, lon0=lon):
            new = pth.with_name(pth.name.replace("SYNTHETIC", f"SYNTHETIC{name.upper()}"))
            pth.rename(new)
            paths.append(new)
    return [read_product(p, "vv", decimate) for p in paths]


def command(args) -> int:
    """``ew-toolbox sar-rfi-scan``: search, read, find stripes, cross them across passes, report and map."""
    import json
    import tempfile

    from .products import find_stripes, read_product

    centre = tuple(float(v) for v in args.at.split(",")) if args.at else None
    bbox = tuple(float(v) for v in args.bbox.split(",")) if args.bbox else None
    radius = args.radius_km if centre else None
    notes = []
    if args.demo:
        work = tempfile.mkdtemp(prefix="sar-rfi-scan-demo-")
        print("demo: synthetic images of two invented emitters, 50.0000 N 100.0000 W (three passes each way) and "
              "50.6000 N 99.2000 W (two each way)")
        products = demo_products(work, 2)
        notes = [""] * len(products)
        centre = radius = None
    elif args.products:
        products = [read_product(p, args.pol, args.decimate) for p in args.products]
        notes = [""] * len(products)
    else:
        from ..sources import sentinel1 as s1
        if not centre and not bbox:
            raise SystemExit("give --at LAT,LON (with --radius-km) or --bbox W,S,E,N, or products, or --demo")
        start, end = args.start, args.end
        if not (start and end):
            d0, d1 = s1.default_dates(args.days)
            start, end = start or d0, end or d1
        geom = s1.area(at=centre, radius_km=args.radius_km, bbox=bbox)
        where = f"{radius:g} km around {centre[0]:.3f}, {centre[1]:.3f}" if centre else f"box {args.bbox}"
        print(f"Searching the Planetary Computer for Sentinel-1 {args.mode} images over {where}, {start} to {end}")
        scenes = s1.search(geom, start, end, mode=args.mode, max_items=500)
        asc = sum(s.orbit_state.lower() == "ascending" for s in scenes)
        print(f"{len(scenes)} images: {asc} ascending, {len(scenes) - asc} descending")
        pick = s1.choose(scenes, args.max_images)
        if args.list:
            for s in pick:
                print(f"  {s.label()}  {s.id}")
            print(f"(listing {len(pick)} of them; run without --list to read them)")
            return 0
        signer = s1.Signer()
        products = []
        for k, s in enumerate(pick, 1):
            try:
                p, note = s1.read_scene(s, args.pol, args.decimate, cache=args.cache, signer=signer)
            except Exception as e:                  # one bad image shouldn't stop the scan
                print(f"  [{k}/{len(pick)}] {s.id}: skipped ({type(e).__name__}: {e})")
                continue
            print(f"  [{k}/{len(pick)}] {s.label()}: {note}")
            products.append(p)
            notes.append(note.split(",")[1].strip() if "footprint" in note else "")
        if not products:
            raise SystemExit("no image could be read")
    found = [find_stripes(p, threshold_db=args.threshold_db) for p in products]
    cands = candidates(products, found, centre=centre, radius_km=radius, per_scene=args.stripes_per_image,
                       cluster_km=args.cluster_km, min_passes=args.min_passes, max_p=args.max_p)
    print()
    print("\n".join(report(products, found, cands, notes)))
    plot(products, found, cands, centre, radius, per_scene=args.stripes_per_image).savefig(
        args.out, dpi=120, bbox_inches="tight")
    print(f"Saved {args.out}")
    if args.json:
        rec = {"images": [{"name": p.name, "pass": p.pass_dir, "start": p.start,
                           "stripes": [{"row": s.row, "strength_db": s.strength_db, "width_m": s.width_m,
                                        "line": s.line.tolist()} for s in st]} for p, (st, _) in zip(products, found)],
               "candidates": [{"lat": c.lat, "lon": c.lon, "passes": c.passes, "ascending": c.ascending,
                               "descending": c.descending, "ellipse_km": c.ellipse_km(), "by_chance": c.chance,
                               "p_chance": c.p_chance,
                               "images": [products[i].name for i, _ in c.members]} for c in cands]}
        with open(args.json, "w") as fh:
            json.dump(rec, fh, indent=1)
        print(f"Saved {args.json}")
    return 0
