"""Four more radar-image scenarios for the live demo.

``spot``    a spotlight dwell on ships at anchor, against what the strip pass shows
``wake``    a ship under way, drawn off its own wake
``fakes``   a repeater's false ships, against a noise jammer, and the second antenna that tells them apart
``height``  fringes between passes a few metres apart, and the relief they give

Each returns plain numbers and, under ``images``, 8-bit pictures. The close-ups are formed from
simulated echoes by backprojection (:mod:`ew_toolbox.sar`), north up, with the satellite flying north
along the left and looking east. ``detail`` below 1 coarsens their pixels, for tests. Every ship,
site and number here is invented.
"""

from __future__ import annotations

import numpy as np

from .. import sar as model

KNOT = 0.514444
LIGHT = 299_792_458.0
PASS = {"track_e_km": -420.0, "altitude_km": 600.0, "speed_kms": 7.5, "wavelength_m": 0.0555, "antenna_m": 10.0}


def _ship(kind: str, length: float, beam: float, rng):
    """Scatterers of a ship in its own frame: along the hull (bow positive) and across it, metres, with amplitudes."""
    n = max(12, int(length / 3.0))
    t = np.linspace(-0.5, 0.5, n)
    half = 0.5 * np.minimum(1.0, np.minimum(np.clip((0.5 - t) / 0.2, 0, None) ** 0.55, np.clip((t + 0.5) / 0.05, 0, None) ** 0.5))
    deck = []
    if kind == "bulk":                                                    # hatch covers, and the cranes between them
        for c in np.linspace(-0.28, 0.34, 5):
            deck += [(c + du, dv, 1.0) for du in (-0.045, 0.045) for dv in (-0.3, 0.3)]
        deck += [(c, 0.0, 2.6) for c in np.linspace(-0.2, 0.26, 4) + 0.075]
        house = (-0.43, -0.36)
    elif kind == "tanker":                                                # the pipe run and the manifold amidships
        deck += [(c, 0.0, 0.7) for c in np.linspace(-0.3, 0.42, 30)]
        deck += [(0.05, dv, 2.2) for dv in (-0.35, 0.35)]
        house = (-0.44, -0.37)
    elif kind == "container":                                             # stacks in rows
        deck += [(c, dv, float(rng.uniform(0.6, 1.5))) for c in np.linspace(-0.25, 0.4, 12) for dv in np.linspace(-0.36, 0.36, 5)]
        house = (-0.41, -0.34)
    else:
        house = (-0.15, 0.1)
    deck += [(c, dv, float(rng.uniform(1.6, 3.0))) for c in np.linspace(house[0], house[1], 4) for dv in (-0.3, 0.0, 0.3)]
    d = np.array(deck)
    return np.r_[t, t, d[:, 0]] * length, np.r_[half, -half, d[:, 1]] * beam, np.r_[rng.uniform(0.35, 0.8, 2 * n), d[:, 2]]


def _turn(u, v, heading_deg: float):
    """Ship frame to north (along the track) and east (across it), for a compass heading."""
    h = np.radians(heading_deg)
    return u * np.cos(h) - v * np.sin(h), u * np.sin(h) + v * np.cos(h)


def _look(e_km: float, track_e_km: float, altitude_km: float):
    """Ground range, slant range (metres) and off-nadir angle (radians) to a point ``e_km`` east."""
    ground = (e_km - track_e_km) * 1e3
    return ground, float(np.hypot(ground, altitude_km * 1e3)), float(np.arctan2(ground, altitude_km * 1e3))


def _north_up(image) -> np.ndarray:
    """A backprojected image (rows east, columns north) as a picture with north up and east to the right."""
    return np.abs(image).T[::-1]


def _byte(picture, top: float) -> np.ndarray:
    return np.round(255 * np.clip(picture / top, 0.0, 1.0) ** 0.62).astype(np.uint8)


def _at(x: float, y: float, half: float) -> list:
    """Where a point north ``x`` and east ``y`` of the centre falls in a north-up picture, as fractions from its top left."""
    return [round(float((y + half) / (2 * half)), 4), round(float((half - x) / (2 * half)), 4)]


def _box(a, k: int) -> np.ndarray:
    """Mean over a square of ``2k + 1`` cells."""
    c = np.pad(np.pad(a, k, mode="edge").cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    n = 2 * k + 1
    return (c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]) / n ** 2


def _peak(power, g, x: float, y: float, reach_m: float, k: int = 2):
    """Centre of the brightest patch within ``reach_m`` of (x, y): indices (row east, column north) and its place in metres."""
    px = g[1] - g[0]
    soft = _box(power, k)
    r0, c0, n = int(round((y - g[0]) / px)), int(round((x - g[0]) / px)), max(2, int(reach_m / px))
    ra, ca = max(r0 - n, 0), max(c0 - n, 0)
    win = soft[ra:r0 + n + 1, ca:c0 + n + 1]
    r, c = np.unravel_index(win.argmax(), win.shape)
    r, c = r + ra, c + ca
    m = max(3, int(40.0 / px))
    sub = power[max(r - m, 0):r + m + 1, max(c - m, 0):c + m + 1]
    wgt = np.where(sub > 0.25 * sub.max(), sub, 0.0)
    rr, cc = np.mgrid[max(r - m, 0):max(r - m, 0) + sub.shape[0], max(c - m, 0):max(c - m, 0) + sub.shape[1]]
    return r, c, float(g[0] + (wgt * cc).sum() / wgt.sum() * px), float(g[0] + (wgt * rr).sum() / wgt.sum() * px)


def spot(e_km: float = 44.0, n_km: float = -150.0, bandwidth_hz: float = 150e6, strip_bandwidth_hz: float = 50e6, detail_m: float = 1.4,
         seed: int = 21, detail: float = 1.0, **look) -> dict:
    """Ships at anchor, as the strip pass shows them and then with a spotlight dwell three and a half times longer and three times the bandwidth."""
    p = {**PASS, **look}
    rng = np.random.default_rng(seed)
    lam, alt = p["wavelength_m"], p["altitude_km"] * 1e3
    ground, slant, off = _look(e_km, p["track_e_km"], p["altitude_km"])
    strip = lam * slant / p["antenna_m"]                                  # the beam's footprint: all a strip pass can use
    aperture = model.aperture_for(lam, slant, detail_m)                   # what the spotlight flies while it holds the beam on the patch
    half, px, n_pulses = 276.0, 1.2 / detail, 440
    along = np.linspace(-aperture / 2, aperture / 2, n_pulses)
    positions = np.c_[along, np.zeros(n_pulses), np.full(n_pulses, alt)]
    fleet = [("bulk", 225.0, 32.0, 40.0, -150.0, 12.0), ("tanker", 180.0, 30.0, -60.0, 40.0, 100.0),
             ("container", 140.0, 22.0, 150.0, 150.0, 150.0), ("patrol", 45.0, 8.0, -190.0, -170.0, 60.0)]
    buoys = [(-200.0, 190.0), (212.0, -30.0)]
    xs, ys, amps = [np.array([b[0] for b in buoys])], [np.array([b[1] for b in buoys])], [np.full(len(buoys), 3.0)]
    for kind, length, beam, x0, y0, heading in fleet:
        u, v, a = _ship(kind, length, beam, rng)
        x, y = _turn(u, v, heading)
        xs.append(x + x0), ys.append(y + y0), amps.append(a)
    x, y, a = np.concatenate(xs), np.concatenate(ys), np.concatenate(amps)
    pts = np.c_[x, ground + y, np.zeros(len(x))]
    a = a * np.exp(2j * np.pi * rng.uniform(size=len(a)))
    hist = model.echoes(pts, a, positions, lam, bandwidth_hz, margin_m=half + 60.0, noise=0.9, seed=seed)
    g = np.arange(-half, half, px)
    k0 = max(8, int(round(n_pulses * strip / aperture)))
    counts = [k0, 2 * k0, n_pulses]
    shots = model.backproject(hist, g, ground + g, snapshots=counts[1:])
    middle = slice((n_pulses - k0) // 2, (n_pulses - k0) // 2 + k0)       # the strip pass: only while the footprint is over the patch, and a third of the bandwidth
    coarse = model.backproject(model.echoes(pts, a, positions[middle], lam, strip_bandwidth_hz, margin_m=half + 60.0, noise=0.9, seed=seed + 1), g, ground + g)
    shots = [coarse, *shots]
    top = float(np.percentile(np.abs(shots[-1]), 99.7))
    sprite = np.hstack([_byte(_north_up(s), top * k / n_pulses * (2.4 if i == 0 else 1.0)) for i, (s, k) in enumerate(zip(shots, counts))])
    fine = np.arange(-18.0, 18.0, 0.3)                                    # the first buoy, sampled finely enough to measure on
    close = np.abs(model.backproject(hist, buoys[0][0] + fine, ground + buoys[0][1] + fine))
    r, c = np.unravel_index(close.argmax(), close.shape)
    measured = {"along_m": round(float(model.width_3db(close[r, max(c - 30, 0):c + 31], 0.3)), 2),
                "range_m": round(float(model.width_3db(close[max(r - 30, 0):r + 31, c], 0.3)), 2)}
    range_m = model.range_resolution(bandwidth_hz) / np.sin(off)
    speed = p["speed_kms"] * 1e3
    frames = [{"pulses": k, "aperture_km": round(aperture * k / n_pulses / 1e3, 2), "dwell_s": round(aperture * k / n_pulses / speed, 2),
               "detail_m": round(model.cross_range_resolution(lam, slant, aperture * k / n_pulses), 1),
               "range_m": round(float(model.range_resolution(strip_bandwidth_hz if i == 0 else bandwidth_hz) / np.sin(off)), 1)} for i, k in enumerate(counts)]
    return {"e": e_km, "n": n_km, "range_km": round(slant / 1e3, 1), "incidence_deg": round(float(np.degrees(off)), 1),
            "strip_km": round(strip / 1e3, 2), "aperture_km": round(aperture / 1e3, 2), "angle_deg": round(float(np.degrees(aperture / slant)), 2),
            "dwell_s": round(aperture / speed, 2), "strip_dwell_s": round(strip / speed, 2), "limit_m": model.stripmap_limit(p["antenna_m"]),
            "detail_m": detail_m, "range_m": round(float(range_m), 2), "bandwidth_mhz": bandwidth_hz / 1e6, "strip_bandwidth_mhz": strip_bandwidth_hz / 1e6, "pulses": n_pulses,
            "theory": {"along_m": round(0.886 * detail_m, 2), "range_m": round(float(0.886 * range_m), 2)}, "measured": measured,
            "ships": [{"kind": f[0], "length_m": f[1], "at": _at(f[3], f[4], half)} for f in fleet], "buoy": _at(*buoys[0], half),
            "frames": frames, "across_m": 2 * half, "px_m": round(px, 3), "size": len(g), "file": "sar_spot.png", "images": {"sar_spot.png": sprite}}


def wake(e_km: float = 30.0, n_km: float = -40.0, speed_kn: float = 16.0, heading_deg: float = 70.0, bandwidth_hz: float = 50e6,
         seed: int = 7, detail: float = 1.0, **look) -> dict:
    """A ship under way, imaged as if it stood still: its echo lands along the track from the wake it is making."""
    p = {**PASS, **look}
    rng = np.random.default_rng(seed)
    lam, alt, speed = p["wavelength_m"], p["altitude_km"] * 1e3, p["speed_kms"] * 1e3
    ground, slant, off = _look(e_km, p["track_e_km"], p["altitude_km"])
    aperture = lam * slant / p["antenna_m"]
    half, px, n_pulses = 624.0, 3.0 / detail, 256
    along = np.linspace(-aperture / 2, aperture / 2, n_pulses)
    positions, times = np.c_[along, np.zeros(n_pulses), np.full(n_pulses, alt)], along / speed
    h, v = np.radians(heading_deg), speed_kn * KNOT
    velocity = np.array([v * np.cos(h), v * np.sin(h), 0.0])
    rate = float(velocity[1] * np.sin(off))                               # how fast its slant range opens, seen from abeam
    shift = model.azimuth_shift_m(slant, rate, speed)
    x0, y0, length = 190.0, 60.0, 190.0                                   # where the ship is at the middle of the pass
    u, w, a = _ship("container", length, 28.0, rng)
    sx, sy = _turn(u, w, heading_deg)
    astern, reach = h + np.pi, np.arange(30.0, 700.0, 5.0)
    arms = [np.c_[x0 + reach * np.cos(astern + s * np.radians(19.47)), y0 + reach * np.sin(astern + s * np.radians(19.47))] for s in (-1, 1)]
    arm = np.vstack(arms)                                                 # Kelvin's wedge: it stays where the water is
    pts = np.c_[np.r_[x0 + sx, arm[:, 0]], ground + np.r_[y0 + sy, arm[:, 1]], np.zeros(len(sx) + len(arm))]
    vel = np.vstack([np.tile(velocity, (len(sx), 1)), np.zeros((len(arm), 3))])
    amp = np.r_[a, 0.42 * np.tile(np.exp(-reach / 450.0), 2) * rng.uniform(0.6, 1.0, len(arm))] * np.exp(2j * np.pi * rng.uniform(size=len(pts)))
    hist = model.echoes(pts, amp, positions, lam, bandwidth_hz, margin_m=half + 80.0, noise=0.8, seed=seed, velocities=vel, times=times)
    g = np.arange(-half, half, px)
    image = np.abs(model.backproject(hist, g, ground + g))
    gx, gy = np.meshgrid(g, g)                                            # columns north, rows east
    back = (gx - x0) * np.cos(astern) + (gy - y0) * np.sin(astern)
    side = -(gx - x0) * np.sin(astern) + (gy - y0) * np.cos(astern)
    image = image * (1.0 - 0.65 * np.exp(-(side / 14.0) ** 2) * ((back > 0) & (back < 900.0)) * np.exp(-back / 900.0))   # the smooth water astern returns less: added to the picture, not simulated
    _, _, xm, ym = _peak(image ** 2, g, x0 + shift, y0, 160.0)
    on_wake = x0 + (ym - y0) / np.tan(h)                                  # where the wake's line crosses that range: the wake's direction is taken as known
    found = xm - on_wake
    rate_found = -found * speed / slant
    top = 0.5 * float(np.percentile(image, 99.9))                         # the ship saturates so that the wake shows
    return {"e": e_km, "n": n_km, "range_km": round(slant / 1e3, 1), "incidence_deg": round(float(np.degrees(off)), 1), "speed_kn": speed_kn,
            "heading_deg": heading_deg, "length_m": length, "range_rate_ms": round(rate, 2), "shift_m": round(float(shift), 0),
            "early_ms": round(float(abs(shift) / speed * 1e3), 0), "dwell_s": round(aperture / speed, 2), "aperture_km": round(aperture / 1e3, 2),
            "found_shift_m": round(float(found), 0), "found_rate_ms": round(float(rate_found), 2),
            "found_speed_kn": round(float(rate_found / (np.sin(off) * np.sin(h)) / KNOT), 1),
            "marks": {"ship": _at(x0, y0, half), "image": _at(xm, ym, half), "astern": _at(x0 + 700 * np.cos(astern), y0 + 700 * np.sin(astern), half)},
            "across_m": 2 * half, "px_m": round(px, 3), "size": len(g), "file": "sar_wake.png", "images": {"sar_wake.png": _byte(_north_up(image), top)}}


def fakes(jammer_km=(20.0, 56.0), east_km: float = 6.0, bandwidth_hz: float = 15e6, baseline_m: float = 2.0, rcs_m2: float = 5000.0,
          peak_power_w: float = 4000.0, antenna_gain_db: float = 45.0, noise_erp_w: float = 1000.0, time_bandwidth: float = 150.0,
          threshold_deg: float = 15.0, seed: int = 9, detail: float = 1.0, **look) -> dict:
    """Two real ships, the same water under a noise jammer, and then five ships that a repeater draws there.

    The repeater sends each pulse back late and turning in phase, so its copies are drawn farther out
    and along the track from it. A second receive antenna ``baseline_m`` to the side measures the angle
    each echo arrives from: the real ships arrive from where they are drawn, the copies from the repeater.
    """
    p = {**PASS, **look}
    rng = np.random.default_rng(seed)
    lam, alt, speed = p["wavelength_m"], p["altitude_km"] * 1e3, p["speed_kms"] * 1e3
    ce, cn = jammer_km[0] + east_km, jammer_km[1]
    ground, slant, off = _look(ce, p["track_e_km"], p["altitude_km"])
    aperture = lam * slant / p["antenna_m"] / 3.0                         # a wide mode: a third of the footprint, 15 m of detail
    half, px = 1920.0, 10.0 / detail
    n_pulses = int(np.ceil(aperture / (lam * slant / (4 * half)))) + 8    # close enough together that nothing in the picture folds over
    along = np.linspace(-aperture / 2, aperture / 2, n_pulses)
    positions, times = np.c_[along, np.zeros(n_pulses), np.full(n_pulses, alt)], along / speed
    second = positions + np.array([0.0, baseline_m, 0.0])
    xj, yj = 0.0, -east_km * 1e3                                          # the repeater, west of the picture
    real = [("bulk", 225.0, 32.0, 900.0, -700.0, 35.0), ("tanker", 180.0, 30.0, -1100.0, 500.0, 290.0)]
    xs, ys, amps = [], [], []
    for kind, length, beam, x0, y0, heading in real:
        u, v, a = _ship(kind, length, beam, rng)
        x, y = _turn(u, v, heading)
        xs.append(x + x0), ys.append(y + y0), amps.append(a)
    x, y, a = np.concatenate(xs), np.concatenate(ys), np.concatenate(amps) * np.exp(2j * np.pi * rng.uniform(size=sum(len(q) for q in amps)))
    pts = np.c_[x, ground + y, np.zeros(len(x))]
    places = [(-1300.0 + 620.0 * k, 1500.0 - 700.0 * k) for k in range(5)]      # a line of five, drawn in open water
    hx, hy = _turn(np.linspace(-80.0, 80.0, 6), np.zeros(6), 20.0)             # each one six copies long, to pass for a hull
    fx, fy = np.concatenate([px_ + hx for px_, _ in places]), np.concatenate([py_ + hy for _, py_ in places])
    r_j = float(np.hypot(ground + yj, alt))
    r_p = np.hypot(ground + fy, alt)
    offset = r_p - r_j + (fx - xj) ** 2 / (2 * r_p)                       # later by the extra range
    doppler = model.doppler_for_shift_hz(fx - xj, r_p, speed, lam)        # and turning, to be drawn along the track
    site = np.tile([xj, ground + yj, 0.0], (len(fx), 1))
    famp = rng.uniform(2.4, 4.4, len(fx)) * np.exp(2j * np.pi * rng.uniform(size=len(fx)))
    g = np.arange(-half, half, px)
    form = lambda hist: model.backproject(hist, g, ground + g)
    margin, kw = half + 80.0, {"wavelength_m": lam, "bandwidth_hz": bandwidth_hz}
    ships = [form(model.echoes(pts, a, positions, margin_m=margin, noise=0.5, seed=seed + i, receivers=rx, **kw)) for i, rx in enumerate((None, second))]
    copies = [form(model.echoes(site, famp, positions, margin_m=margin, times=times, range_offset_m=offset, doppler_hz=doppler, receivers=rx, **kw))
              for rx in (None, second)]
    corners = np.array([[sx_, ground + sy_, 0.0] for sx_ in (-half, half) for sy_ in (-half, half)])
    hiss = form(model.echoes(corners, 0.0, positions, margin_m=margin, noise=1.0, seed=seed + 2, **kw))
    js_db = model.jamming_to_signal_db(noise_erp_w, r_j, peak_power_w, antenna_gain_db, 0.0, rcs_m2, time_bandwidth, n_pulses)
    bright = float(np.percentile(np.abs(ships[0]), 99.9))
    hiss = hiss * bright * 10 ** (js_db / 20.0) / float(np.sqrt(np.mean(np.abs(hiss) ** 2)))
    one, two = ships[0] + copies[0], ships[1] + copies[1]
    cross, power = one * np.conj(two), np.abs(one) ** 2
    per_km = np.degrees(2 * np.pi * baseline_m * np.cos(off) ** 2 * 1e3 / (lam * slant))   # phase for each km between where an echo is drawn and where it came from
    blobs, k = [], max(2, int(round(40.0 / px)))
    for is_real, (bx, by) in [(True, (q[3], q[4])) for q in real] + [(False, q) for q in places]:
        r, c, xm, ym = _peak(power, g, bx, by, 150.0)
        phase = float(np.degrees(np.angle(cross[max(r - k, 0):r + k + 1, max(c - k, 0):c + k + 1].sum())))
        blobs.append({"real": is_real, "at": _at(xm, ym, half), "e": round(ce + ym / 1e3, 3), "n": round(cn + xm / 1e3, 3), "phase_deg": round(phase, 1),
                      "short_km": round(float(abs(phase) / per_km), 2), "flag": bool(abs(phase) > threshold_deg)})
    frames = [ships[0], ships[0] + hiss, one]
    sprite = np.hstack([_byte(_north_up(f), bright) for f in frames])
    return {"jammer": {"e": jammer_km[0], "n": jammer_km[1]}, "e": ce, "n": cn, "range_km": round(slant / 1e3, 1), "detail_m": round(model.cross_range_resolution(lam, slant, aperture), 1),
            "baseline_m": baseline_m, "phase_per_km_deg": round(float(per_km), 1), "threshold_deg": threshold_deg, "blobs": blobs,
            "repeater_w": round(model.repeater_erp_w(rcs_m2, r_j, peak_power_w, antenna_gain_db), 3), "rcs_m2": rcs_m2, "noise_w": noise_erp_w,
            "noise_js_db": round(js_db, 1), "delay_us": [round(float(2 * offset.min() / LIGHT * 1e6), 1), round(float(2 * offset.max() / LIGHT * 1e6), 1)],
            "east_km": [round(float((fy.min() - yj) / 1e3), 1), round(float((fy.max() - yj) / 1e3), 1)],
            "frames": ["clean", "noise", "repeater"], "across_m": 2 * half, "px_m": round(px, 3), "size": len(g), "file": "sar_fakes.png",
            "images": {"sar_fakes.png": sprite}}


def height(chart, heights_m=None, swath_km=(220.0, 620.0), ambiguities_m=(5000.0, 1000.0), looks: int = 64, coherence: float = 0.85,
           seed: int = 11, **look) -> dict:
    """Fringes between passes a few metres apart over the sheet's relief, and the heights they give back.

    Two pairs of passes: the wider spacing gives the fringes that are drawn, and the closer one says
    which fringe is which (:func:`ew_toolbox.sar.heights_from_phases`). The picture holds the finer
    phase as 1 to 255 where it means something, and 0 over the sea, in shadow and on folded slopes.
    """
    p = {**PASS, **look}
    lam, alt = p["wavelength_m"], p["altitude_km"] * 1e3
    w, h = chart.size
    step = chart.step
    z = np.zeros((h, w)) if heights_m is None else np.asarray(heights_m, float)
    c0 = max(int(round((p["track_e_km"] + swath_km[0] - chart.e0) / step)), 0)
    c1 = min(int(round((p["track_e_km"] + swath_km[1] - chart.e0) / step)), w)
    near = (chart.e0 + c0 * step - p["track_e_km"]) * 1e3
    mid = sum(swath_km) / 2 * 1e3
    mid_slant, mid_off = float(np.hypot(mid, alt)), float(np.arctan2(mid, alt))
    baselines = [lam * mid_slant * np.sin(mid_off) / (2 * a) for a in ambiguities_m]
    made = [model.interferogram(z[:, c0:c1], step * 1e3, alt, near, lam, b, looks, coherence, seed + i) for i, b in enumerate(baselines)]
    valid, finest = made[0][1], made[-1][2]
    got = model.heights_from_phases([m[0] for m in made], [m[2] for m in made])
    truth = np.maximum(z[:, c0:c1], 0.0)
    land = z[:, c0:c1] > 0
    picture = np.zeros((h, w), np.uint8)
    picture[:, c0:c1] = np.where(valid, 1 + np.round(made[-1][0] / (2 * np.pi) * 254), 0)
    out = {"baselines_m": [round(float(b), 1) for b in baselines], "ambiguities_m": list(ambiguities_m), "fringe_m": ambiguities_m[-1], "looks": looks,
           "coherence": coherence, "phase_noise_deg": round(float(np.degrees(model.phase_noise_rad(coherence, looks))), 1),
           "height_noise_m": round(float(ambiguities_m[-1] * model.phase_noise_rad(coherence, looks) / (2 * np.pi)), 1),
           "wavelength_cm": round(lam * 100, 2), "file": "sar_fringes.png", "images": {"sar_fringes.png": picture}}
    if not valid.any():
        return {**out, "rms_m": None, "slips_pct": None, "valid_pct": 0.0, "peak_m": 0.0, "fringes": 0, "profile": None}
    err = (got - truth)[valid]
    slip = np.abs(err) > 0.5 * finest[valid]
    r, c = np.unravel_index(np.where(valid, truth, -1.0).argmax(), truth.shape)
    cols = np.arange(max(c - 200, 0), min(c + 200, c1 - c0), 2)
    return {**out, "rms_m": round(float(np.sqrt(np.mean(err[~slip] ** 2))), 1), "p95_m": round(float(np.percentile(np.abs(err), 95)), 1),
            "slips_pct": round(float(100 * slip.mean()), 2), "valid_pct": round(float(100 * valid.sum() / max(land.sum(), 1)), 1),
            "peak_m": round(float(truth[valid].max()), 0), "fringes": int(truth[valid].max() // ambiguities_m[-1]),
            "profile": {"n": round(float(chart.n1 - (r + 0.5) * step), 1), "e": [round(float(chart.e0 + (c0 + k + 0.5) * step), 1) for k in cols],
                        "true": [round(float(truth[r, k]), 0) for k in cols], "got": [round(float(got[r, k]), 0) if valid[r, k] else None for k in cols]}}


def ghosts(e_km: float = 16.0, n_km: float = -96.0, looks: int = 6, seed: int = 6, floor_db: float = -68.0,
           brightness: float = 400.0, detail: float = 1.0, **look) -> dict:
    """A ship at anchor and the copies its own echoes draw up and down the track: azimuth ambiguities.

    From :func:`ew_toolbox.sar.maritime.ghosts`, on this pass: the antenna's sidelobes, sampled at the pulse
    rate, fold the ship back in ``lambda R PRF / 2V`` along the track either side. Each chip is split into
    sub-aperture looks; a real ship stays at one range in all of them, a ghost walks.
    The picture holds three chips side by side (south copy, ship, north copy) on one dB scale.
    ``brightness`` sets the ship against the sea; the copies are as far below the ship whatever it is.
    ``detail`` below 1 leaves out the sea and shrinks the patches, for a quicker, rougher picture.
    """
    from ..sar import maritime

    p = {**PASS, **look}
    ground, slant, off = _look(e_km, p["track_e_km"], p["altitude_km"])
    pas = maritime.Pass(wavelength_m=p["wavelength_m"], altitude_m=p["altitude_km"] * 1e3, speed_ms=p["speed_kms"] * 1e3,
                        antenna_m=p["antenna_m"], ground_range_m=ground)
    side = 160.0 if detail >= 1 else 120.0
    g = maritime.ghosts(pas, looks=looks, chip_m=(side, side), clutter=detail >= 1, seed=seed,
                        brightness=brightness)                                  # a large merchant ship: well over the sea
    ref = g["chips"]["ship"]["peak"]
    frames, size = [], None
    order = ("ghost-", "ship", "ghost+")                                  # south, centre, north: the satellite flies north
    for name in order:
        c = g["chips"][name]
        img = np.abs(c["image"]) ** 2                                       # rows ground range (east), columns along the track (north)
        x, y = c["x"] - c["x"].mean(), c["y"] - c["y"].mean()
        grid = x                                                            # square pixels: range resampled onto the along-track spacing
        img = np.array([np.interp(grid, y, img[:, k]) for k in range(img.shape[1])]).T
        db = 10 * np.log10(img / ref + 1e-12)
        pic = np.clip((db - floor_db) / -floor_db, 0.0, 1.0)[::-1].T[::-1]  # north up, east to the right
        frames.append(np.round(255 * pic ** 0.9).astype(np.uint8))
        size = pic.shape[0]
    tests = {name: {"drift_m": round(float(t["drift_m"]), 1), "ghost": bool(t["ghost"]), "entropy_drop": round(float(t["entropy_drop"]), 3),
                    "offsets_m": [round(float(o), 1) for o in t["offsets_m"]]} for name, t in g["tests"].items()}
    return {"e": e_km, "n": n_km, "range_km": round(slant / 1e3, 1), "incidence_deg": round(float(np.degrees(off)), 1),
            "prf_hz": round(g["prf_hz"], 0), "band_hz": round(2 * pas.speed_ms / pas.antenna_m, 0), "offset_km": round(g["offset_m"] / 1e3, 2),
            "ghost_db": round(g["ghost_db"], 1), "aasr_db": round(g["aasr_db"], 1), "looks": looks, "over_sea_db": round(float(10 * np.log10(ref / np.median(np.abs(g["chips"]["ship"]["image"]) ** 2))), 1),
            "expected_drift_m": round(g["expected_drift_m"], 0), "threshold_m": 15.0, "length_m": 150.0, "floor_db": floor_db,
            "order": list(order), "tests": tests, "across_m": round(float(np.ptp(g["chips"]["ship"]["x"])), 0), "size": size,
            "file": "sar_ghosts.png", "images": {"sar_ghosts.png": np.hstack(frames)}}


def locate(jammer_km=(20.0, 56.0), erp_w: float = 1000.0, lat_deg: float = 24.5, seed: int = 1, px: int = 4) -> dict:
    """A noise jammer imaged from an ascending and a descending pass of a C-band strip-map satellite
    (:mod:`ew_toolbox.sar.rfi`): each image's stripe, where it lies on the ground, and where the two cross.
    Ground positions are chart km; the crossing, its 95 % ellipse and the stripe lines are also given in metres
    from the jammer for the close-up. The two images go side by side in one picture, flight direction up."""
    from ..sar import rfi

    sat, em = rfi.Satellite(), rfi.Emitter(erp_w=erp_w)
    sc = rfi.run(sat, em, lat_deg=lat_deg, seed=seed)
    J = np.asarray(jammer_km, float)
    km = lambda en_m: np.round(J + np.asarray(en_m, float) / 1e3, 3).tolist()            # noqa: E731
    near, L, W = sat.near_m(), sc.length_m, sat.swath_m
    passes, frames = [], []
    for k, (ps, img, c) in enumerate(zip(sc.passes, sc.images, sc.centres)):
        mid = img.emitter_r_m
        passes.append({"heading_deg": round(ps.heading_deg, 2), "ascending": k == 0,
                       "corners": [km(ps.to_ground(a, r)) for a, r in ((0, 0), (L, 0), (L, W), (0, W))],
                       "track": [km(ps.to_ground(a, -near)) for a in (0.0, L)],
                       "stripe": [km(ps.to_ground(c, r)) for r in (0.0, W)],
                       "centre_km": round(c / 1e3, 3), "true_km": round(img.emitter_a_m / 1e3, 3),
                       "error_m": round(c - img.emitter_a_m, 1), "across_km": round(mid / 1e3, 2),
                       "point_m": np.round(ps.to_ground(c, mid), 1).tolist(), "dir": np.round(ps.across, 5).tolist(),
                       "lit_pct": round(float(np.mean(img.js_db > 0)) * 100, 1)})
        p = img.power_db
        na, nr = (p.shape[0] // px) * px, (p.shape[1] // px) * px
        lin = (10 ** (p[:na, :nr] / 10)).reshape(na // px, px, nr // px, px).mean(axis=(1, 3))
        frames.append(10 * np.log10(lin)[::-1])                                        # flight direction up
    lo, hi = np.percentile(np.hstack(frames), [2, 99.7])
    sheet = np.round(255 * np.clip((np.hstack(frames) - lo) / (hi - lo), 0, 1)).astype(np.uint8)
    val, vec = np.linalg.eigh(sc.cov)
    ring = rfi.ellipse(sc.cov, k=float(np.sqrt(-2 * np.log(0.05))), n=73)
    cross = abs(((sc.passes[0].heading_deg - sc.passes[1].heading_deg + 180) % 360) - 180)
    return {"e": float(J[0]), "n": float(J[1]), "erp_w": erp_w, "js_db": round(sat.js_db(erp_w, em.bandwidth_hz), 1),
            "length_km": L / 1e3, "swath_km": W / 1e3, "near_km": round(near / 1e3, 1), "alt_km": sat.altitude_m / 1e3,
            "speed_kms": sat.ground_speed_ms / 1e3, "wavelength_cm": round(sat.wavelength_m * 100, 2),
            "footprint_km": round(sat.footprint_m / 1e3, 2), "sigma_m": round(sc.sigma_m, 1),
            "passes": passes, "found_m": np.round(sc.estimate, 1).tolist(), "found": km(sc.estimate),
            "miss_m": round(float(np.hypot(*sc.estimate)), 1), "cross_deg": round(min(cross, 180 - cross), 1),
            "ellipse_m": np.round(ring + sc.estimate, 1).tolist(),
            "axes_m": np.round(np.sqrt(-2 * np.log(0.05)) * np.sqrt(val[::-1]), 0).tolist(),
            "size": [int(frames[0].shape[1]), int(frames[0].shape[0])], "file": "sar_locate.png",
            "images": {"sar_locate.png": sheet}}


def more(chart, heights_m=None, detail: float = 1.0) -> dict:
    """The six scenarios, keyed by name, with their pictures gathered under ``images``."""
    out = {"spot": spot(detail=detail), "wake": wake(detail=detail), "fakes": fakes(detail=detail), "height": height(chart, heights_m),
           "ghosts": ghosts(detail=detail), "locate": locate()}
    images = {}
    for scenario in out.values():
        images.update(scenario.pop("images"))
    return {**out, "images": images}
