"""What every receiver in the mission could hear: the emitters, when each radiates, and the path to each receiver.

:func:`mission_scene` takes the mission on the invented coast (:mod:`ew_toolbox.ops.mission`) and turns its
units into emitters with signal parameters of their own, and its record of each run into timelines: when
each emitter radiates, which aircraft a fire-control radar has locked, when a platform is lost. It also
works out the loss over the relief along every path from an emitter to a receiver, sampled every few
seconds. Everything comes out as plain numbers, so the same scene can go to the browser view
(``docs/specan``) or to :mod:`.core`, the reference model that turns it into spectra.

Every emitter is invented and every parameter notional. Frequencies, pulse widths and repetition intervals
were picked to make the bands easy to tell apart on a display, not to describe any real system.
"""

from __future__ import annotations

import base64

import numpy as np

from ..terrain.model import EARTH_RADIUS_M, C, knife_edge_loss_db

K_FACTOR = 4.0 / 3.0
STEP_S = 2.0                      # the paths and tracks are sampled this often
LOSS_STEPS_PER_DB = 2             # terrain loss is stored as uint8 in half decibels
PROFILE_SAMPLES = 64

# The emitter library. Each entry is attached to a unit of the mission by its id. "ant" is the antenna:
#   scan    rotates once every period_s
#   sector  a fire-control radar: sweeps half_deg either side of center_deg until it locks, then stares at what it holds
#   toward  points at another unit (a radio link at its command post)
#   fixed   points along center_deg (the stand-off jammer, at the coast)
#   omni    the same gain all round
#   up      points at the sky; floor_db is what reaches the horizon
LIBRARY = [
    dict(id="R1", unit="R1", name="Search radar West", kind="pulse", f_hz=1.280e9, pw_s=20e-6, pri_s=2.5e-3, erp_dbw=85.0,
         agile_hz=50e6, ant=dict(type="scan", period_s=10.0, phase=0.13, beam_deg=2.0, floor_db=-28.0)),
    dict(id="R2", unit="R2", name="Search radar East", kind="pulse", f_hz=1.330e9, pw_s=20e-6, pri_s=2.7e-3, erp_dbw=85.0,
         agile_hz=50e6, ant=dict(type="scan", period_s=10.0, phase=0.61, beam_deg=2.0, floor_db=-28.0)),
    dict(id="A", unit="A", name="Early-warning aircraft", kind="pulse", f_hz=3.050e9, pw_s=2e-6, pri_s=333e-6, erp_dbw=82.0,
         agile_hz=75e6, ant=dict(type="scan", period_s=10.0, phase=0.37, beam_deg=3.0, floor_db=-25.0)),
    dict(id="B1", unit="B1", name="Battery 1 fire control", kind="pulse", f_hz=9.100e9, pw_s=1e-6, pri_s=100e-6, erp_dbw=80.0,
         track_pw_s=0.5e-6, track_pri_s=50e-6, agile_hz=250e6,
         ant=dict(type="sector", period_s=2.0, phase=0.2, beam_deg=2.0, floor_db=-30.0, center_deg=180.0, half_deg=60.0)),
    dict(id="B2", unit="B2", name="Battery 2 fire control", kind="pulse", f_hz=9.120e9, pw_s=1e-6, pri_s=110e-6, erp_dbw=80.0,
         track_pw_s=0.5e-6, track_pri_s=55e-6, agile_hz=250e6,
         ant=dict(type="sector", period_s=2.0, phase=0.7, beam_deg=2.0, floor_db=-30.0, center_deg=180.0, half_deg=60.0)),
    dict(id="D1", unit="D1", name="Decoy 1", kind="pulse", f_hz=9.100e9, pw_s=1e-6, pri_s=100e-6, erp_dbw=60.0,
         ant=dict(type="omni")),
    dict(id="D2", unit="D2", name="Decoy 2", kind="pulse", f_hz=9.120e9, pw_s=1e-6, pri_s=110e-6, erp_dbw=60.0,
         ant=dict(type="omni")),
    dict(id="AL", unit="A", name="Early-warning radio link", kind="burst", f_hz=405.0e6, bw_hz=25e3, erp_dbw=20.0,
         burst=dict(period_s=0.25, len_s=0.03, lo_hz=396e6, hi_hz=414e6, chan_hz=25e3),
         ant=dict(type="toward", toward="C", beam_deg=40.0, floor_db=-8.0)),
    dict(id="RS", unit="R2", name="Search radar East satellite terminal", kind="carrier", f_hz=7.985e9, bw_hz=5e6, erp_dbw=50.0,
         ant=dict(type="up", floor_db=-30.0)),
    dict(id="JN", unit="J", name="Stand-off jammer, L band", kind="noise", f_hz=1.300e9, bw_hz=300e6, erp_dbw=33.0,
         ant=dict(type="fixed", center_deg=0.0, beam_deg=70.0, floor_db=-20.0)),
    dict(id="JS", unit="J", name="Stand-off jammer, S band", kind="noise", f_hz=3.000e9, bw_hz=300e6, erp_dbw=33.0,
         ant=dict(type="fixed", center_deg=0.0, beam_deg=70.0, floor_db=-20.0)),
    dict(id="JL", unit="J", name="Stand-off jammer, link band", kind="noise", f_hz=405.0e6, bw_hz=20e6, erp_dbw=33.0,
         ant=dict(type="fixed", center_deg=0.0, beam_deg=70.0, floor_db=-20.0)),
    dict(id="JU", unit="J", name="Stand-off jammer, satellite uplink", kind="noise", f_hz=7.985e9, bw_hz=30e6, erp_dbw=50.0,
         ant=dict(type="up", floor_db=-30.0)),
    dict(id="G", unit="G", name="Navigation jammer", kind="noise", f_hz=1575.42e6, bw_hz=20e6, erp_dbw=10.0, ant=dict(type="omni")),
]

RECEIVERS = [
    dict(id="E1", name="Escort 1 (ESM)", nf_db=8.0, blank=[]),
    dict(id="S1", name="Striker 1 (warning receiver)", nf_db=12.0, blank=[]),
    dict(id="J", name="Stand-off jammer (receiver)", nf_db=8.0, blank=["JN", "JS", "JL", "JU"]),
    dict(id="A", name="Early-warning aircraft (receiver)", nf_db=6.0, blank=["A", "AL"]),
    dict(id="C", name="Command post (ground monitor)", nf_db=6.0, blank=[]),
]


def _runs_s(runs, dt: float) -> list:
    return [[round(a * dt, 3), round(b * dt, 3)] for a, b in runs]


def _clip(runs: list, end: float) -> list:
    return [[a, min(b, end)] for a, b in runs if a < end]


def terrain_loss_db(sheet, tx, rx, f_hz: float, samples: int = PROFILE_SAMPLES) -> np.ndarray:
    """Single knife-edge loss (ITU-R P.526) at the worst point of each path, for arrays of ends (east km, north km, m ASL)."""
    tx, rx = np.broadcast_arrays(np.asarray(tx, float), np.asarray(rx, float))
    t = np.linspace(0.0, 1.0, samples)
    e = tx[:, 0, None] + (rx[:, 0, None] - tx[:, 0, None]) * t
    n = tx[:, 1, None] + (rx[:, 1, None] - tx[:, 1, None]) * t
    ground = sheet.ground_m(e, n)
    za = np.maximum(tx[:, 2], ground[:, 0] + 2.0)
    zb = np.maximum(rx[:, 2], ground[:, -1] + 2.0)
    d = np.maximum(np.hypot(rx[:, 0] - tx[:, 0], rx[:, 1] - tx[:, 1]) * 1e3, 1.0)[:, None]
    d1, d2 = d * t, d * (1 - t)
    bulge = d1 * d2 / (2 * K_FACTOR * EARTH_RADIUS_M)
    ray = za[:, None] + (zb - za)[:, None] * t
    lam = C / f_hz
    with np.errstate(divide="ignore", invalid="ignore"):
        nu = (ground + bulge - ray) * np.sqrt(2 * d / (lam * d1 * d2))
    nu[:, [0, -1]] = -np.inf
    return knife_edge_loss_db(nu.max(axis=1))


def _encode_loss(loss_db: np.ndarray) -> str:
    q = np.clip(np.rint(np.asarray(loss_db) * LOSS_STEPS_PER_DB), 0, 255).astype(np.uint8)
    return base64.b64encode(q.tobytes()).decode("ascii")


def decode_loss(text: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(text), np.uint8).astype(float) / LOSS_STEPS_PER_DB


def _lock_runs(res: dict, dt: float) -> dict:
    out: dict = {}
    for key, runs in res["lock"].items():
        radar, target = key.split("|")
        out.setdefault(radar, []).extend([a * dt, b * dt, target] for a, b in runs)
    for v in out.values():
        v.sort()
    return out


def _timeline(units, res: dict, dt: float, duration: float) -> dict:
    """When each emitter of the library radiates in one run."""
    flags, by_id = res["flags"], {u.id: u for u in units}
    dead = res["dead_at"]
    whole = [[0.0, duration]]
    on: dict = {}
    for spec in LIBRARY:
        eid, uid = spec["id"], spec["unit"]
        if eid in ("R1", "R2", "A", "B1", "B2", "D1", "D2"):
            runs = _runs_s(res["radiating"].get(eid, []), dt)
        elif eid == "AL":                                       # the radio link radiates while it is in use (or jammed)
            runs = [[a * dt, b * dt] for a, b, mode in res["link"].get("A", []) if mode in (2, 4)]
        elif eid == "RS":                                       # the satellite terminal, while the relay carries the tracks
            runs = [[a * dt, b * dt] for a, b, mode in res["link"].get("R2", []) if mode in (3, 4)]
        elif eid in ("JN", "JS"):
            runs = [list(res["jam_s"])] if res.get("jam_s") else []
        elif eid in ("JL", "JU"):
            runs = [list(res["linkjam_s"])] if res.get("linkjam_s") else []
        elif eid == "G":
            runs = whole if flags.get("gnss") else []
        else:
            runs = []
        if uid in dead:
            runs = _clip(runs, float(dead[uid]))
        if uid not in by_id:
            runs = []
        on[eid] = sorted(runs)
    return on


def mission_scene(seed: int = 5, duration_s: float = 2640.0, variants=None, step_s: float = STEP_S, log=None) -> dict:
    """The scene for the browser view and for :mod:`.core`: units, tracks, emitters, receivers, path losses and each run's timelines."""
    from ..ops import invented
    from ..ops.engine import Engine, Rules
    from ..ops.mission import VARIANTS, build

    sheet, rules, dt = invented(), Rules(), 1.0
    keys = list(variants or VARIANTS)
    every = int(round(step_s / dt))
    out_variants, tracks, losses, units_out = {}, {}, {}, None
    for key in keys:
        v = VARIANTS[key]
        units = build(sheet, v["route"], duration_s, dt)
        res = Engine(sheet, units, rules, dt).run(seed=seed, **v["flags"])
        by_id = {u.id: u for u in units}
        if units_out is None:
            units_out = [{"id": u.id, "name": u.name, "side": u.side, "role": u.role, "flies": u.flies} for u in units]
        route = v["route"]
        if route not in tracks:
            tracks[route] = {u.id: (np.round(u.path[::every], 3).T.tolist() if u.flies else np.round(u.path[0], 3).tolist()) for u in units}
            losses[route] = {}
            for rx in RECEIVERS:
                rpath = by_id[rx["id"]].path[::every]
                losses[route][rx["id"]] = {}
                for spec in LIBRARY:
                    if spec["id"] in rx["blank"]:
                        continue
                    tpath = by_id[spec["unit"]].path[::every]
                    losses[route][rx["id"]][spec["id"]] = _encode_loss(terrain_loss_db(sheet, tpath, rpath, spec["f_hz"]))
            if log:
                log(f"  paths for the route '{route}'")
        flags = res["flags"]
        out_variants[key] = {"label": v["label"], "route": route, "agile": bool(flags.get("agile")), "hop": bool(flags.get("hop")),
                             "on": _timeline(units, res, dt, duration_s), "lock": _lock_runs(res, dt),
                             "dead": {k: float(t) for k, t in res["dead_at"].items()},
                             "events": [e for e in res["events"] if e["kind"] not in ("formation",)]}
    return {"id": "specan", "sheet": sheet.name, "duration": duration_s, "step_s": step_s, "steps": int(duration_s / step_s) + 1,
            "extent": [sheet.e0, sheet.e1, sheet.n0, sheet.n1], "coast": sheet.coastline(),
            "units": units_out, "tracks": tracks, "emitters": LIBRARY, "receivers": RECEIVERS, "loss": losses,
            "loss_steps_per_db": LOSS_STEPS_PER_DB, "variants": out_variants, "order": keys,
            "default": "protected" if "protected" in keys else keys[0]}
