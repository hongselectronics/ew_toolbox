"""Cross-check against ewgeo, an independent geolocation library.

ewgeo (https://pypi.org/project/ewgeo/, MIT) is the Python companion to N. A. O'Donoughue's
*Emitter Detection and Geolocation for Electronic Warfare* (Artech House, 2019) and
*Practical Geolocation for Electronic Warfare Using MATLAB* (Artech House, 2022). It was
written independently of this package, so agreement between the two is evidence that the
geometry, the measurement models and the error ellipses here are right.

ewgeo is optional and is not needed by anything else in this package. It needs Python 3.12
or newer: ``pip install ewgeo``.

What is compared:

* coordinate conversions (geodetic, ECEF, local east/north/up);
* the TDOA and FDOA measurement models;
* the error ellipse of a surface fix against ewgeo's Cramer-Rao bound, with the emitter's
  height held fixed. ewgeo applies the constraint through its gradient; the local vertical
  is supplied for that here.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from .geodesy import C, LocalFrame, ecef2lla, enu_basis, lla2ecef
from .scenarios import fdoa_scene, tdoa_scene
from .solver import locate

POINTS_LLA = ((39.78, -84.08, 250.0), (-33.9, 151.2, 30.0), (71.0, 25.0, 0.0), (0.0, 0.0, 0.0), (-89.0, -120.0, 2800.0),
              (35.0, -106.5, 9000.0))
EMITTERS_KM = ((9.0, 9.0), (30.0, -5.0), (60.0, 40.0), (-25.0, 55.0), (3.0, 8.0))


@dataclass
class Check:
    name: str
    cases: int
    difference: float      # worst case over the cases
    unit: str              # "m", "Hz" or "relative"
    tolerance: float

    @property
    def ok(self) -> bool:
        return bool(self.difference <= self.tolerance)


def available() -> bool:
    try:
        import ewgeo  # noqa: F401
    except ImportError:
        return False
    return True


def version() -> str:
    from importlib.metadata import version as _v

    return _v("ewgeo")


def _vertical(u):
    """Constraint gradient for "height is known": the local vertical, one column per source position."""
    def grad(xs):
        xs = np.asarray(xs)
        return np.repeat(u[:, None], 1 if xs.ndim == 1 else xs.shape[1], axis=1)
    return grad


def _en_block(crlb, x):
    c = crlb[0] if isinstance(crlb, list) else crlb
    lat, lon, _ = ecef2lla(x)
    e, n, _ = enu_basis(lat, lon)
    b = np.vstack([e, n])
    return b @ np.asarray(c.cov) @ b.T


def _rel(a, b) -> float:
    return float(np.abs(np.asarray(a) - np.asarray(b)).max() / np.abs(np.asarray(b)).max())


def run_crosscheck() -> list[Check]:
    """Run every comparison. Raises ImportError when ewgeo is not installed."""
    from ewgeo.fdoa import model as fdoa_model
    from ewgeo.hybrid import perf as hybrid_perf
    from ewgeo.tdoa import model as tdoa_model
    from ewgeo.tdoa import perf as tdoa_perf
    from ewgeo.utils import coordinates as co
    from ewgeo.utils.covariance import CovarianceMatrix

    out: list[Check] = []

    # --- coordinates ---------------------------------------------------------------------------
    d = [np.abs(lla2ecef(*p) - np.ravel(co.lla_to_ecef(*p, angle_units="deg", dist_units="m"))).max() for p in POINTS_LLA]
    out.append(Check("geodetic to ECEF", len(d), float(max(d)), "m", 1e-3))

    d = []
    for p in POINTS_LLA:
        x = lla2ecef(*p)
        lat, lon, h = ecef2lla(x)
        lat2, lon2, h2 = (float(np.ravel(v)[0]) for v in co.ecef_to_lla(*x, angle_units="deg", dist_units="m"))
        back = lla2ecef(lat2, lon2, h2)                  # compare as positions, so the poles need no special care
        d.append(np.abs(lla2ecef(lat, lon, h) - back).max())
    out.append(Check("ECEF to geodetic", len(d), float(max(d)), "m", 1e-3))

    d = []
    for lat, lon, h in POINTS_LLA[:3]:
        fr = LocalFrame(lat, lon, h)
        for enu in ((1.0e3, 2.0e3, 0.0), (-40e3, 25e3, 300.0), (150e3, -90e3, 8e3)):
            theirs = np.ravel(co.enu_to_ecef(*enu, lat, lon, h, angle_units="deg", dist_units="m"))
            d.append(np.abs(fr.enu2ecef(*enu) - theirs).max())
    out.append(Check("local east/north/up to ECEF", len(d), float(max(d)), "m", 1e-3))

    # --- TDOA: model and error ellipse ---------------------------------------------------------
    d_model, d_cov = [], []
    for em in EMITTERS_KM:
        for sig_ns in (30.0, 100.0):
            sc = tdoa_scene(emitter_km=em, sigma_ns=sig_ns)
            sites, x = sc.problem.S, sc.x_true
            theirs = np.ravel(tdoa_model.measurement(x_sensor=sites.T, x_source=x, ref_idx=0))
            d_model.append(np.abs(sc.problem.model(x) * C - theirs).max())
            fix = locate(sc.problem, sc.problem.model(x), sc.frame, sc.h_m, x0=x)
            lat, lon, _ = ecef2lla(x)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                crlb = tdoa_perf.compute_crlb(x_sensor=sites.T, x_source=x, ref_idx=0, do_resample=True,
                                              cov=CovarianceMatrix(np.eye(len(sites)) * (sig_ns * 1e-9) ** 2),
                                              variance_is_toa=True, eq_constraints_grad=[_vertical(enu_basis(lat, lon)[2])])
            d_cov.append(_rel(fix.cov_en, _en_block(crlb, x)))
    out.append(Check("TDOA range differences", len(d_model), float(max(d_model)), "m", 1e-6))
    out.append(Check("TDOA error ellipse vs Cramer-Rao bound", len(d_cov), float(max(d_cov)), "relative", 1e-3))

    # --- FDOA: model, and TDOA + FDOA error ellipse over several snapshots ---------------------
    d_model, d_cov = [], []
    f0, sig_t, sig_f = 1.0e9, 100e-9, 0.1
    for em in ((5.0, 20.0), (-20.0, 35.0), (30.0, 10.0)):
        for times in ((0.0,), (0.0, 6.0, 12.0)):
            sc = fdoa_scene(emitter_km=em, times_s=times, f0_hz=f0, sigma_tdoa_ns=sig_t * 1e9, sigma_fdoa_hz=sig_f)
            prob, x = sc.problem, sc.x_true
            states = [p.state(t) for t in prob.times for p in prob.platforms]
            pos = np.array([s[0] for s in states]).T                     # (3, platforms x snapshots)
            vel = np.array([s[1] for s in states]).T
            n_plat, n_pairs = len(prob.platforms), len(prob.times)
            pairs = np.array([[k * n_plat + 1 for k in range(n_pairs)], [k * n_plat for k in range(n_pairs)]])
            rrdoa = np.ravel(fdoa_model.measurement(x_sensor=pos, x_source=x, v_sensor=vel, ref_idx=pairs))
            ours = np.array([prob.snapshot(x, t)[1] for t in prob.times])            # FDOA in Hz, one per snapshot
            d_model.append(np.abs(ours - f0 / C * rrdoa).max())
            fix = locate(prob, prob.model(x), sc.frame, sc.h_m, x0=x)
            cov = np.diag([(sig_t * C) ** 2] * n_pairs + [(sig_f * C / f0) ** 2] * n_pairs)
            lat, lon, _ = ecef2lla(x)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                crlb = hybrid_perf.compute_crlb(x_source=x, cov=CovarianceMatrix(cov), x_tdoa=pos, x_fdoa=pos, v_fdoa=vel,
                                                tdoa_ref_idx=pairs, fdoa_ref_idx=pairs, do_resample=False,
                                                eq_constraints_grad=[_vertical(enu_basis(lat, lon)[2])])
            d_cov.append(_rel(fix.cov_en, _en_block(crlb, x)))
    out.append(Check("FDOA (Doppler differences)", len(d_model), float(max(d_model)), "Hz", 1e-6))
    out.append(Check("TDOA + FDOA error ellipse vs Cramer-Rao bound", len(d_cov), float(max(d_cov)), "relative", 2e-3))
    return out


def report_lines(checks: list[Check]) -> list[str]:
    lines = [f"Cross-check against ewgeo {version()}",
             f"{'comparison':<48} {'cases':>5} {'worst difference':>20} {'limit':>10}"]
    for c in checks:
        diff = f"{c.difference:.1e} {c.unit}" if c.unit != "relative" else f"{100 * c.difference:.4f} %"
        lim = f"{c.tolerance:.0e} {c.unit}" if c.unit != "relative" else f"{100 * c.tolerance:g} %"
        lines.append(f"{c.name:<48} {c.cases:5d} {diff:>20} {lim:>10}  {'ok' if c.ok else 'DIFFERS'}")
    return lines
