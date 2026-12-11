"""Reproducible benchmark harness for pulse deinterleaving algorithms.

Each sweep varies one difficulty axis while holding the others at a baseline,
runs every (method, presort) configuration on ``trials`` random scenarios per
point, and records one row per run. Scenario seeds depend only on
(sweep, value index, trial), so every algorithm sees identical pulse streams
and results are reproducible run to run and machine to machine.
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import numpy as np

from .algorithms import METHODS, DeinterleaveConfig, deinterleave
from .metrics import score
from .scenario import Receiver, Scenario, random_scenario


@dataclass
class Baseline:
    n_emitters: int = 4
    modes: tuple[str, ...] = ("constant", "jitter", "stagger")
    jitter_frac: float = 0.05
    duration_s: float = 0.1
    receiver: Receiver = field(default_factory=lambda: Receiver(miss_prob=0.05))


def _make(b: Baseline, seed: int) -> Scenario:
    return random_scenario(
        b.n_emitters, seed=seed, modes=b.modes, duration_s=b.duration_s,
        jitter_frac=b.jitter_frac, receiver=b.receiver,
    )


# name -> (axis label, values, function(baseline, value) -> baseline)
SWEEPS: dict[str, tuple[str, list[float], Callable[[Baseline, float], Baseline]]] = {
    "n_emitters": ("Number of emitters", [1, 2, 4, 6, 8, 10],
                   lambda b, v: replace(b, n_emitters=int(v))),
    "miss_prob": ("Missed-pulse probability", [0.0, 0.05, 0.1, 0.2, 0.3],
                  lambda b, v: replace(b, receiver=replace(b.receiver, miss_prob=v))),
    "jitter": ("PRI jitter (fraction of PRI, all emitters jittered)", [0.0, 0.02, 0.05, 0.08, 0.12],
               lambda b, v: replace(b, modes=("jitter",), jitter_frac=v)),
    "spurious_rate": ("Spurious pulse rate (pulses/s)", [0, 1_000, 3_000, 6_000, 10_000],
                      lambda b, v: replace(b, receiver=replace(b.receiver, spurious_rate_hz=v))),
}

FIELDS = ("sweep", "value", "trial", "seed", "method", "presort", "n_pulses",
          "ari", "pulse_accuracy", "recovery", "n_true", "n_pred", "n_recovered",
          "n_false", "pri_rel_err", "assigned_frac", "runtime_s")


def run_sweep(
    sweep: str,
    trials: int = 5,
    methods: tuple[str, ...] = METHODS,
    presort_options: tuple[bool, ...] = (False, True),
    baseline: Baseline | None = None,
    values: list[float] | None = None,
    config: DeinterleaveConfig | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[dict]:
    if sweep not in SWEEPS:
        raise ValueError(f"sweep must be one of {list(SWEEPS)}")
    _, default_values, apply = SWEEPS[sweep]
    base = baseline or Baseline()
    cfg0 = config or DeinterleaveConfig()
    rows = []
    for vi, v in enumerate(values if values is not None else default_values):
        b = apply(base, v)
        for trial in range(trials):
            seed = _stable_seed(sweep, vi, trial)
            sc = _make(b, seed)
            pdws = sc.generate()
            for m in methods:
                for ps in presort_options:
                    t0 = time.perf_counter()
                    res = deinterleave(pdws, m, replace(cfg0, presort=ps))
                    dt = time.perf_counter() - t0
                    s = score(sc, pdws.label, res)
                    rows.append({"sweep": sweep, "value": v, "trial": trial, "seed": seed,
                                 "method": m, "presort": ps, "n_pulses": len(pdws),
                                 **s.as_dict(), "runtime_s": dt})
            if progress:
                progress(f"{sweep}={v} trial {trial + 1}/{trials}")
    return rows


def _stable_seed(sweep: str, vi: int, trial: int) -> int:
    """Seed that does not depend on Python's per-process string hashing."""
    h = sum((i + 1) * ord(c) for i, c in enumerate(sweep)) % 1000
    return h * 100_000 + vi * 1_000 + trial


def summarize(rows: list[dict], metric: str = "recovery") -> dict[tuple[str, bool], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(method, presort) -> (values, mean, std) of ``metric`` across trials."""
    out = {}
    for key in sorted({(r["method"], r["presort"]) for r in rows}):
        vals = sorted({r["value"] for r in rows})
        means, stds = [], []
        for v in vals:
            x = np.array([r[metric] for r in rows if (r["method"], r["presort"]) == key and r["value"] == v], float)
            x = x[~np.isnan(x)]
            means.append(x.mean() if x.size else np.nan)
            stds.append(x.std() if x.size else np.nan)
        out[key] = (np.array(vals, float), np.array(means), np.array(stds))
    return out


def write_csv(rows: list[dict], path: str | Path) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in FIELDS})


def read_csv(path: str | Path) -> list[dict]:
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            for k in ("value", "ari", "pulse_accuracy", "recovery", "pri_rel_err", "assigned_frac", "runtime_s"):
                r[k] = float(r[k])
            for k in ("trial", "seed", "n_pulses", "n_true", "n_pred", "n_recovered", "n_false"):
                r[k] = int(r[k])
            r["presort"] = r["presort"] == "True"
            rows.append(r)
    return rows
