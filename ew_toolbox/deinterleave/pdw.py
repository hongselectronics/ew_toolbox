"""Pulse descriptor word (PDW) container.

A PDW stream is the standard intermediate product of an ESM/ELINT receiver:
one record per detected pulse. All quantities are SI units:

* ``toa``  - time of arrival (s)
* ``freq`` - carrier frequency (Hz)
* ``pw``   - pulse width (s)
* ``amp``  - received amplitude (dB, arbitrary reference)
* ``aoa``  - angle of arrival (degrees, 0-360), optional. ``NaN`` where the
  receiver did not measure a bearing; streams without AOA carry all-NaN.
* ``label`` - ground-truth emitter index (``-1`` = spurious/noise pulse).
  Real receiver data has no labels; synthetic data carries them so that
  deinterleaving output can be scored.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_COLUMNS = ("toa_s", "freq_hz", "pw_s", "amp_db", "label")


@dataclass
class PDWs:
    toa: np.ndarray
    freq: np.ndarray
    pw: np.ndarray
    amp: np.ndarray
    label: np.ndarray = field(default=None)  # type: ignore[assignment]
    aoa: np.ndarray = field(default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.toa = np.asarray(self.toa, dtype=float)
        n = self.toa.size
        self.freq = np.asarray(self.freq, dtype=float)
        self.pw = np.asarray(self.pw, dtype=float)
        self.amp = np.asarray(self.amp, dtype=float)
        if self.label is None:
            self.label = np.full(n, -1, dtype=int)
        self.label = np.asarray(self.label, dtype=int)
        if self.aoa is None:
            self.aoa = np.full(n, np.nan)
        self.aoa = np.asarray(self.aoa, dtype=float)
        for name in ("freq", "pw", "amp", "label", "aoa"):
            if getattr(self, name).size != n:
                raise ValueError(f"{name} has {getattr(self, name).size} entries, expected {n}")

    def __len__(self) -> int:
        return int(self.toa.size)

    @property
    def has_aoa(self) -> bool:
        return bool(np.isfinite(self.aoa).any())

    @classmethod
    def empty(cls) -> "PDWs":
        z = np.zeros(0)
        return cls(z, z, z, z, np.zeros(0, dtype=int))

    @classmethod
    def concatenate(cls, parts: list["PDWs"]) -> "PDWs":
        parts = [p for p in parts if len(p)]
        if not parts:
            return cls.empty()
        return cls(
            np.concatenate([p.toa for p in parts]),
            np.concatenate([p.freq for p in parts]),
            np.concatenate([p.pw for p in parts]),
            np.concatenate([p.amp for p in parts]),
            np.concatenate([p.label for p in parts]),
            np.concatenate([p.aoa for p in parts]),
        )

    def subset(self, index: np.ndarray) -> "PDWs":
        return PDWs(self.toa[index], self.freq[index], self.pw[index], self.amp[index], self.label[index],
                    self.aoa[index])

    def with_labels(self, labels: np.ndarray) -> "PDWs":
        """Copy with ``label`` replaced (e.g. by a deinterleaver's output), keeping every other column."""
        return PDWs(self.toa, self.freq, self.pw, self.amp, np.asarray(labels, dtype=int), self.aoa)

    def sorted(self) -> "PDWs":
        return self.subset(np.argsort(self.toa, kind="stable"))

    @property
    def duration(self) -> float:
        return float(self.toa.max() - self.toa.min()) if len(self) > 1 else 0.0

    def to_csv(self, path: str | Path) -> None:
        aoa = self.has_aoa  # the aoa_deg column is written only when the stream has bearings
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(_COLUMNS + (("aoa_deg",) if aoa else ()))
            for i, row in enumerate(zip(self.toa, self.freq, self.pw, self.amp, self.label)):
                out = [f"{row[0]:.12e}", f"{row[1]:.6e}", f"{row[2]:.6e}", f"{row[3]:.3f}", int(row[4])]
                w.writerow(out + ([f"{self.aoa[i]:.3f}"] if aoa else []))

    @classmethod
    def from_csv(cls, path: str | Path) -> "PDWs":
        with open(path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            return cls.empty()
        col = lambda k: np.array([float(r[k]) for r in rows])  # noqa: E731
        label = np.array([int(r["label"]) for r in rows]) if "label" in rows[0] else None
        aoa = col("aoa_deg") if "aoa_deg" in rows[0] else None
        return cls(col("toa_s"), col("freq_hz"), col("pw_s"), col("amp_db"), label, aoa)
