"""Synthetic, generic pulse-environment generator.

Every emitter here is a *generic textbook* parameter set (PRI modulation
types as described in open literature, e.g. Wiley, "ELINT: The Interception
and Analysis of Radar Signals"). Nothing represents a real system.

A :class:`Scenario` is a list of :class:`Emitter` definitions plus a
:class:`Receiver` model that adds the impairments a real ESM receiver sees:
measurement noise, missed pulses, spurious pulses, sensitivity limits and
pulse-overlap blanking. Generation is fully deterministic for a given seed,
so benchmark results are reproducible.

Three optional receiver effects are off by default: a detection probability
that rises smoothly through the sensitivity level instead of a hard cut
(``detect_width_db``), a saturation level that clips strong pulses
(``saturation_db``), and arrival-time noise that grows as pulses get weaker
(``toa_knee_db``). A scanning emitter's antenna can be a Gaussian beam or an
aperture pattern with real sidelobes (:mod:`.antenna`).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .antenna import PATTERNS, pattern_db
from .pdw import PDWs

PRI_MODES = ("constant", "jitter", "stagger", "dwell_switch", "sliding")


@dataclass
class Emitter:
    """Generic pulsed emitter.

    ``pri_s`` meaning depends on ``pri_mode``:

    * ``constant``     - single PRI
    * ``jitter``       - mean PRI; each interval is ``pri*(1+U(-j, j))``
    * ``stagger``      - list of sub-intervals repeated in order
    * ``dwell_switch`` - list of PRIs, each held for ``pulses_per_dwell`` pulses
    * ``sliding``      - ``[pri_min, pri_max]``, ramped over ``pulses_per_dwell`` pulses
    """

    name: str
    pri_mode: str
    pri_s: list[float]
    freq_hz: float
    pw_s: float
    amp_db: float = 0.0
    jitter_frac: float = 0.0
    pulses_per_dwell: int = 32
    freq_agile_hz: float = 0.0  # >0: carrier drawn uniformly in freq_hz +/- agile/2 each pulse
    scan_period_s: float = 0.0  # 0 = steady (no scan modulation)
    beamwidth_deg: float = 3.0
    sidelobe_db: float = -25.0
    start_s: float | None = None  # None = random start phase
    aoa_deg: float | None = None  # bearing from the receiver at t = 0 (None = no AOA measured)
    aoa_rate_dps: float = 0.0  # bearing rate, deg/s (a moving platform)
    on_s: list[float] | None = None  # [t_on, t_off]: the emitter radiates only inside this window
    pattern: str = "gaussian"  # antenna pattern of a scanning emitter: gaussian, sinc or cosine (see antenna.py)
    scan_clockwise: bool = True  # seen from above; the beam's azimuth increases with time
    scan_ripple: float = 0.0  # rotation rate varies by this fraction, once per turn (wind on the antenna)
    scan_ripple_deg: float = 0.0  # azimuth at which the antenna runs fastest

    def __post_init__(self) -> None:
        if self.pri_mode not in PRI_MODES:
            raise ValueError(f"pri_mode must be one of {PRI_MODES}")
        if self.pattern not in PATTERNS:
            raise ValueError(f"pattern must be one of {PATTERNS}")
        if isinstance(self.pri_s, (int, float)):
            self.pri_s = [float(self.pri_s)]
        self.pri_s = [float(p) for p in self.pri_s]
        if any(p <= 0 for p in self.pri_s):
            raise ValueError("PRIs must be positive")
        if self.pri_mode == "sliding" and len(self.pri_s) != 2:
            raise ValueError("sliding PRI needs [pri_min, pri_max]")

    @property
    def mean_pri(self) -> float:
        if self.pri_mode in ("constant", "jitter"):
            return self.pri_s[0]
        return float(np.mean(self.pri_s))

    @property
    def nominal_pri(self) -> float | None:
        """PRI an ideal deinterleaver should report (stagger -> frame period).

        ``None`` for modes with no single characteristic PRI.
        """
        if self.pri_mode in ("constant", "jitter"):
            return self.pri_s[0]
        if self.pri_mode == "stagger":
            return float(sum(self.pri_s))
        return None

    def bearing(self, toa: np.ndarray) -> np.ndarray:
        """True bearing (deg, 0-360) at each time; NaN when the emitter has no ``aoa_deg``."""
        toa = np.asarray(toa, dtype=float)
        if self.aoa_deg is None:
            return np.full(toa.shape, np.nan)
        return (self.aoa_deg + self.aoa_rate_dps * toa) % 360.0

    def intervals(self, n: int, rng: np.random.Generator) -> np.ndarray:
        p = np.asarray(self.pri_s)
        k = np.arange(n)
        if self.pri_mode == "constant":
            return np.full(n, p[0])
        if self.pri_mode == "jitter":
            return p[0] * (1.0 + rng.uniform(-self.jitter_frac, self.jitter_frac, n))
        if self.pri_mode == "stagger":
            return p[k % p.size]
        if self.pri_mode == "dwell_switch":
            return p[(k // self.pulses_per_dwell) % p.size]
        # sliding: sawtooth from pri_min to pri_max
        frac = (k % self.pulses_per_dwell) / max(self.pulses_per_dwell - 1, 1)
        return p[0] + (p[1] - p[0]) * frac

    def emit(self, duration_s: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """True (time, freq, pw, amp) of every pulse sent, before the antenna scan and the ``on_s`` window."""
        start = rng.uniform(0, self.mean_pri * len(self.pri_s)) if self.start_s is None else self.start_s
        n = int(np.ceil((duration_s - start) / min(self.pri_s))) + 2
        if n <= 0:
            z = np.zeros(0)
            return z, z, z, z
        offset = int(rng.integers(0, 10_000))  # random position within stagger/dwell cycle
        iv = self.intervals(n + offset, rng)[offset:]
        toa = start + np.concatenate([[0.0], np.cumsum(iv[:-1])])
        toa = toa[toa < duration_s]
        m = toa.size
        if self.freq_agile_hz > 0:
            freq = self.freq_hz + rng.uniform(-0.5, 0.5, m) * self.freq_agile_hz
        else:
            freq = np.full(m, self.freq_hz)
        return toa, freq, np.full(m, self.pw_s), np.full(m, self.amp_db)

    def boresight_deg(self, t, phase_deg: float):
        """Azimuth the beam points at (deg clockwise from north, not wrapped) at time(s) ``t``.

        ``phase_deg`` is where the scan is at t = 0. With ``scan_ripple`` the rotation rate is
        ``(1 + ripple cos(mean angle - scan_ripple_deg))`` times its mean, so the pointing runs
        ahead of and behind a steady rotation by up to ``ripple`` radians, once per turn.
        """
        mean = 360.0 * np.asarray(t, dtype=float) / self.scan_period_s + phase_deg
        if self.scan_ripple:
            mean = mean + np.degrees(self.scan_ripple) * np.sin(np.radians(mean - self.scan_ripple_deg))
        return mean if self.scan_clockwise else -mean

    def scan_gain_db(self, t, look_deg, phase_deg: float):
        """Antenna gain (dB, 0 at the peak) towards azimuth ``look_deg`` at time(s) ``t``."""
        theta = (self.boresight_deg(t, phase_deg) - look_deg) % 360.0
        theta = np.minimum(theta, 360.0 - theta)  # angle off boresight
        return pattern_db(theta, self.beamwidth_deg, self.pattern, self.sidelobe_db)

    def generate(self, duration_s: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return true (toa, freq, pw, amp) before receiver impairments, for a receiver due north of the emitter."""
        toa, freq, pw, amp = self.emit(duration_s, rng)
        if toa.size == 0:
            return toa, freq, pw, amp
        if self.scan_period_s > 0:
            amp = amp + self.scan_gain_db(toa, 0.0, rng.uniform(0, 360))
        if self.on_s is not None:
            on = (toa >= self.on_s[0]) & (toa < self.on_s[1])
            toa, freq, pw, amp = toa[on], freq[on], pw[on], amp[on]
        return toa, freq, pw, amp


@dataclass
class Receiver:
    """ESM receiver impairment model."""

    toa_noise_s: float = 50e-9
    freq_noise_hz: float = 1e6
    pw_noise_frac: float = 0.02
    amp_noise_db: float = 1.0
    miss_prob: float = 0.0
    spurious_rate_hz: float = 0.0
    sensitivity_db: float = -60.0
    dead_time_s: float = 0.0  # blanking after each pulse (models pulse-on-pulse loss)
    band_hz: tuple[float, float] = (2e9, 18e9)
    aoa_noise_deg: float = 3.0  # bearing error per pulse; used only when emitters carry ``aoa_deg``
    detect_width_db: float = 0.0  # >0: detection probability rises smoothly through sensitivity_db (logistic, this scale)
    saturation_db: float | None = None  # measured amplitudes are clipped at this level
    toa_knee_db: float | None = None  # TOA noise grows as 1/voltage for pulses weaker than sensitivity_db + this

    def toa_factor(self, amp_db):
        """Factor on ``toa_noise_s`` for pulses of true amplitude ``amp_db`` (1 above the knee)."""
        if self.toa_knee_db is None:
            return 1.0
        return 10 ** (np.maximum(self.sensitivity_db + self.toa_knee_db - np.asarray(amp_db, dtype=float), 0.0) / 20)

    def detected(self, amp_true_db, amp_measured_db, u):
        """Which pulses are detected; ``u`` holds one uniform random number per pulse.

        By default a pulse is detected when its measured amplitude reaches ``sensitivity_db`` (and it
        is not one of the ``miss_prob`` random losses). With ``detect_width_db`` the probability is
        instead a smooth function of the true amplitude: half at ``sensitivity_db``, 95 % three
        widths above it.
        """
        if self.detect_width_db <= 0:
            return (amp_measured_db >= self.sensitivity_db) & (u >= self.miss_prob)
        pd = 1.0 / (1.0 + np.exp(-(np.asarray(amp_true_db, dtype=float) - self.sensitivity_db) / self.detect_width_db))
        return u < (1.0 - self.miss_prob) * pd

    def clip(self, amp_db):
        return amp_db if self.saturation_db is None else np.minimum(amp_db, self.saturation_db)


@dataclass
class Scenario:
    emitters: list[Emitter]
    receiver: Receiver = field(default_factory=Receiver)
    duration_s: float = 0.2
    seed: int = 0

    def generate(self) -> PDWs:
        rng = np.random.default_rng(self.seed)
        rx = self.receiver
        parts = []
        for idx, em in enumerate(self.emitters):
            toa, freq, pw, amp = em.generate(self.duration_s, rng)
            parts.append(PDWs(toa, freq, pw, amp, np.full(toa.size, idx), em.bearing(toa)))
        n_spur = rng.poisson(rx.spurious_rate_hz * self.duration_s) if rx.spurious_rate_hz > 0 else 0
        if n_spur:
            pws = [e.pw_s for e in self.emitters] or [1e-6]
            parts.append(
                PDWs(
                    rng.uniform(0, self.duration_s, n_spur),
                    rng.uniform(rx.band_hz[0], rx.band_hz[1], n_spur),
                    rng.uniform(min(pws) * 0.5, max(pws) * 1.5, n_spur),
                    rng.uniform(rx.sensitivity_db, max([e.amp_db for e in self.emitters] or [0.0]), n_spur),
                    np.full(n_spur, -1),
                )
            )
        p = PDWs.concatenate(parts).sorted()
        n = len(p)
        if n == 0:
            return p
        # Measurement noise
        toa = p.toa + rng.normal(0, rx.toa_noise_s, n) * rx.toa_factor(p.amp)
        freq = p.freq + rng.normal(0, rx.freq_noise_hz, n)
        pw = p.pw * (1.0 + rng.normal(0, rx.pw_noise_frac, n))
        amp = p.amp + rng.normal(0, rx.amp_noise_db, n)
        keep = rx.detected(p.amp, amp, rng.random(n))
        amp = rx.clip(amp)
        aoa = p.aoa
        if p.has_aoa:
            # Drawn after every other random number, so scenes without bearings are unchanged.
            aoa = np.where(p.label < 0, rng.uniform(0, 360, n), aoa + rng.normal(0, rx.aoa_noise_deg, n)) % 360.0
        p = PDWs(toa, freq, np.abs(pw), amp, p.label, aoa).subset(keep).sorted()
        if rx.dead_time_s > 0 and len(p):
            p = p.subset(_blank(p.toa, p.pw, rx.dead_time_s))
        return p

    # ---- serialization -------------------------------------------------
    def to_dict(self) -> dict:
        d = asdict(self)
        d["receiver"]["band_hz"] = list(self.receiver.band_hz)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Scenario":
        rx = dict(d.get("receiver", {}))
        if "band_hz" in rx:
            rx["band_hz"] = tuple(rx["band_hz"])
        return cls(
            emitters=[Emitter(**e) for e in d["emitters"]],
            receiver=Receiver(**rx),
            duration_s=float(d.get("duration_s", 0.2)),
            seed=int(d.get("seed", 0)),
        )

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_json(cls, path: str | Path) -> "Scenario":
        return cls.from_dict(json.loads(Path(path).read_text()))


def _blank(toa: np.ndarray, pw: np.ndarray, dead_time: float) -> np.ndarray:
    """Indices of pulses that survive receiver blanking (earliest pulse wins)."""
    keep = []
    busy_until = -np.inf
    for i, (t, w) in enumerate(zip(toa, pw)):
        if t >= busy_until:
            keep.append(i)
            busy_until = t + w + dead_time
    return np.asarray(keep, dtype=int)


def random_scenario(
    n_emitters: int,
    seed: int = 0,
    modes: tuple[str, ...] = ("constant", "jitter", "stagger"),
    duration_s: float = 0.2,
    pri_range_s: tuple[float, float] = (100e-6, 1.5e-3),
    jitter_frac: float = 0.05,
    receiver: Receiver | None = None,
    scan: bool = False,
) -> Scenario:
    """Draw a random generic scenario.

    PRIs are drawn log-uniformly and forced to be pairwise distinct (>=3 %)
    and not near-harmonic, so that the ground truth is well posed.
    """
    rng = np.random.default_rng(seed)
    lo, hi = pri_range_s
    emitters: list[Emitter] = []
    used: list[float] = []
    attempts = 0
    while len(emitters) < n_emitters:
        attempts += 1
        if attempts > 10_000:
            raise RuntimeError("could not draw distinct PRIs; widen pri_range_s")
        mode = modes[int(rng.integers(len(modes)))]
        base = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        if mode == "stagger":
            k = int(rng.integers(2, 5))
            base = min(base, 0.8 * hi)  # keep the frame period inside the analysis window
            pri = list(base * rng.uniform(0.7, 1.3, k))
            char = sum(pri)
        elif mode == "dwell_switch":
            pri = list(base * rng.uniform(0.6, 1.4, int(rng.integers(2, 4))))
            char = pri[0]
        elif mode == "sliding":
            pri = [base, base * rng.uniform(1.2, 1.6)]
            char = base
        else:
            pri = [base]
            char = base
        if any(_near_harmonic(char, u) for u in used):
            continue
        used.append(char)
        emitters.append(
            Emitter(
                name=f"E{len(emitters) + 1}",
                pri_mode=mode,
                pri_s=pri,
                freq_hz=float(rng.uniform(2e9, 18e9)),
                pw_s=float(rng.uniform(0.2e-6, 20e-6)),
                amp_db=float(rng.uniform(-40, 0)),
                jitter_frac=jitter_frac if mode == "jitter" else 0.0,
                scan_period_s=float(rng.uniform(0.05, 0.2)) if scan else 0.0,
            )
        )
    return Scenario(emitters, receiver or Receiver(), duration_s, seed)


def _near_harmonic(a: float, b: float, tol: float = 0.03) -> bool:
    big, small = max(a, b), min(a, b)
    r = big / small
    return abs(r - round(r)) < tol * round(r)
