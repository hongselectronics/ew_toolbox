"""The reference model of the analyzer: what a receiver in the scene shows, swept or in real time.

The browser view (``docs/specan/js/core.js``) is a line-for-line port of this module, and a test runs both
on the same scene and compares them. Change one, change the other.

**Received power.** Each emitter's peak power at the receiver is its effective radiated power, plus its
antenna's gain toward the receiver relative to the peak of the beam at that instant, less the free-space
loss and the loss over the relief (a single knife edge, from :mod:`.scene`). The receiving antenna is
taken as 0 dBi all round and elevation patterns are left out.

**Swept analyzer.** The trace has ``points`` buckets across the span, swept in ``sweep_s``. The bucket at
frequency f is looked at for ``sweep_s / points`` at its own moment of the sweep, so a scanning radar only
shows in the part of the trace that was being swept while its beam was on the receiver, as on a real
analyzer. For each bucket the model works out a deterministic power S (pulses, narrow bursts) and a
noise-like power N (thermal noise, noise jammers, wide modulation), both in the resolution bandwidth:

* *noise and wide signals*: the power falls in the RBW in proportion RBW / bandwidth, flat across the band
* *pulses, pulse mode* (RBW above the PRF / 3): the pulse is seen only when one arrives within the bucket's
  look (plus the filter's ring time ``1/RBW``), so a pulse train with a long PRI draws as a comb of lines
  under the pulse's sinc envelope. The peak drops by the usual desensitization ``20 log10(1.5 tau RBW)``
  when the RBW is narrower than the pulse's spectrum. A frequency-agile radar moves each pulse within its
  agility band, so its lines scatter across that band
* *pulses, line mode* (RBW under PRF / 3, and not agile): the spectrum resolves into lines PRF apart, each
  ``20 log10(tau / PRI)`` below the peak power, under the same envelope
* *bursts*: a radio link that sends short bursts; hopping moves each burst to a channel of its own

The detector then draws ``M = sweep_s / points * RBW`` samples (1 to 24) of a sinusoid of power S in
complex Gaussian noise of power N and keeps their maximum (peak), the first (sample) or their mean (rms).
Thermal noise is ``-174 dBm/Hz + 10 log10(RBW) + NF``.

**Real-time analyzer.** Back-to-back FFTs of length ``1.5 / RBW`` (a Hann window). A pulse inside one FFT
gives ``20 log10(overlap / T)`` of the peak power, spread as the spectrum of a pulse of that overlap. The
view keeps a histogram of every spectrum, the way a density (persistence) display does, so rare pulses
show in cool colors and steady signals in hot ones.

Nothing here describes a real receiver or emitter; the model is meant to look and behave like an
analyzer's display, and to get the decibels right to within the approximations above.
"""

from __future__ import annotations

import numpy as np

from .scene import decode_loss

LN2 = np.log(2.0)
K_DESENSE = 1.5
MAX_SAMPLES = 24
MAX_PULSES = 32


def hash01(k, seed: int) -> np.ndarray:
    """A deterministic number in [0, 1) for each integer k; the same as ``hash01`` in core.js."""
    x = (np.asarray(k, np.int64) & 0xFFFFFFFF).astype(np.uint64) ^ np.uint64((seed * 0x9E3779B1) & 0xFFFFFFFF)
    m = np.uint64(0xFFFFFFFF)
    x ^= x >> np.uint64(16)
    x = (x * np.uint64(0x7FEB352D)) & m
    x ^= x >> np.uint64(15)
    x = (x * np.uint64(0x846CA68B)) & m
    x ^= x >> np.uint64(16)
    return x.astype(float) / 4294967296.0


def angdiff(a, b):
    return np.abs(((np.asarray(a) - b + 540.0) % 360.0) - 180.0)


def beam_gain_db(off, beam_deg: float, floor_db: float):
    return np.maximum(-12.0 * (np.asarray(off) / beam_deg) ** 2, floor_db - 8.0 * np.asarray(off) / 180.0)


def fspl_db(d_km, f_hz):
    return 32.45 + 20 * np.log10(np.asarray(f_hz) / 1e6) + 20 * np.log10(np.maximum(d_km, 0.01))


def thermal_mw(rbw_hz: float, nf_db: float) -> float:
    return 10 ** ((-174.0 + 10 * np.log10(rbw_hz) + nf_db) / 10)


def auto_sweep_s(span_hz: float, rbw_hz: float) -> float:
    return max(2.5 * span_hz / rbw_hz ** 2, 1e-3 * (1 + span_hz / 1e9))


def pulse_shape(df, tau, rbw: float):
    """Power response, peak 1, of a pulse of length ``tau`` seen ``df`` away through a filter ``rbw`` wide."""
    df, tau = np.asarray(df, float), np.asarray(tau, float)
    x = df * tau
    s = np.abs(np.sinc(x))
    with np.errstate(divide="ignore"):
        bound = np.minimum(1.0, 1.0 / (np.pi * np.abs(x)))
    m = np.minimum(1.0, rbw * tau)
    e = s * (1 - m) + bound * m
    g = np.exp(-LN2 * (2 * df / rbw) ** 2)
    return np.maximum(e * e, g)


def band_shape(f, fc: float, bw: float, rbw: float, half: float = 0.0):
    """How much of a flat band ``bw`` wide around ``fc`` the filter at ``f`` sees, 1 inside the band."""
    out = np.maximum(0.0, np.abs(np.asarray(f) - fc) - bw / 2 - half)
    edge = max(rbw, 0.01 * bw)
    return np.exp(-LN2 * (2 * out / edge) ** 2)


class View:
    """One receiver in one run of a scene."""

    def __init__(self, scene: dict, variant: str | None = None, receiver: str = "E1"):
        self.scene = scene
        self.vkey = variant or scene["default"]
        self.var = scene["variants"][self.vkey]
        self.route = self.var["route"]
        self.rx = next(r for r in scene["receivers"] if r["id"] == receiver)
        self.step = scene["step_s"]
        self.tracks = {uid: np.asarray(v, float) for uid, v in scene["tracks"][self.route].items()}
        self.loss = {eid: decode_loss(txt) for eid, txt in scene["loss"][self.route][self.rx["id"]].items()}
        self.emitters = [dict(e, seed=i + 1) for i, e in enumerate(scene["emitters"]) if e["id"] in self.loss]

    # where things are
    def pos(self, uid: str, t):
        tr, t = self.tracks[uid], np.asarray(t, float)
        if tr.ndim == 1:
            return tuple(np.full(t.shape, c) for c in tr)
        x = t / self.step
        return tuple(np.interp(x, np.arange(tr.shape[1]), tr[i]) for i in range(3))

    def bearing(self, a: str, b: str, t):
        ea, na, _ = self.pos(a, t)
        eb, nb, _ = self.pos(b, t)
        return np.degrees(np.arctan2(eb - ea, nb - na)) % 360.0

    def distance_km(self, a: str, b: str, t):
        ea, na, za = self.pos(a, t)
        eb, nb, zb = self.pos(b, t)
        return np.sqrt((eb - ea) ** 2 + (nb - na) ** 2 + ((zb - za) / 1e3) ** 2)

    # when things happen
    def alive(self, uid: str, t):
        return np.asarray(t, float) < self.var["dead"].get(uid, np.inf)

    def on(self, eid: str, t):
        t = np.asarray(t, float)
        m = np.zeros(t.shape, bool)
        for a, b in self.var["on"].get(eid, []):
            m |= (t >= a) & (t < b)
        return m

    def locks(self, eid: str, t):
        """The targets a fire-control radar holds, as a list of (mask over t, target id)."""
        t = np.asarray(t, float)
        return [((t >= a) & (t < b), target) for a, b, target in self.var["lock"].get(eid, [])]

    # what reaches the receiver
    def gain_db(self, em: dict, t):
        t = np.asarray(t, float)
        ant, rx = em["ant"], self.rx["id"]
        kind = ant["type"]
        if kind == "omni":
            return np.zeros(t.shape)
        if kind == "up":
            return np.full(t.shape, ant["floor_db"])
        brg = self.bearing(em["unit"], rx, t)
        if kind == "scan":
            point = 360.0 * ((t / ant["period_s"] + ant["phase"]) % 1.0)
            off = angdiff(brg, point)
        elif kind == "fixed":
            off = angdiff(brg, ant["center_deg"])
        elif kind == "toward":
            off = angdiff(brg, self.bearing(em["unit"], ant["toward"], t))
        elif kind == "sector":
            x = t / ant["period_s"] + ant["phase"]
            tri = 1.0 - 4.0 * np.abs(((x + 0.25) % 1.0) - 0.5)
            off = angdiff(brg, ant["center_deg"] + ant["half_deg"] * tri)
            held = np.zeros(t.shape, bool)
            best = np.full(t.shape, np.inf)
            for mask, target in self.locks(em["id"], t):
                if not mask.any():
                    continue
                d = np.zeros(t.shape) if target == rx else angdiff(brg, self.bearing(em["unit"], target, t))
                best = np.where(mask, np.minimum(best, d), best)
                held |= mask
            off = np.where(held, best, off)
        else:
            raise ValueError(kind)
        return beam_gain_db(off, ant["beam_deg"], ant["floor_db"])

    def tracking(self, em: dict, t):
        t = np.asarray(t, float)
        m = np.zeros(t.shape, bool)
        for mask, _ in self.locks(em["id"], t):
            m |= mask
        return m

    def received_dbm(self, em: dict, t):
        """Peak power at the receiver (dBm); -inf while the emitter is silent or either end is lost."""
        t = np.asarray(t, float)
        loss = np.interp(t / self.step, np.arange(len(self.loss[em["id"]])), self.loss[em["id"]])
        p = em["erp_dbw"] + 30.0 + self.gain_db(em, t) - fspl_db(self.distance_km(em["unit"], self.rx["id"], t), em["f_hz"]) - loss
        live = self.on(em["id"], t) & self.alive(self.rx["id"], t) & self.alive(em["unit"], t)
        return np.where(live, p, -np.inf)

    def _pulse_params(self, em: dict, t):
        trk = self.tracking(em, t) if "track_pri_s" in em else np.zeros(np.shape(t), bool)
        tau = np.where(trk, em.get("track_pw_s", em["pw_s"]), em["pw_s"])
        pri = np.where(trk, em.get("track_pri_s", em["pri_s"]), em["pri_s"])
        return tau, pri

    def _carrier(self, em: dict, k):
        if self.var["agile"] and em.get("agile_hz"):
            return em["f_hz"] + em["agile_hz"] * (2 * hash01(k, em["seed"]) - 1)
        return np.full(np.shape(k), em["f_hz"], float)

    def _burst_freq(self, em: dict, m):
        b = em["burst"]
        if self.var["hop"]:
            n = int((b["hi_hz"] - b["lo_hz"]) // b["chan_hz"])
            return b["lo_hz"] + np.floor(hash01(m, em["seed"]) * n) * b["chan_hz"]
        return np.full(np.shape(m), em["f_hz"], float)

    def sweep_sn(self, t0: float, f0: float, f1: float, points: int = 801, rbw: float = 3e6, sweep_s: float | None = None,
                 detector: str = "peak"):
        """Deterministic and noise-like power (mW) in each bucket of one sweep that starts at ``t0``."""
        span = f1 - f0
        swt = sweep_s or auto_sweep_s(span, rbw)
        f = np.linspace(f0, f1, points)
        i = np.arange(points)
        t = t0 + swt * i / points
        w = swt / points
        half = 0.0 if detector == "sample" else span / max(points - 1, 1) / 2
        S, N = np.zeros(points), np.full(points, thermal_mw(rbw, self.rx["nf_db"]))
        for em in self.emitters:
            kind, fc = em["kind"], em["f_hz"]
            reach = em.get("agile_hz", 0.0) if self.var["agile"] else 0.0
            if kind == "burst" and self.var["hop"]:
                lo, hi = em["burst"]["lo_hz"], em["burst"]["hi_hz"]
            else:
                bw = em.get("bw_hz", 0.0) + 2 * reach
                lo, hi = fc - bw / 2, fc + bw / 2
            if hi + 50 * rbw < f0 or lo - 50 * rbw > f1:
                continue
            p_dbm = self.received_dbm(em, t)
            p = np.where(np.isfinite(p_dbm), 10 ** (p_dbm / 10), 0.0)
            if not p.any():
                continue
            if kind in ("noise", "carrier"):
                N += p * min(1.0, rbw / em["bw_hz"]) * band_shape(f, fc, em["bw_hz"], rbw, half)
            elif kind == "burst":
                b = em["burst"]
                phi = hash01(0, em["seed"]) * b["period_s"]
                a_ = np.floor((t - b["len_s"] - phi) / b["period_s"])
                c_ = np.ceil((t + w + 1 / rbw - phi) / b["period_s"])
                best = np.full(points, np.inf)
                for j in range(1, 9):
                    m = a_ + j
                    ok = m < c_
                    if not ok.any():
                        break
                    best = np.where(ok, np.minimum(best, np.abs(self._burst_freq(em, m) - f)), best)
                df = np.maximum(0.0, best - half)
                if em["bw_hz"] <= rbw:
                    S += np.where(np.isfinite(best), p * np.exp(-LN2 * (2 * df / rbw) ** 2), 0.0)
                else:
                    shape = np.exp(-LN2 * (2 * np.maximum(0.0, df - em["bw_hz"] / 2) / rbw) ** 2)
                    N += np.where(np.isfinite(best), p * (rbw / em["bw_hz"]) * shape, 0.0)
            elif kind == "pulse":
                tau, pri = self._pulse_params(em, t)
                agile = bool(self.var["agile"] and em.get("agile_hz"))
                line = (rbw < (1 / pri) / 3) & (not agile)
                # line mode
                prf = 1 / pri
                x = f - fc
                dline = np.abs(x - np.round(x / prf) * prf)
                dline = np.maximum(0.0, dline - half)
                s_line = p * (tau / pri) ** 2 * np.sinc(x * tau) ** 2 * np.exp(-LN2 * (2 * dline / rbw) ** 2)
                # pulse mode
                phi = hash01(0, em["seed"]) * pri
                a_ = np.floor((t - tau - phi) / pri)
                c_ = np.ceil((t + w + 1 / rbw - phi) / pri)
                best = np.full(points, np.inf)
                for j in range(1, MAX_PULSES + 1):
                    k = a_ + j
                    ok = k < c_
                    if not ok.any():
                        break
                    best = np.where(ok, np.minimum(best, np.abs(self._carrier(em, k) - f)), best)
                    if not agile:
                        break
                df = np.maximum(0.0, best - half)
                with np.errstate(invalid="ignore"):
                    s_pulse = np.where(np.isfinite(best), p * np.minimum(1.0, K_DESENSE * tau * rbw) ** 2 * pulse_shape(df, tau, rbw), 0.0)
                S += np.where(line, s_line, s_pulse)
        return f, t, S, N

    def sweep(self, t0: float, f0: float, f1: float, points: int = 801, rbw: float = 3e6, sweep_s: float | None = None,
              detector: str = "peak", rng=None):
        """One trace in dBm."""
        rng = rng or np.random.default_rng()
        span = f1 - f0
        swt = sweep_s or auto_sweep_s(span, rbw)
        f, _, S, N = self.sweep_sn(t0, f0, f1, points, rbw, swt, detector)
        M = 1 if detector == "sample" else int(np.clip(round(swt / points * rbw), 1, MAX_SAMPLES))
        n = (rng.standard_normal((M, points)) + 1j * rng.standard_normal((M, points))) * np.sqrt(N / 2)
        x = np.abs(np.sqrt(S) + n) ** 2
        v = x.max(axis=0) if detector == "peak" else x[0] if detector == "sample" else x.mean(axis=0)
        return f, 10 * np.log10(v)

    def rt_sn(self, t: float, fc: float, span: float, bins: int = 801):
        """Deterministic and noise-like power (mW) in each bin of one FFT that starts at ``t``."""
        rbw = rt_rbw(span, bins)
        T = 1.5 / rbw
        f = fc - span / 2 + span * np.arange(bins) / (bins - 1)
        S, N = np.zeros(bins), np.full(bins, thermal_mw(rbw, self.rx["nf_db"]))
        tt = np.array([t + T / 2])
        for em in self.emitters:
            kind, ef = em["kind"], em["f_hz"]
            p_dbm = float(self.received_dbm(em, tt)[0])
            if not np.isfinite(p_dbm):
                continue
            p = 10 ** (p_dbm / 10)
            if kind in ("noise", "carrier"):
                N += p * min(1.0, rbw / em["bw_hz"]) * band_shape(f, ef, em["bw_hz"], rbw)
            elif kind in ("burst", "pulse"):
                if kind == "burst":
                    b = em["burst"]
                    tau, pri = b["len_s"], b["period_s"]
                else:
                    tau_a, pri_a = self._pulse_params(em, tt)
                    tau, pri = float(tau_a[0]), float(pri_a[0])
                phi = hash01(0, em["seed"]) * pri
                k0 = np.floor((t - tau - phi) / pri) + 1
                k1 = np.ceil((t + T - phi) / pri) - 1
                for k in np.arange(k0, min(k1, k0 + MAX_PULSES - 1) + 1):
                    tk = phi + k * pri
                    o = min(t + T, tk + tau) - max(t, tk)
                    if o <= 0:
                        continue
                    if kind == "burst":
                        fk = float(self._burst_freq(em, np.array([k]))[0])
                        if em["bw_hz"] > rbw:
                            N += p * (o / T) * (rbw / em["bw_hz"]) * band_shape(f, fk, em["bw_hz"], rbw)
                            continue
                    else:
                        fk = float(self._carrier(em, np.array([k]))[0])
                    S += p * (o / T) ** 2 * pulse_shape(np.abs(f - fk), o, rbw)
        return f, S, N


def rt_rbw(span: float, bins: int = 801) -> float:
    return 2.5 * span / bins
