// The analyzer model, ported line for line from ew_toolbox/specan/core.py. A test runs both on the same
// scene and compares them; change one, change the other. No DOM here, so Node can import it.

const LN2 = Math.log(2), K_DESENSE = 1.5, MAX_SAMPLES = 24, MAX_PULSES = 32;

export function hash01(k, seed) {
  let x = ((k >>> 0) ^ (Math.imul(seed, 0x9E3779B1) >>> 0)) >>> 0;
  x = (x ^ (x >>> 16)) >>> 0;
  x = Math.imul(x, 0x7FEB352D) >>> 0;
  x = (x ^ (x >>> 15)) >>> 0;
  x = Math.imul(x, 0x846CA68B) >>> 0;
  x = (x ^ (x >>> 16)) >>> 0;
  return x / 4294967296;
}

const angdiff = (a, b) => Math.abs(((a - b + 540) % 360) - 180);
const beamGain = (off, beam, floor) => Math.max(-12 * (off / beam) ** 2, floor - 8 * off / 180);
export const fsplDb = (dKm, f) => 32.45 + 20 * Math.log10(f / 1e6) + 20 * Math.log10(Math.max(dKm, 0.01));
export const thermalMw = (rbw, nf) => 10 ** ((-174 + 10 * Math.log10(rbw) + nf) / 10);
export const autoSweep = (span, rbw) => Math.max(2.5 * span / rbw ** 2, 1e-3 * (1 + span / 1e9));
export const rtRbw = (span, bins = 801) => 2.5 * span / bins;
const sinc = (x) => (x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x));

export function pulseShape(df, tau, rbw) {
  const x = df * tau, s = Math.abs(sinc(x));
  const bound = x === 0 ? 1 : Math.min(1, 1 / (Math.PI * Math.abs(x)));
  const m = Math.min(1, rbw * tau), e = s * (1 - m) + bound * m;
  const g = Math.exp(-LN2 * (2 * df / rbw) ** 2);
  return Math.max(e * e, g);
}

export function bandShape(f, fc, bw, rbw, half = 0) {
  const out = Math.max(0, Math.abs(f - fc) - bw / 2 - half), edge = Math.max(rbw, 0.01 * bw);
  return Math.exp(-LN2 * (2 * out / edge) ** 2);
}

function decodeLoss(text, perDb) {
  const bytes = atob(text), out = new Float64Array(bytes.length);
  for (let i = 0; i < bytes.length; i++) out[i] = bytes.charCodeAt(i) / perDb;
  return out;
}

function interp(x, arr) {               // np.interp(x, arange(n), arr)
  const n = arr.length;
  if (x <= 0) return arr[0];
  if (x >= n - 1) return arr[n - 1];
  const i = Math.floor(x), f = x - i;
  return arr[i] * (1 - f) + arr[i + 1] * f;
}

// Box-Muller, two normals at a time
let spare = null;
export function gauss(rand = Math.random) {
  if (spare !== null) { const s = spare; spare = null; return s; }
  let u = 0; while (u === 0) u = rand();
  const v = rand(), r = Math.sqrt(-2 * Math.log(u)), a = 2 * Math.PI * v;
  spare = r * Math.sin(a);
  return r * Math.cos(a);
}

export class View {
  constructor(scene, variant, receiver) {
    this.scene = scene;
    this.vkey = variant ?? scene.default;
    this.v = scene.variants[this.vkey];
    this.route = this.v.route;
    this.rx = scene.receivers.find((r) => r.id === receiver);
    this.step = scene.step_s;
    this.tracks = scene.tracks[this.route];
    const losses = scene.loss[this.route][this.rx.id];
    this.loss = {};
    for (const [id, txt] of Object.entries(losses)) this.loss[id] = decodeLoss(txt, scene.loss_steps_per_db);
    this.emitters = scene.emitters.map((e, i) => ({ ...e, seed: i + 1 })).filter((e) => e.id in this.loss);
  }

  pos(uid, t) {
    const tr = this.tracks[uid];
    if (!Array.isArray(tr[0])) return tr;
    const x = t / this.step;
    return [interp(x, tr[0]), interp(x, tr[1]), interp(x, tr[2])];
  }

  bearing(a, b, t) {
    const [ea, na] = this.pos(a, t), [eb, nb] = this.pos(b, t);
    const d = Math.atan2(eb - ea, nb - na) * 180 / Math.PI;
    return ((d % 360) + 360) % 360;
  }

  distanceKm(a, b, t) {
    const [ea, na, za] = this.pos(a, t), [eb, nb, zb] = this.pos(b, t);
    return Math.sqrt((eb - ea) ** 2 + (nb - na) ** 2 + ((zb - za) / 1e3) ** 2);
  }

  alive(uid, t) { return t < (this.v.dead[uid] ?? Infinity); }

  on(id, t) {
    for (const [a, b] of this.v.on[id] ?? []) if (t >= a && t < b) return true;
    return false;
  }

  locksAt(id, t) {
    const out = [];
    for (const [a, b, target] of this.v.lock[id] ?? []) if (t >= a && t < b) out.push(target);
    return out;
  }

  gainDb(em, t) {
    const ant = em.ant, rx = this.rx.id, kind = ant.type;
    if (kind === 'omni') return 0;
    if (kind === 'up') return ant.floor_db;
    const brg = this.bearing(em.unit, rx, t);
    let off;
    if (kind === 'scan') off = angdiff(brg, 360 * ((t / ant.period_s + ant.phase) % 1));
    else if (kind === 'fixed') off = angdiff(brg, ant.center_deg);
    else if (kind === 'toward') off = angdiff(brg, this.bearing(em.unit, ant.toward, t));
    else if (kind === 'sector') {
      const held = this.locksAt(em.id, t);
      if (held.length) {
        off = Infinity;
        for (const target of held) off = Math.min(off, target === rx ? 0 : angdiff(brg, this.bearing(em.unit, target, t)));
      } else {
        const x = t / ant.period_s + ant.phase, tri = 1 - 4 * Math.abs(((x + 0.25) % 1) - 0.5);
        off = angdiff(brg, ant.center_deg + ant.half_deg * tri);
      }
    } else throw new Error(kind);
    return beamGain(off, ant.beam_deg, ant.floor_db);
  }

  receivedDbm(em, t) {
    if (!(this.on(em.id, t) && this.alive(this.rx.id, t) && this.alive(em.unit, t))) return -Infinity;
    const loss = interp(t / this.step, this.loss[em.id]);
    return em.erp_dbw + 30 + this.gainDb(em, t) - fsplDb(this.distanceKm(em.unit, this.rx.id, t), em.f_hz) - loss;
  }

  pulseParams(em, t) {
    if ('track_pri_s' in em && this.locksAt(em.id, t).length) return [em.track_pw_s ?? em.pw_s, em.track_pri_s];
    return [em.pw_s, em.pri_s];
  }

  carrier(em, k) {
    return this.v.agile && em.agile_hz ? em.f_hz + em.agile_hz * (2 * hash01(k, em.seed) - 1) : em.f_hz;
  }

  burstFreq(em, m) {
    const b = em.burst;
    if (!this.v.hop) return em.f_hz;
    const n = Math.floor((b.hi_hz - b.lo_hz) / b.chan_hz);
    return b.lo_hz + Math.floor(hash01(m, em.seed) * n) * b.chan_hz;
  }

  // Which emitters can reach the span at all, so the per-point loop skips the rest.
  inSpan(f0, f1, rbw) {
    return this.emitters.filter((em) => {
      const reach = this.v.agile ? em.agile_hz ?? 0 : 0;
      let lo, hi;
      if (em.kind === 'burst' && this.v.hop) { lo = em.burst.lo_hz; hi = em.burst.hi_hz; }
      else { const bw = (em.bw_hz ?? 0) + 2 * reach; lo = em.f_hz - bw / 2; hi = em.f_hz + bw / 2; }
      return !(hi + 50 * rbw < f0 || lo - 50 * rbw > f1);
    });
  }

  sweepSN(t0, f0, f1, points = 801, rbw = 3e6, sweepS = null, detector = 'peak') {
    const span = f1 - f0, swt = sweepS || autoSweep(span, rbw), w = swt / points;
    const half = detector === 'sample' ? 0 : span / Math.max(points - 1, 1) / 2;
    const f = new Float64Array(points), t = new Float64Array(points), S = new Float64Array(points), N = new Float64Array(points);
    const th = thermalMw(rbw, this.rx.nf_db);
    for (let i = 0; i < points; i++) { f[i] = f0 + span * i / (points - 1); t[i] = t0 + swt * i / points; N[i] = th; }
    for (const em of this.inSpan(f0, f1, rbw)) {
      const fc = em.f_hz, agile = !!(this.v.agile && em.agile_hz);
      const phiBurst = em.kind === 'burst' ? hash01(0, em.seed) * em.burst.period_s : 0;
      for (let i = 0; i < points; i++) {
        const pd = this.receivedDbm(em, t[i]);
        if (pd === -Infinity) continue;
        const p = 10 ** (pd / 10), fi = f[i], ti = t[i];
        if (em.kind === 'noise' || em.kind === 'carrier') {
          N[i] += p * Math.min(1, rbw / em.bw_hz) * bandShape(fi, fc, em.bw_hz, rbw, half);
        } else if (em.kind === 'burst') {
          const b = em.burst, a = Math.floor((ti - b.len_s - phiBurst) / b.period_s), c = Math.ceil((ti + w + 1 / rbw - phiBurst) / b.period_s);
          let best = Infinity;
          for (let j = 1; j <= 8; j++) { const m = a + j; if (m >= c) break; best = Math.min(best, Math.abs(this.burstFreq(em, m) - fi)); }
          if (best === Infinity) continue;
          const df = Math.max(0, best - half);
          if (em.bw_hz <= rbw) S[i] += p * Math.exp(-LN2 * (2 * df / rbw) ** 2);
          else N[i] += p * (rbw / em.bw_hz) * Math.exp(-LN2 * (2 * Math.max(0, df - em.bw_hz / 2) / rbw) ** 2);
        } else if (em.kind === 'pulse') {
          const [tau, pri] = this.pulseParams(em, ti), prf = 1 / pri;
          if (!agile && rbw < prf / 3) {                                // line mode
            const x = fi - fc, dline = Math.max(0, Math.abs(x - Math.round(x / prf) * prf) - half), s = sinc(x * tau);
            S[i] += p * (tau / pri) ** 2 * s * s * Math.exp(-LN2 * (2 * dline / rbw) ** 2);
            continue;
          }
          const phi = hash01(0, em.seed) * pri;
          const a = Math.floor((ti - tau - phi) / pri), c = Math.ceil((ti + w + 1 / rbw - phi) / pri);
          let best = Infinity;
          for (let j = 1; j <= MAX_PULSES; j++) {
            const k = a + j; if (k >= c) break;
            best = Math.min(best, Math.abs(this.carrier(em, k) - fi));
            if (!agile) break;
          }
          if (best === Infinity) continue;
          const df = Math.max(0, best - half);
          S[i] += p * Math.min(1, K_DESENSE * tau * rbw) ** 2 * pulseShape(df, tau, rbw);
        }
      }
    }
    return { f, t, S, N, swt };
  }

  // The detector: M samples of a sinusoid of power S in complex noise of power N.
  sweep(t0, f0, f1, points = 801, rbw = 3e6, sweepS = null, detector = 'peak', rand = Math.random) {
    const r = this.sweepSN(t0, f0, f1, points, rbw, sweepS, detector);
    const M = detector === 'sample' ? 1 : Math.min(MAX_SAMPLES, Math.max(1, Math.round(r.swt / points * rbw)));
    const out = new Float32Array(points);
    for (let i = 0; i < points; i++) out[i] = 10 * Math.log10(detect(r.S[i], r.N[i], M, detector, rand));
    return { ...r, dbm: out };
  }

  rtSN(t, fc, span, bins = 801) {
    const rbw = rtRbw(span, bins), T = 1.5 / rbw;
    const f = new Float64Array(bins), S = new Float64Array(bins), N = new Float64Array(bins), th = thermalMw(rbw, this.rx.nf_db);
    for (let j = 0; j < bins; j++) { f[j] = fc - span / 2 + span * j / (bins - 1); N[j] = th; }
    const tt = t + T / 2;
    for (const em of this.inSpan(f[0], f[bins - 1], rbw)) {
      const pd = this.receivedDbm(em, tt);
      if (pd === -Infinity) continue;
      const p = 10 ** (pd / 10);
      if (em.kind === 'noise' || em.kind === 'carrier') {
        const frac = Math.min(1, rbw / em.bw_hz);
        for (let j = 0; j < bins; j++) N[j] += p * frac * bandShape(f[j], em.f_hz, em.bw_hz, rbw);
        continue;
      }
      let tau, pri;
      if (em.kind === 'burst') { tau = em.burst.len_s; pri = em.burst.period_s; } else [tau, pri] = this.pulseParams(em, tt);
      const phi = hash01(0, em.seed) * pri;
      const k0 = Math.floor((t - tau - phi) / pri) + 1, k1 = Math.ceil((t + T - phi) / pri) - 1;
      for (let k = k0; k <= Math.min(k1, k0 + MAX_PULSES - 1); k++) {
        const tk = phi + k * pri, o = Math.min(t + T, tk + tau) - Math.max(t, tk);
        if (o <= 0) continue;
        let fk;
        if (em.kind === 'burst') {
          fk = this.burstFreq(em, k);
          if (em.bw_hz > rbw) {
            const a = p * (o / T) * (rbw / em.bw_hz);
            for (let j = 0; j < bins; j++) N[j] += a * bandShape(f[j], fk, em.bw_hz, rbw);
            continue;
          }
        } else fk = this.carrier(em, k);
        const a = p * (o / T) ** 2;
        // only bins near the pulse matter; beyond ~400 spectral widths the response is under -100 dB
        const reach = Math.max(rbw, 1 / o) * 400;
        const j0 = Math.max(0, Math.floor((fk - reach - f[0]) / (span / (bins - 1)))), j1 = Math.min(bins - 1, Math.ceil((fk + reach - f[0]) / (span / (bins - 1))));
        for (let j = j0; j <= j1; j++) S[j] += a * pulseShape(Math.abs(f[j] - fk), o, rbw);
      }
    }
    return { f, S, N, rbw, T };
  }
}

export function detect(S, N, M, detector, rand = Math.random) {
  const a = Math.sqrt(S), s = Math.sqrt(N / 2);
  let best = 0, sum = 0;
  for (let m = 0; m < M; m++) {
    const re = a + gauss(rand) * s, im = gauss(rand) * s, x = re * re + im * im;
    if (x > best) best = x;
    sum += x;
  }
  return detector === 'peak' ? best : detector === 'sample' ? sum : sum / M;
}
