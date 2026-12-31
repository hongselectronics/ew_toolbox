// The phased-array echo model of ew_toolbox/array/rcs.py (array_rcs), line for line, for the browser.
// Monostatic RCS of an n-column by m-row array cut in the plane of the columns: the face as a metal plate
// (structural mode), a reflection term in front of the phase shifters, and a phased term behind them.

export const C = 299792458;
const K_BOLTZMANN = 1.380649e-23;

export function taylor(n, sllDb = 35, nbar = 6) {
  const a = Math.acosh(10 ** (sllDb / 20)) / Math.PI;
  const s2 = nbar ** 2 / (a ** 2 + (nbar - 0.5) ** 2);
  const f = [];
  for (let mi = 1; mi < nbar; mi++) {
    let num = 1, den = 1;
    for (let mj = 1; mj < nbar; mj++) {
      num *= 1 - mi ** 2 / (s2 * (a ** 2 + (mj - 0.5) ** 2));
      if (mj !== mi) den *= 1 - mi ** 2 / mj ** 2;
    }
    f.push(((mi + 1) % 2 === 0 ? 1 : -1) * num / (2 * den));
  }
  const w = [];
  for (let k = 0; k < n; k++) {
    const x = (k - (n - 1) / 2) / n;
    let v = 1;
    for (let i = 0; i < f.length; i++) v += 2 * f[i] * Math.cos(2 * Math.PI * (i + 1) * x);
    w.push(v);
  }
  const mx = Math.max(...w);
  return w.map((v) => v / mx);
}

const sinc = (x) => (x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x));

export const dbsm = (s) => 10 * Math.log10(Math.max(Math.abs(s), 1e-30));

export function quantize(phase, bits) {
  if (bits == null) return phase;
  const step = (2 * Math.PI) / 2 ** bits;
  return Math.round(phase / step) * step;
}

// p: {n, m, d, freq, scan, gConst, gPhased, structural, t, bits, taylor, tilt, q}; theta: array of radar angles (deg)
export function arrayRcs(theta, p) {
  const lam = C / p.freq, k = (2 * Math.PI) / lam, cell = p.d * lam, n = p.n, m = p.m, q = p.q ?? 1;
  const x = Array.from({ length: n }, (_, i) => (i - (n - 1) / 2) * p.d * lam);
  const w = p.taylor ? taylor(n, 35, 6) : new Array(n).fill(1);
  const ge = 4 * Math.PI * p.d * p.d;
  const s0 = Math.sin((p.scan * Math.PI) / 180);
  const psi = x.map((xi) => quantize(-k * xi * s0, p.bits));
  // per-column antenna-mode weights: reflection (gConst) and phased (w^2 gPhased e^{j(1+t)psi})
  const ph = psi.map((v) => (1 + p.t) * v);
  const pre = [], pim = [];
  for (let i = 0; i < n; i++) { pre.push(w[i] * w[i] * p.gPhased * Math.cos(ph[i])); pim.push(w[i] * w[i] * p.gPhased * Math.sin(ph[i])); }
  const out = { structural: [], reflection: [], phased: [], total: [], wavelength: lam,
    platePeak: (4 * Math.PI * (n * cell * m * cell) ** 2) / lam ** 2 };
  for (const td of theta) {
    const th = ((td - p.tilt) * Math.PI) / 180, s = Math.sin(th), face = Math.max(Math.cos(th), 0);
    let ar = 0, ai = 0, br = 0, bi = 0, cr = 0, ci = 0;
    for (let i = 0; i < n; i++) {
      const a = 2 * k * x[i] * s, cs = Math.cos(a), sn = Math.sin(a);
      ar += cs; ai += sn;                                   // sum of path phases
      br += pre[i] * cs - pim[i] * sn; bi += pre[i] * sn + pim[i] * cs;
    }
    cr = p.gConst * ar; ci = p.gConst * ai;
    const plate = (-Math.sqrt(4 * Math.PI) * (cell * m * cell)) / lam * face * sinc(2 * p.d * s) * p.structural;
    const rr = (m * lam * ge * face ** (2 * q)) / Math.sqrt(4 * Math.PI);
    const sr = plate * ar, si = plate * ai;
    const er = rr * cr, ei = rr * ci, fr = rr * br, fi = rr * bi;
    out.structural.push(sr * sr + si * si);
    out.reflection.push(er * er + ei * ei);
    out.phased.push(fr * fr + fi * fi);
    const tr = sr + er + fr, ti = si + ei + fi;
    out.total.push(tr * tr + ti * ti);
  }
  return out;
}

export function braggAngles(d, scan) {
  const s0 = Math.sin((scan * Math.PI) / 180), out = [];
  for (let mm = -8; mm <= 8; mm++) {
    const v = s0 + mm / (2 * d);
    if (Math.abs(v) <= 1) out.push((Math.asin(v) * 180) / Math.PI);
  }
  return out.sort((a, b) => a - b);
}

export function albersheimSnrDb(pd = 0.9, pfa = 1e-6, n = 1) {
  const a = Math.log(0.62 / pfa), b = Math.log(pd / (1 - pd));
  return -5 * Math.log10(n) + (6.2 + 4.54 / Math.sqrt(n + 0.44)) * Math.log10(a + 0.12 * a * b + 1.7 * b);
}

// the generic X-band radar of rcs.radar_range_m: 10 kW, 35 dB, 1 MHz, NF 4 dB, losses 6 dB, 16 pulses, Pd 0.9, Pfa 1e-6
export function radarRangeM(sigma, freq) {
  const lam = C / freq, g = 10 ** 3.5, snr = albersheimSnrDb(0.9, 1e-6, 16);
  const noise = K_BOLTZMANN * 290 * 10 ** 0.4 * 1e6;
  return ((1e4 * g * g * lam * lam * sigma) / ((4 * Math.PI) ** 3 * noise * 10 ** ((6 + snr) / 10))) ** 0.25;
}
