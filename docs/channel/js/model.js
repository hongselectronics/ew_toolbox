// The Watterson HF channel, as ew_toolbox.hf.fading models it: two equal-power paths, each a complex Gaussian tap
// with a Gaussian Doppler spectrum of standard deviation spread / 2, the second delayed by tau.
//   H(f, t) = (g1(t) + g2(t) exp(-j 2 pi f tau)) / sqrt(2)
// For the page the taps are sums of sinusoids (Doppler frequencies drawn from that Gaussian, random phases), so they
// can be evaluated at any instant without a buffer; their statistics match (tests/test_channel_page.py).

export const PRESETS = {
  "low-quiet": [0.5e-3, 0.5], "low-moderate": [2e-3, 1.5], "low-disturbed": [6e-3, 10.0],
  "mid-quiet": [0.5e-3, 0.1], "mid-moderate": [1e-3, 0.5], "mid-disturbed": [2e-3, 1.0],
  "mid-disturbed-nvis": [7e-3, 1.0],
  "high-quiet": [1e-3, 0.5], "high-moderate": [3e-3, 10.0], "high-disturbed": [7e-3, 30.0],
  "good": [0.5e-3, 0.1], "moderate": [1e-3, 0.5], "poor": [2e-3, 1.0], "flutter": [0.5e-3, 10.0],
};

// mulberry32: a small seeded generator, so a page and its test draw the same taps
export function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export function gauss(r) {
  const u = Math.max(r(), 1e-12), v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

// One path's tap: n sinusoids with Doppler frequencies from N(0, (spread/2)^2) and random phases, unit mean power.
// A spread of 0 gives a fixed random phase.
export function makeTap(spreadHz, seed, n = 48) {
  const r = rng(seed);
  const f = [], ph = [];
  for (let i = 0; i < n; i++) { f.push(gauss(r) * spreadHz / 2); ph.push(2 * Math.PI * r()); }
  const amp = 1 / Math.sqrt(n);
  return (t) => {
    let re = 0, im = 0;
    for (let i = 0; i < n; i++) { const a = 2 * Math.PI * f[i] * t + ph[i]; re += Math.cos(a); im += Math.sin(a); }
    return [re * amp, im * amp];
  };
}

// |H(f)| for given taps (complex pairs), in dB, at the frequencies fHz (from the carrier)
export function responseDb(g1, g2, fHz, tau) {
  return fHz.map((f) => {
    const a = -2 * Math.PI * f * tau;
    const re = (g1[0] + g2[0] * Math.cos(a) - g2[1] * Math.sin(a)) / Math.SQRT2;
    const im = (g1[1] + g2[0] * Math.sin(a) + g2[1] * Math.cos(a)) / Math.SQRT2;
    return 10 * Math.log10(re * re + im * im + 1e-18);
  });
}

// The raised-cosine pulse (root raised cosine at both ends), t in symbols
export function rc(t, beta = 0.35) {
  if (Math.abs(t) < 1e-12) return 1;
  const s = Math.sin(Math.PI * t) / (Math.PI * t);
  const d = 1 - (2 * beta * t) ** 2;
  if (Math.abs(d) < 1e-9) return (Math.PI / 4) * Math.sin(Math.PI / (2 * beta)) / (Math.PI / (2 * beta));
  return s * Math.cos(Math.PI * beta * t) / d;
}

export const ORDERS = { BPSK: 2, QPSK: 4, "8PSK": 8 };
export const AGC_FLOOR = 0.1;                                   // the receiver's gain stops at 20 dB

// Matched-filter samples of a PSK signal through the channel, one per symbol: path one lands on the symbol, path two
// tau later smears across its neighbours through the pulse. symbols: indices 0..M-1; taps1/taps2: the taps at each
// symbol's instant; noise: complex samples (already scaled). track: divide by the channel at the carrier,
// (g1 + g2) / sqrt(2), with at most 20 dB of gain: an AGC and carrier loop that follow the fading but have no
// equalizer for the echo.
export function psk(symbols, M, tauSymbols, taps1, taps2, noise = null, track = false, beta = 0.35, span = 8) {
  const n = symbols.length;
  const sre = symbols.map((k) => Math.cos(2 * Math.PI * k / M + (M === 4 ? Math.PI / 4 : 0)));
  const sim = symbols.map((k) => Math.sin(2 * Math.PI * k / M + (M === 4 ? Math.PI / 4 : 0)));
  const out = [];
  for (let k = 0; k < n; k++) {
    let ire = 0, iim = 0;                                      // path two: sum_m s_m p((k - m) - tau)
    for (let m = Math.max(0, k - span - Math.ceil(tauSymbols)); m <= Math.min(n - 1, k + span); m++) {
      const p = rc(k - m - tauSymbols, beta);
      ire += sre[m] * p; iim += sim[m] * p;
    }
    const [a1, b1] = taps1[k], [a2, b2] = taps2[k];
    let re = (a1 * sre[k] - b1 * sim[k] + a2 * ire - b2 * iim) / Math.SQRT2;
    let im = (a1 * sim[k] + b1 * sre[k] + a2 * iim + b2 * ire) / Math.SQRT2;
    if (noise) { re += noise[k][0]; im += noise[k][1]; }
    if (track) {
      let hr = (a1 + a2) / Math.SQRT2, hi = (b1 + b2) / Math.SQRT2;
      const m = Math.hypot(hr, hi);
      if (m < AGC_FLOOR) { const k = AGC_FLOOR / Math.max(m, 1e-12); hr *= k; hi *= k; }
      const d = hr * hr + hi * hi;
      const r2 = (re * hr + im * hi) / d, i2 = (im * hr - re * hi) / d;
      re = r2; im = i2;
    }
    out.push([re, im]);
  }
  return out;
}

// What the two numbers mean for a signal of a given symbol rate
export function describe(tau, spreadHz, baud, beta = 0.35) {
  const bw = baud * (1 + beta);
  return {
    notchSpacingHz: tau > 0 ? 1 / tau : Infinity,              // |H| has a notch every 1/tau
    fadeEveryS: spreadHz > 0 ? 1 / spreadHz : Infinity,        // roughly how often a tap fades deeply
    symbolS: 1 / baud,
    echoSymbols: tau * baud,                                   // how many symbols late the second path arrives
    bandwidthHz: bw,
    selective: tau > 0 && bw > 0.3 / tau,                      // the band spans a good part of a notch spacing
    fast: spreadHz * 100 > baud,                               // the channel moves within a hundred symbols
  };
}
