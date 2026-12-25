// The analyzer's screen, controls, truth table and map. The physics is all in core.js.
import { View, autoSweep, rtRbw, detect, thermalMw } from './core.js';

const $ = (id) => document.getElementById(id);
const POINTS = 801, FALL_ROWS = 220, DENS_ROWS = 100, RANGE_DB = 100, RT_SPECTRA = 160;
const RETRACE_S = 0.002, F_MIN = 10e6, F_MAX = 12e9, RT_MAX_SPAN = 40e6;

const PRESETS = [
  { name: 'Survey', sub: '0.1 to 10 GHz', f0: 0.1e9, f1: 10e9, rbw: 3e6, ref: -20 },
  { name: 'Link band', sub: '390 to 420 MHz', f0: 390e6, f1: 420e6, rbw: 30e3, ref: -40 },
  { name: 'L band', sub: '1.1 to 1.7 GHz', f0: 1.1e9, f1: 1.7e9, rbw: 1e6, ref: -30 },
  { name: 'S band', sub: '2.8 to 3.3 GHz', f0: 2.8e9, f1: 3.3e9, rbw: 1e6, ref: -30 },
  { name: 'X band', sub: '7.8 to 9.6 GHz', f0: 7.8e9, f1: 9.6e9, rbw: 3e6, ref: -20 },
  { name: 'Fire control', sub: '60 MHz at 9.11 GHz', f0: 9.08e9, f1: 9.14e9, rbw: 300e3, ref: -20 },
  { name: 'PRF lines', sub: '400 kHz at 9.12 GHz', f0: 9.12e9 - 2e5, f1: 9.12e9 + 2e5, rbw: 1e3, ref: -50 },
  { name: 'Real-time X', sub: '40 MHz at 9.11 GHz', mode: 'rt', fc: 9.11e9, span: 40e6, ref: -20 },
  { name: 'Real-time link', sub: '20 MHz at 405 MHz', mode: 'rt', fc: 405e6, span: 20e6, ref: -40 },
  { name: 'Real-time L', sub: '40 MHz at 1.30 GHz', mode: 'rt', fc: 1.30e9, span: 40e6, ref: -30 },
];
const RBWS = [30, 100, 300, 1e3, 3e3, 10e3, 30e3, 100e3, 300e3, 1e6, 3e6];
const SPEEDS = [1, 4, 16, 60];

// ---------- formatting ----------
function fmtHz(f, digits = 3, scale = Math.abs(f)) {
  if (scale >= 1e9) return (f / 1e9).toFixed(digits) + ' GHz';
  if (scale >= 1e6) return (f / 1e6).toFixed(digits) + ' MHz';
  if (scale >= 1e3) return (f / 1e3).toFixed(digits) + ' kHz';
  return f.toFixed(0) + ' Hz';
}
const fmtBw = (f) => (f >= 1e9 ? +(f / 1e9).toPrecision(4) + ' GHz' : f >= 1e6 ? +(f / 1e6).toPrecision(3) + ' MHz' : f >= 1e3 ? +(f / 1e3).toPrecision(3) + ' kHz' : +f.toPrecision(3) + ' Hz');
// axis labels: one unit for the whole axis, and enough decimals to tell the ticks apart
function axisFmt(f0, f1) {
  const scale = Math.max(Math.abs(f0), Math.abs(f1)), unit = scale >= 1e9 ? 1e9 : scale >= 1e6 ? 1e6 : 1e3;
  const step = (f1 - f0) / 10 / unit, digits = Math.max(0, Math.min(6, Math.ceil(-Math.log10(step)) + 1));
  return (f) => fmtHz(f, digits, scale);
}
function fmtS(s) {
  if (s >= 1) return s.toFixed(s >= 10 ? 1 : 2) + ' s';
  if (s >= 1e-3) return (s * 1e3).toFixed(s >= 0.1 ? 0 : 1) + ' ms';
  return (s * 1e6).toFixed(1) + ' µs';
}
function clock(t) {
  const s = Math.max(0, Math.floor(t)), h = Math.floor(s / 3600), m = Math.floor(s / 60) % 60;
  return 'T+' + [h, m, s % 60].map((x) => String(x).padStart(2, '0')).join(':');
}
const mmss = (t) => String(Math.floor(t / 60)).padStart(2, '0') + ':' + String(Math.floor(t % 60)).padStart(2, '0');

// ---------- colours ----------
function lut(stops) {
  const out = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const x = i / 255 * (stops.length - 1), k = Math.min(stops.length - 2, Math.floor(x)), f = x - k;
    for (let c = 0; c < 3; c++) out[i * 3 + c] = stops[k][c] + (stops[k + 1][c] - stops[k][c]) * f;
  }
  return out;
}
const FALL = lut([[3, 10, 26], [9, 30, 62], [27, 79, 124], [44, 160, 196], [189, 239, 255], [255, 197, 58], [255, 61, 158]]);
const DENS = lut([[3, 10, 26], [20, 52, 120], [30, 130, 190], [80, 220, 200], [255, 220, 80], [255, 80, 110], [255, 255, 255]]);

// ---------- state ----------
let scene, view, vkey, rxId;
let t = 1040, playing = true, speed = 1, lastReal = null, tPrev = 1040;
let liveMode = false, liveRate = 1, liveSeen = null, liveReal = 0;
const S = { mode: 'swept', f0: 0.1e9, f1: 10e9, fc: 9.11e9, span: 40e6, rbw: 3e6, det: 'peak', ref: -20, persist: 1, preset: 0 };
let hold = null, avg = null, avgN = 0, last = null, live = null, cur = null, marker = null, holdOn = true, avgOn = false;
let fallImg, fallCtx, fallTimes = [], dens = null, densWeight = 0, drag = null;

const screen = $('screen'), sctx = screen.getContext('2d'), fall = $('fall'), fctx = fall.getContext('2d');
const map = $('map'), mctx = map.getContext('2d');

function spanF() { return S.mode === 'rt' ? [S.fc - S.span / 2, S.fc + S.span / 2] : [S.f0, S.f1]; }
function rbwNow() {
  if (S.mode === 'rt') return rtRbw(S.span, POINTS);
  if (S.rbw !== 'auto') return S.rbw;
  const want = (S.f1 - S.f0) / 300;
  return RBWS.reduce((b, r) => (Math.abs(Math.log(r / want)) < Math.abs(Math.log(b / want)) ? r : b), RBWS[0]);
}
const swtNow = () => autoSweep(S.f1 - S.f0, rbwNow());

function resetTraces() {
  hold = null; avg = null; avgN = 0; last = null; live = null; cur = null; dens = null; densWeight = 0;
  fallTimes = [];
  if (fallCtx) { fallCtx.fillStyle = '#030a1a'; fallCtx.fillRect(0, 0, POINTS, FALL_ROWS); }
}

// ---------- acquisition ----------
function accept(dbm, tt) {
  last = dbm;
  if (holdOn) { if (!hold) hold = Float32Array.from(dbm); else for (let i = 0; i < POINTS; i++) hold[i] = Math.max(hold[i], dbm[i]); }
  if (avgOn) {
    avgN = Math.min(avgN + 1, 16);
    if (!avg) avg = Float32Array.from(dbm); else for (let i = 0; i < POINTS; i++) avg[i] += (dbm[i] - avg[i]) / avgN;
  }
}

function pushRow(row, tt) {
  fallCtx.drawImage(fallImg, 0, 0, POINTS, FALL_ROWS - 1, 0, 1, POINTS, FALL_ROWS - 1);
  const img = fallCtx.createImageData(POINTS, 1), lo = S.ref - RANGE_DB;
  for (let i = 0; i < POINTS; i++) {
    const k = Math.max(0, Math.min(255, Math.round((row[i] - lo) / RANGE_DB * 255))) * 3;
    img.data[i * 4] = FALL[k]; img.data[i * 4 + 1] = FALL[k + 1]; img.data[i * 4 + 2] = FALL[k + 2]; img.data[i * 4 + 3] = 255;
  }
  fallCtx.putImageData(img, 0, 0);
  fallTimes.unshift(tt);
  if (fallTimes.length > FALL_ROWS) fallTimes.length = FALL_ROWS;
}

function acquireSwept(dtReal) {
  const [f0, f1] = spanF(), rbw = rbwNow(), swt = swtNow();
  if (swt >= 0.05) {                                       // a slow sweep: draw it as it goes
    if (!cur || t < cur.t0 || t >= cur.t0 + swt) {
      // A real analyzer loses a few milliseconds retracing between sweeps; without that dead time the sweeps
      // would lock to anything periodic in the scene (a link's bursts) and always look at the same moment of it.
      const done = cur && t >= cur.t0 + swt;
      if (done) { accept(cur.dbm, cur.t0); pushRow(cur.dbm, cur.t0); }
      let t0 = done ? cur.t0 + swt + RETRACE_S * (1 + Math.random()) : t;
      if (t0 > t || t - t0 >= swt) t0 = t;
      cur = { t0, dbm: view.sweep(t0, f0, f1, POINTS, rbw, swt, S.det).dbm };
    }
    const q = Math.min(1, (t - cur.t0) / swt), n = Math.floor(q * POINTS);
    live = new Float32Array(POINTS);
    for (let i = 0; i < POINTS; i++) live[i] = i < n ? cur.dbm[i] : last ? last[i] : NaN;
    live.cursor = n;
    return;
  }
  const elapsed = playing ? Math.max(0, t - tPrev) : 0;
  const n = Math.max(1, Math.min(6, Math.floor(elapsed / swt)));
  let row = null;
  for (let k = 0; k < n; k++) {
    const tt = elapsed > 0 ? tPrev + (k + 1) * elapsed / n : t;
    const d = view.sweep(tt, f0, f1, POINTS, rbw, swt, S.det).dbm;
    accept(d, tt);
    if (!row) row = Float32Array.from(d); else for (let i = 0; i < POINTS; i++) row[i] = Math.max(row[i], d[i]);
  }
  live = last;
  pushRow(row, t);
}

function acquireRt(dtReal) {
  const elapsed = playing ? Math.max(0, t - tPrev) : 0, window = elapsed > 0 ? elapsed : 0.02, base = elapsed > 0 ? tPrev : t;
  if (!dens) dens = new Float32Array(POINTS * DENS_ROWS);
  const decay = S.persist > 1e6 ? 1 : Math.exp(-dtReal / S.persist);
  for (let i = 0; i < dens.length; i++) dens[i] *= decay;
  densWeight = densWeight * decay + RT_SPECTRA;
  const lo = S.ref - RANGE_DB, row = new Float32Array(POINTS).fill(-200);
  let spec = null;
  for (let k = 0; k < RT_SPECTRA; k++) {
    const tt = base + (k + Math.random()) * window / RT_SPECTRA;
    const r = view.rtSN(tt, S.fc, S.span, POINTS);
    spec = new Float32Array(POINTS);
    for (let j = 0; j < POINTS; j++) {
      const db = 10 * Math.log10(detect(r.S[j], r.N[j], 1, 'sample'));
      spec[j] = db;
      if (db > row[j]) row[j] = db;
      const y = Math.floor((S.ref - db) / RANGE_DB * DENS_ROWS);
      if (y >= 0 && y < DENS_ROWS) dens[y * POINTS + j] += 1;
    }
  }
  accept(row, t);
  live = spec;
  pushRow(row, t);
}

// ---------- drawing ----------
let W = 0, H = 0, FW = 0, FH = 0, MW = 0, MH = 0;
const PAD = { l: 64, r: 18, t: 34, b: 54 };
function fit(c, ctx) {
  const r = c.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.round(r.width * dpr), h = Math.round(r.height * dpr);
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return [r.width, r.height];
}

function plotBox() { return { x: PAD.l, y: PAD.t, w: W - PAD.l - PAD.r, h: H - PAD.t - PAD.b }; }

function drawScreen() {
  [W, H] = fit(screen, sctx);
  const g = sctx, B = plotBox(), [f0, f1] = spanF(), lo = S.ref - RANGE_DB;
  g.fillStyle = '#030a1a'; g.fillRect(0, 0, W, H);
  const X = (i) => B.x + B.w * i / (POINTS - 1), Y = (db) => B.y + B.h * Math.min(1, Math.max(0, (S.ref - db) / RANGE_DB));
  // density (real-time)
  if (S.mode === 'rt' && dens) {
    const img = g.createImageData(POINTS, DENS_ROWS), norm = densWeight || 1;
    for (let y = 0; y < DENS_ROWS; y++) for (let j = 0; j < POINTS; j++) {
      const v = dens[y * POINTS + j] / norm, o = (y * POINTS + j) * 4;
      if (v <= 0) { img.data[o + 3] = 0; continue; }
      const c = Math.max(0, Math.min(255, Math.round((Math.log10(v) + 3.5) / 3.5 * 255))) * 3;
      img.data[o] = DENS[c]; img.data[o + 1] = DENS[c + 1]; img.data[o + 2] = DENS[c + 2]; img.data[o + 3] = 255;
    }
    const off = new OffscreenCanvas(POINTS, DENS_ROWS);
    off.getContext('2d').putImageData(img, 0, 0);
    g.imageSmoothingEnabled = true;
    g.drawImage(off, B.x, B.y, B.w, B.h);
  }
  // graticule
  g.strokeStyle = 'rgba(234,227,210,.11)'; g.lineWidth = 1; g.beginPath();
  for (let i = 0; i <= 10; i++) { const x = Math.round(B.x + B.w * i / 10) + 0.5; g.moveTo(x, B.y); g.lineTo(x, B.y + B.h); }
  for (let i = 0; i <= 10; i++) { const y = Math.round(B.y + B.h * i / 10) + 0.5; g.moveTo(B.x, y); g.lineTo(B.x + B.w, y); }
  g.stroke();
  g.strokeStyle = 'rgba(234,227,210,.28)'; g.strokeRect(B.x + 0.5, B.y + 0.5, B.w, B.h);
  g.font = '500 13px "Barlow Condensed", sans-serif'; g.textBaseline = 'middle';
  const text = (s, x, y, align = 'left', color = 'rgba(234,227,210,.66)') => { g.fillStyle = color; g.textAlign = align; g.fillText(s, x, y); };
  for (let i = 0; i <= 10; i += 1) text((S.ref - 10 * i).toFixed(0), B.x - 8, B.y + B.h * i / 10, 'right', i % 2 ? 'rgba(234,227,210,.38)' : 'rgba(234,227,210,.66)');

  const af = axisFmt(f0, f1);
  for (let i = 0; i <= 10; i += 2) text(af(f0 + (f1 - f0) * i / 10), B.x + B.w * i / 10, B.y + B.h + 14, i === 0 ? 'left' : i === 10 ? 'right' : 'center');
  // annotation
  const rbw = rbwNow(), auto = S.rbw === 'auto' && S.mode === 'swept' ? ' (auto)' : '';
  g.font = '500 14px "Barlow Condensed", sans-serif';
  text(`REF ${S.ref.toFixed(1)} dBm   10 dB/div   (dBm at the antenna)`, B.x, 16, 'left', '#EAE3D2');
  const mid = S.mode === 'rt'
    ? `REAL-TIME   RBW ${fmtBw(rbw)}   FFT ${fmtS(1.5 / rbw)}   ${RT_SPECTRA} spectra / frame   persistence ${S.persist > 1e6 ? '∞' : S.persist + ' s'}`
    : `RBW ${fmtBw(rbw)}${auto}   VBW ${fmtBw(rbw)}   SWT ${fmtS(swtNow())}   DET ${S.det.toUpperCase()}`;
  text(mid, B.x + B.w / 2, 16, 'center', '#EAE3D2');
  const [ff0, ff1] = spanF();
  g.font = '500 14px "Barlow Condensed", sans-serif';
  text(`CENTER ${fmtHz((ff0 + ff1) / 2, ff1 - ff0 < 1e6 ? 6 : 4)}`, B.x, H - 14, 'left', '#EAE3D2');
  text(`SPAN ${fmtBw(ff1 - ff0)}`, B.x + B.w, H - 14, 'right', '#EAE3D2');
  text(`${view.rx.name}  ·  NF ${view.rx.nf_db} dB  ·  0 dBi  ·  ${clock(t)}`, B.x + B.w / 2, H - 14, 'center', 'rgba(189,239,255,.85)');
  // DANL line
  const danl = 10 * Math.log10(thermalMw(rbw, view.rx.nf_db));
  g.setLineDash([3, 5]); g.strokeStyle = 'rgba(189,239,255,.25)'; g.beginPath(); g.moveTo(B.x, Y(danl)); g.lineTo(B.x + B.w, Y(danl)); g.stroke(); g.setLineDash([]);
  text('noise floor', B.x + B.w - 4, Y(danl) - 9, 'right', 'rgba(189,239,255,.4)');
  // traces
  g.save(); g.beginPath(); g.rect(B.x, B.y - 1, B.w, B.h + 2); g.clip();
  const line = (arr, color, width, alpha = 1) => {
    if (!arr) return;
    g.beginPath(); let pen = false;
    for (let i = 0; i < POINTS; i++) {
      const v = arr[i];
      if (!Number.isFinite(v)) { pen = false; continue; }
      if (pen) g.lineTo(X(i), Y(v)); else { g.moveTo(X(i), Y(v)); pen = true; }
    }
    g.globalAlpha = alpha; g.lineWidth = width; g.strokeStyle = color; g.stroke(); g.globalAlpha = 1;
  };
  if (holdOn) line(hold, '#FF3D9E', 1.4, 0.95);
  if (avgOn) line(avg, '#EAE3D2', 1.4, 0.9);
  if (S.mode === 'rt') line(live, 'rgba(255,255,255,.75)', 1);
  else {
    g.shadowColor = 'rgba(189,239,255,.55)'; g.shadowBlur = 6;
    line(live, '#BDEFFF', 1.6);
    g.shadowBlur = 0;
    if (live?.cursor !== undefined && live.cursor < POINTS) {
      const x = X(live.cursor);
      g.strokeStyle = 'rgba(255,197,58,.6)'; g.beginPath(); g.moveTo(x, B.y); g.lineTo(x, B.y + B.h); g.stroke();
    }
  }
  g.restore();
  // legend
  g.font = '500 13px "Barlow Condensed", sans-serif';
  let lx = B.x + 10;
  const key = (label, color) => { g.fillStyle = color; g.fillRect(lx, B.y + 12, 14, 3); text(label, lx + 19, B.y + 13, 'left', 'rgba(234,227,210,.7)'); lx += 30 + g.measureText(label).width; };
  key(S.mode === 'rt' ? '1 LIVE' : '1 CLR/WR', S.mode === 'rt' ? '#ffffff' : '#BDEFFF');
  if (holdOn) key('2 MAX HOLD', '#FF3D9E');
  if (avgOn) key('3 AVERAGE', '#EAE3D2');
  if (S.mode === 'rt') {
    const gx = B.x + B.w - 170, gy = B.y + 8;
    for (let i = 0; i < 120; i++) { const c = Math.round(i / 119 * 255) * 3; g.fillStyle = `rgb(${DENS[c]},${DENS[c + 1]},${DENS[c + 2]})`; g.fillRect(gx + i, gy, 1, 8); }
    text('0.03 %', gx, gy + 18, 'left', 'rgba(234,227,210,.5)'); text('100 % of the time', gx + 120, gy + 18, 'right', 'rgba(234,227,210,.5)');
  }
  // drag box
  if (drag && Math.abs(drag.x1 - drag.x0) > 4) {
    g.fillStyle = 'rgba(189,239,255,.10)'; g.strokeStyle = 'rgba(189,239,255,.6)';
    const x = Math.min(drag.x0, drag.x1), w = Math.abs(drag.x1 - drag.x0);
    g.fillRect(x, B.y, w, B.h); g.strokeRect(x + 0.5, B.y + 0.5, w, B.h);
  }
  // marker
  const tr = markerTrace();
  if (marker && tr) {
    const i = Math.round((marker.f - f0) / (f1 - f0) * (POINTS - 1));
    if (i >= 0 && i < POINTS && Number.isFinite(tr[i])) {
      const x = X(i), y = Y(tr[i]);
      g.fillStyle = '#FFC53A'; g.beginPath(); g.moveTo(x, y - 3); g.lineTo(x - 7, y - 14); g.lineTo(x + 7, y - 14); g.closePath(); g.fill();
      g.font = '600 12px "Barlow Condensed", sans-serif'; g.fillStyle = '#04122a'; g.textAlign = 'center'; g.fillText('1', x, y - 10);
      g.font = '600 17px "Barlow Condensed", sans-serif';
      text(`MKR1  ${fmtHz(f0 + (f1 - f0) * i / (POINTS - 1), f1 - f0 < 1e6 ? 6 : 4)}   ${tr[i].toFixed(1)} dBm`, B.x + B.w, 16, 'right', '#FFC53A');
      const who = identify(f0 + (f1 - f0) * i / (POINTS - 1), f1 - f0);
      if (who) text(who, B.x + B.w - 10, B.y + 32, 'right', 'rgba(255,197,58,.75)');
    }
  }
}

function markerTrace() { return holdOn && hold ? hold : S.mode === 'rt' ? last : (live ?? last); }

function drawFall() {
  [FW, FH] = fit(fall, fctx);
  const g = fctx, B = plotBox();
  g.fillStyle = '#030a1a'; g.fillRect(0, 0, FW, FH);
  const top = 22, h = FH - top - 8;
  g.imageSmoothingEnabled = false;
  g.drawImage(fallImg, 0, 0, POINTS, FALL_ROWS, B.x, top, B.w, h);
  g.strokeStyle = 'rgba(234,227,210,.28)'; g.strokeRect(B.x + 0.5, top + 0.5, B.w, h);
  g.font = '500 13px "Barlow Condensed", sans-serif'; g.textBaseline = 'middle';
  g.fillStyle = 'rgba(234,227,210,.66)'; g.textAlign = 'left'; g.fillText('SPECTROGRAM  ·  newest at top  ·  same frequency axis', B.x, 11);
  g.textAlign = 'right';
  if (fallTimes.length > 1) {
    g.fillText('now', B.x - 8, top + 6);
    const k = fallTimes.length - 1, age = fallTimes[0] - fallTimes[k];
    if (h * k / FALL_ROWS > 28) g.fillText('−' + fmtS(Math.max(age, 0)), B.x - 8, top + h * k / FALL_ROWS);
  }
  g.fillText(`colour: ${S.ref - RANGE_DB} to ${S.ref} dBm`, B.x + B.w, 11);
}

// ---------- truth, map, events ----------
let truthAt = -1;
function peakAt(em) {                     // the strongest the emitter has been at the receiver over its last scan
  const period = em.ant.type === 'scan' ? em.ant.period_s : em.ant.type === 'sector' ? em.ant.period_s : 0;
  if (!period) return view.receivedDbm(em, t);
  let best = -Infinity;
  for (let k = 0; k < 240; k++) best = Math.max(best, view.receivedDbm(em, t - period * k / 240));
  return best;
}

function state(em) {
  const v = view.v;
  if (!view.alive(em.unit, t)) return ['dead', 'LOST'];
  if (!view.on(em.id, t)) return ['off', 'SILENT'];
  const locks = view.locksAt(em.id, t);
  if (locks.length) return ['lock', 'LOCK ' + locks.map((u) => u).join(' ')];
  if (em.kind === 'noise') return ['jam', 'JAMMING'];
  if (v.heard && em.id in v.heard) return ['lock', 'HEARD'];
  return ['on', 'ON AIR'];
}

function emitterBand(em) {
  const agile = view.v.agile && em.agile_hz ? em.agile_hz : 0;
  if (em.kind === 'burst' && view.v.hop) return [em.burst.lo_hz, em.burst.hi_hz];
  const bw = (em.bw_hz ?? 2 / em.pw_s) + 2 * agile;
  return [em.f_hz - bw / 2, em.f_hz + bw / 2];
}

function drawTruth() {
  const body = $('truth').tBodies[0], [f0, f1] = spanF(), rows = [];
  const all = scene.emitters.map((e, i) => ({ ...e, seed: i + 1 })).sort((a, b) => a.f_hz - b.f_hz);
  for (const em of all) {
    const own = !(em.id in view.loss);
    const [lo, hi] = emitterBand(em), inside = hi >= f0 && lo <= f1;
    let st = ['off', 'OWN'], p = -Infinity;
    if (!own) { st = state(em); p = peakAt(view.emitters.find((e) => e.id === em.id)); }
    const w = Number.isFinite(p) ? Math.max(2, Math.min(60, (p + 130) * 0.3)) : 0;
    rows.push(`<tr data-id="${em.id}" class="${inside ? 'span' : ''} ${st[0] === 'off' || st[0] === 'dead' ? 'off' : ''}">
      <td>${em.name}</td><td class="f">${fmtHz(em.f_hz, em.f_hz < 1e9 ? 1 : 3)}</td>
      <td><span class="st ${st[0]}">${st[1]}</span></td>
      <td class="num">${Number.isFinite(p) ? `<span class="bar-db" style="width:${w}px"></span>${p.toFixed(0)}` : '—'}</td></tr>`);
  }
  body.innerHTML = rows.join('');
}

function drawMap() {
  [MW, MH] = fit(map, mctx);
  const g = mctx, [e0, e1, n0, n1] = scene.extent, k = Math.min(MW / (e1 - e0), MH / (n1 - n0));
  const ox = (MW - (e1 - e0) * k) / 2, oy = (MH - (n1 - n0) * k) / 2;
  const P = (e, n) => [ox + (e - e0) * k, oy + (n1 - n) * k];
  g.fillStyle = '#030a1a'; g.fillRect(0, 0, MW, MH);
  g.strokeStyle = 'rgba(234,227,210,.35)'; g.lineWidth = 1;
  for (const line of scene.coast) { g.beginPath(); line.forEach(([e, n], i) => { const [x, y] = P(e, n); i ? g.lineTo(x, y) : g.moveTo(x, y); }); g.stroke(); }
  const [re, rn] = view.pos(rxId, t), [rx, ry] = P(re, rn);
  const floor = 10 * Math.log10(thermalMw(1e6, view.rx.nf_db));
  for (const em of view.emitters) {
    const p = view.receivedDbm(em, t);
    if (!(p > floor + 6)) continue;
    const [ee, en] = view.pos(em.unit, t), [x, y] = P(ee, en);
    g.strokeStyle = em.kind === 'noise' ? 'rgba(255,197,58,.55)' : `rgba(255,61,158,${Math.min(0.9, 0.15 + (p - floor) / 80)})`;
    g.lineWidth = 1.2; g.beginPath(); g.moveTo(rx, ry); g.lineTo(x, y); g.stroke();
  }
  g.font = '500 11px "Barlow Condensed", sans-serif'; g.textBaseline = 'middle'; g.textAlign = 'left';
  for (const u of scene.units) {
    const [e, n] = view.pos(u.id, t), [x, y] = P(e, n), dead = !view.alive(u.id, t);
    const radiating = view.emitters.some((em) => em.unit === u.id && view.on(em.id, t)) || scene.emitters.some((em) => em.unit === u.id && view.v.on[em.id]?.some(([a, b]) => t >= a && t < b));
    g.fillStyle = dead ? 'rgba(234,227,210,.25)' : u.side === 'blue' ? '#BDEFFF' : radiating ? '#FF3D9E' : 'rgba(234,227,210,.6)';
    if (u.flies) { g.beginPath(); g.arc(x, y, 2.6, 0, 2 * Math.PI); g.fill(); } else g.fillRect(x - 2.5, y - 2.5, 5, 5);
    const named = scene.live ? (u.id === rxId || view.emitters.some((em) => em.unit === u.id)) : (u.role !== 'striker' || u.id === 'S1');
    if (!dead && named) { g.fillStyle = 'rgba(234,227,210,.5)'; g.fillText(u.label ?? u.id, x + 5, y); }
  }
  g.strokeStyle = '#BDEFFF'; g.lineWidth = 1.5; g.beginPath(); g.arc(rx, ry, 7, 0, 2 * Math.PI); g.stroke();
  g.fillStyle = 'rgba(234,227,210,.5)'; g.textAlign = 'right'; g.fillText('lines: what the receiver hears above its noise', MW - 6, MH - 9);
}

function drawEvents() {
  const ev = view.v.events.filter((e) => e.t <= t && e.kind !== 'link').slice(-6).reverse();
  $('events').innerHTML = ev.map((e) => `<li><b>${mmss(e.t)}</b><span>${e.text}</span></li>`).join('');
}

function identify(f, span) {           // which emitter the marker is on, from the truth (an analyst would not know this)
  let best = null, d = Infinity;
  for (const em of view.emitters) {
    const [lo, hi] = emitterBand(em);
    const dist = f < lo ? lo - f : f > hi ? f - hi : 0;
    if (dist < d && dist < span / 40 && view.receivedDbm(em, t) > -170) { d = dist; best = em; }
  }
  return best ? 'truth: ' + best.name : '';
}

// ---------- controls ----------
function setPreset(i) {
  const p = PRESETS[i];
  S.preset = i; S.mode = p.mode ?? 'swept'; S.ref = p.ref;
  if (S.mode === 'rt') { S.fc = p.fc; S.span = p.span; } else { S.f0 = p.f0; S.f1 = p.f1; S.rbw = p.rbw; }
  marker = null; syncControls(); resetTraces();
}

function setSpan(f0, f1) {
  f0 = Math.max(F_MIN, f0); f1 = Math.min(F_MAX, f1);
  if (f1 - f0 < 1e3) { const c = (f0 + f1) / 2; f0 = c - 500; f1 = c + 500; }
  if (S.mode === 'rt') { S.fc = (f0 + f1) / 2; S.span = Math.min(RT_MAX_SPAN, Math.max(1e5, f1 - f0)); }
  else { S.f0 = f0; S.f1 = f1; }
  S.preset = -1; syncControls(); resetTraces();
}

function syncControls() {
  [...$('presets').children].forEach((b, i) => b.setAttribute('aria-pressed', String(i === S.preset)));
  for (const b of $('mode').children) b.setAttribute('aria-pressed', String(b.dataset.v === S.mode));
  for (const b of $('det').children) { b.setAttribute('aria-pressed', String(b.dataset.v === S.det)); b.disabled = S.mode === 'rt'; }
  $('traces').children[0].setAttribute('aria-pressed', String(holdOn));
  $('traces').children[1].setAttribute('aria-pressed', String(avgOn));
  const r = $('rbw');
  r.disabled = S.mode === 'rt';
  if (S.mode === 'rt') { r.innerHTML = `<option>${fmtBw(rbwNow())}</option>`; }
  else {
    r.innerHTML = ['<option value="auto">Auto</option>', ...RBWS.map((x) => `<option value="${x}">${fmtBw(x)}</option>`)].join('');
    r.value = String(S.rbw);
  }
  $('ref').value = String(S.ref);
  $('persist').disabled = S.mode !== 'rt';
}

function setView(keep = false) {
  view = new View(scene, vkey, rxId);
  if (!keep) resetTraces();
}

function fillPickers() {
  const vs = $('variant'), rs = $('receiver');
  vs.innerHTML = scene.order.map((k) => `<option value="${k}">${scene.variants[k].label}</option>`).join('');
  vs.value = vkey;
  rs.innerHTML = scene.receivers.map((r) => `<option value="${r.id}">${r.name}</option>`).join('');
  rs.value = rxId;
}

// Live from CMO: the server rebuilds the scene from each snapshot; the page follows the newest moment, moving
// between snapshots at the rate CMO's clock has been running.
function takeLive(s) {
  if (!s) return;
  if (liveSeen !== null && s.scenario_time === liveSeen.scenario_time) return;
  const nowReal = performance.now() / 1000;
  if (liveSeen !== null && nowReal > liveReal) liveRate = Math.max(0, Math.min(1000, (s.scenario_time - liveSeen.scenario_time) / (nowReal - liveReal)));
  liveSeen = s; liveReal = nowReal;
  const first = !scene;
  scene = s; vkey = 'live';
  if (!scene.receivers.some((r) => r.id === rxId)) rxId = scene.receivers[0]?.id;
  if (!rxId) return;
  setView(!first);
  fillPickers();
  $('scrub').max = scene.duration;
  if (first || t < scene.first || t > scene.duration || scene.duration - t > 6 * scene.step_s) setTime(Math.max(scene.first, scene.duration - scene.step_s));
}

async function pollLive() {
  try {
    const r = await fetch('live.json', { cache: 'no-store' });
    takeLive(await r.json());
  } catch (e) { /* the server is not up yet */ }
  setTimeout(pollLive, 1000);
}

function setTime(nt) { t = Math.max(0, Math.min(scene.duration, nt)); tPrev = t; cur = null; }

function markerPeak(next = false) {
  const tr = markerTrace(), [f0, f1] = spanF();
  if (!tr) return;
  let excl = null;
  if (next && marker) { const i = Math.round((marker.f - f0) / (f1 - f0) * (POINTS - 1)); excl = [i, tr[i]]; }
  let bi = -1, bv = -Infinity;
  for (let i = 2; i < POINTS - 2; i++) {
    const v = tr[i];
    if (!(v >= tr[i - 1] && v >= tr[i + 1] && v >= tr[i - 2] && v >= tr[i + 2])) continue;
    if (excl && (Math.abs(i - excl[0]) < 6 || v >= excl[1])) continue;
    if (v > bv) { bv = v; bi = i; }
  }
  if (bi >= 0) marker = { f: f0 + (f1 - f0) * bi / (POINTS - 1) };
}

function freqAtX(x) { const B = plotBox(), [f0, f1] = spanF(); return f0 + (f1 - f0) * Math.min(1, Math.max(0, (x - B.x) / B.w)); }

function wire() {
  const vs = $('variant'), rs = $('receiver');
  fillPickers();
  vs.addEventListener('change', () => { vkey = vs.value; setView(); });
  rs.addEventListener('change', () => { rxId = rs.value; setView(); });
  if (liveMode) $('speeds').hidden = true;
  $('presets').innerHTML = PRESETS.map((p) => `<button>${p.name}<small>${p.sub}</small></button>`).join('');
  [...$('presets').children].forEach((b, i) => b.addEventListener('click', () => setPreset(i)));
  $('speeds').innerHTML = SPEEDS.map((s) => `<button aria-pressed="${s === speed}">${s}×</button>`).join('');
  [...$('speeds').children].forEach((b, i) => b.addEventListener('click', () => {
    speed = SPEEDS[i]; [...$('speeds').children].forEach((c, j) => c.setAttribute('aria-pressed', String(j === i)));
  }));
  const play = $('play');
  const setPlay = (p) => { playing = p; play.textContent = p ? '❚❚' : '▶'; };
  play.addEventListener('click', () => setPlay(!playing));
  const scrub = $('scrub');
  scrub.max = scene.duration;
  scrub.addEventListener('input', () => { setTime(+scrub.value); resetTraces(); });
  for (const b of $('mode').children) b.addEventListener('click', () => {
    if (b.dataset.v === S.mode) return;
    const [f0, f1] = spanF();
    S.mode = b.dataset.v;
    if (S.mode === 'rt') { S.fc = (f0 + f1) / 2; S.span = Math.min(RT_MAX_SPAN, f1 - f0); } else { S.f0 = S.fc - S.span / 2; S.f1 = S.fc + S.span / 2; S.rbw = 'auto'; }
    S.preset = -1; syncControls(); resetTraces();
  });
  for (const b of $('det').children) b.addEventListener('click', () => { S.det = b.dataset.v; syncControls(); resetTraces(); });
  $('rbw').addEventListener('change', (e) => { S.rbw = e.target.value === 'auto' ? 'auto' : +e.target.value; resetTraces(); });
  $('ref').innerHTML = [0, -10, -20, -30, -40, -50, -60].map((r) => `<option value="${r}">${r} dBm</option>`).join('');
  $('ref').addEventListener('change', (e) => { S.ref = +e.target.value; resetTraces(); });
  $('persist').addEventListener('change', (e) => { S.persist = +e.target.value; });
  const tb = $('traces').children;
  tb[0].addEventListener('click', () => { holdOn = !holdOn; hold = null; syncControls(); });
  tb[1].addEventListener('click', () => { avgOn = !avgOn; avg = null; avgN = 0; syncControls(); });
  tb[2].addEventListener('click', () => { const m = marker; resetTraces(); marker = m; });
  const mk = $('markers').children;
  mk[0].addEventListener('click', () => markerPeak(false));
  mk[1].addEventListener('click', () => markerPeak(true));
  mk[2].addEventListener('click', () => {
    if (!marker) markerPeak(false);
    if (!marker) return;
    const [f0, f1] = spanF(), w = (f1 - f0) / 10;
    setSpan(marker.f - w / 2, marker.f + w / 2);
    marker = { f: (S.mode === 'rt' ? S.fc : (S.f0 + S.f1) / 2) };
  });
  mk[3].addEventListener('click', () => { marker = null; });
  $('truth').tBodies[0].addEventListener('click', (e) => {
    const row = e.target.closest('tr'); if (!row) return;
    const em = scene.emitters.find((x) => x.id === row.dataset.id);
    const [lo, hi] = emitterBand({ ...em });
    const w = Math.max((hi - lo) * 1.6, em.kind === 'pulse' ? 8 / em.pw_s : 1e6);
    if (S.mode === 'rt' && w > RT_MAX_SPAN) S.mode = 'swept';
    if (S.mode === 'swept') S.rbw = 'auto';
    setSpan(em.f_hz - w / 2, em.f_hz + w / 2);
    marker = { f: em.f_hz };
  });
  // screen gestures
  screen.addEventListener('pointerdown', (e) => { const r = screen.getBoundingClientRect(); drag = { x0: e.clientX - r.left, x1: e.clientX - r.left }; screen.setPointerCapture(e.pointerId); });
  screen.addEventListener('pointermove', (e) => { if (drag) { const r = screen.getBoundingClientRect(); drag.x1 = e.clientX - r.left; } });
  screen.addEventListener('pointerup', () => {
    if (!drag) return;
    const { x0, x1 } = drag; drag = null;
    if (Math.abs(x1 - x0) > 6) { setSpan(freqAtX(Math.min(x0, x1)), freqAtX(Math.max(x0, x1))); return; }
    const tr = markerTrace(), B = plotBox(), [f0, f1] = spanF();
    let i = Math.round((x0 - B.x) / B.w * (POINTS - 1)), best = i;
    if (tr) for (let j = Math.max(0, i - 12); j <= Math.min(POINTS - 1, i + 12); j++) if (tr[j] > tr[best]) best = j;
    if (best >= 0 && best < POINTS) marker = { f: f0 + (f1 - f0) * best / (POINTS - 1) };
  });
  screen.addEventListener('dblclick', () => setPreset(S.preset >= 0 ? S.preset : 0));
  screen.addEventListener('wheel', (e) => {
    e.preventDefault();
    const r = screen.getBoundingClientRect(), fx = freqAtX(e.clientX - r.left), [f0, f1] = spanF(), z = e.deltaY > 0 ? 1.25 : 0.8;
    setSpan(fx - (fx - f0) * z, fx + (f1 - fx) * z);
  }, { passive: false });
  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT') return;
    if (e.code === 'Space') { e.preventDefault(); setPlay(!playing); }
    if (e.key === 'p') markerPeak(false);
    if (e.key === 'n') markerPeak(true);
  });
}

// ---------- loop ----------
function frame(now) {
  const dtReal = lastReal === null ? 1 / 60 : Math.min(0.1, (now - lastReal) / 1000);
  lastReal = now;
  tPrev = t;
  if (playing && liveMode) t = Math.min(scene.duration, t + dtReal * liveRate);
  else if (playing) { t += dtReal * speed; if (t >= scene.duration) { t = scene.duration; playing = false; $('play').textContent = '▶'; } }
  if (S.mode === 'rt') acquireRt(dtReal); else acquireSwept(dtReal);
  drawScreen(); drawFall();
  if (Math.floor(now / 250) !== truthAt) { truthAt = Math.floor(now / 250); drawTruth(); drawMap(); drawEvents(); }
  $('time').textContent = liveMode ? 'LIVE ' + new Date((scene.scenario_time - scene.duration + t) * 1000).toISOString().slice(11, 19) + 'Z' : clock(t);
  if (document.activeElement !== $('scrub')) $('scrub').value = String(Math.round(t));
  const lost = !view.alive(rxId, t), box = $('lost');
  box.hidden = !lost;
  if (lost) box.textContent = `RECEIVER LOST · ${view.rx.name} went down at ${clock(view.v.dead[rxId])}`;
  requestAnimationFrame(frame);
}

async function load() {
  const inline = document.getElementById('scene-data');
  if (inline) return JSON.parse(inline.textContent);
  if (liveMode) {                               // wait for the first snapshot from CMO
    $('lost').hidden = false;
    $('lost').textContent = 'WAITING FOR CMO · run ew-toolbox cmo-live and start the scenario';
    for (;;) {
      try { const s = await (await fetch('live.json', { cache: 'no-store' })).json(); if (s && s.receivers.length) return s; } catch (e) { /* not up yet */ }
      await new Promise((r) => setTimeout(r, 1000));
    }
  }
  return (await fetch('data/specan.json')).json();
}

liveMode = new URLSearchParams(location.search).has('live');
load().then((s) => {
  scene = null; vkey = s.default; rxId = liveMode ? null : 'E1';
  if (liveMode) { takeLive(s); setTimeout(pollLive, 1000); } else scene = s;
  fallImg = document.createElement('canvas'); fallImg.width = POINTS; fallImg.height = FALL_ROWS; fallCtx = fallImg.getContext('2d');
  const q = new URLSearchParams(location.search);
  if (q.has('run') && s.variants[q.get('run')]) vkey = q.get('run');
  if (q.has('rx') && s.receivers.some((r) => r.id === q.get('rx'))) rxId = q.get('rx');
  if (q.has('t')) t = tPrev = +q.get('t');
  if (q.has('speed')) speed = +q.get('speed');
  if (!liveMode) setView();
  wire();
  setPreset(q.has('preset') ? +q.get('preset') : 0);
  if (q.has('paused')) { playing = false; $('play').textContent = '▶'; }
  requestAnimationFrame(frame);
});

// for tests and film-making: step the clock without the animation loop
window.__specan = { get t() { return t; }, get hold() { return hold; }, get view() { return view; }, get S() { return S; }, set t(v) { setTime(v); }, preset: setPreset, step(dt) { lastReal = null; tPrev = t; t += dt; S.mode === 'rt' ? acquireRt(dt) : acquireSwept(dt); drawScreen(); drawFall(); drawTruth(); drawMap(); drawEvents(); } };
