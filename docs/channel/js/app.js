import { PRESETS, ORDERS, makeTap, responseDb, psk, describe, rng, gauss } from "./model.js";

const BAND = 3000, NF = 240, FRAME_S = 0.05, HISTORY_S = 20, NSYM = 320;
const FREQS = Array.from({ length: NF }, (_, i) => -BAND / 2 + (i + 0.5) * BAND / NF);
const C = { bone: "#EAE3D2", bone2: "rgba(234,227,210,.66)", bone3: "rgba(234,227,210,.38)", rule: "rgba(234,227,210,.14)",
  ice: "#BDEFFF", magenta: "#FF3D9E", sodium: "#FFC53A", shelf: "#1B4F7C" };

const BASE = { tau: 2, spreadLog: 0, snr: 25, mod: "QPSK", baud: 1200, shift: 170, track: 0, run: 1, seed: 1 };
const LIST = [
  { name: "Good", key: "good", set: { baud: 1200 }, story: "Half a millisecond apart, a tenth of a hertz of Doppler: the notches are 2 kHz apart and drift slowly across the channel. A 1200 Bd signal sees most of its band fade together, and the echo lands 0.6 of a symbol late." },
  { name: "Moderate", key: "moderate", set: {}, story: "One millisecond, half a hertz: a notch every kilohertz, fading every couple of seconds. Watch the FSK tones take turns to fade while the other holds." },
  { name: "Poor", key: "poor", set: {}, story: "Two milliseconds, one hertz: notches every 500 Hz sweep through the band. At 1200 Bd the echo arrives 2.4 symbols late, so QPSK smears into a cloud however strong the signal. Switch the receiver to follow the fading: the cloud stops turning, but the smear stays. That needs an equalizer." },
  { name: "Flutter", key: "flutter", set: { baud: 300 }, story: "Polar and auroral paths: ten hertz of Doppler. The taps turn round faster than a slow carrier loop can follow; at 75 Bd each symbol sees a different channel." },
  { name: "Low, disturbed", key: "low-disturbed", set: { baud: 75 }, story: "Six milliseconds and ten hertz. Notches 167 Hz apart: a 170 Hz FSK pair sits almost on one notch spacing, so mark and space fade out of step. Slow symbols dodge the delay, but the Doppler still spins them." },
  { name: "High, disturbed", key: "high-disturbed", set: { baud: 75 }, story: "The worst of ITU-R F.1487: seven milliseconds and thirty hertz. No single-carrier modem survives this without heavy coding and interleaving." },
  { name: "Slow symbols", key: "poor", set: { baud: 75, mod: "8PSK" }, story: "The poor channel again, at 75 Bd. The echo is now 0.15 of a symbol late, so there is hardly any smear; what is left is flat fading, which a receiver that follows the fading (AGC and carrier loop) takes away, except in the deepest fades, where its gain runs out. That is why HF modems went slow and parallel (MIL-STD-188-110's 39-tone mode, OFDM in DRM)." },
  { name: "One path", key: null, set: { tau: 0, spreadLog: -2 }, story: "No second path and almost no Doppler: just noise. Here the constellation is as clean as the signal-to-noise allows." },
];

const state = { ...BASE };
const $ = (id) => document.getElementById(id);
let activePreset = 2, taps = null, t = 0, lastWall = null, lastRow = -1;
const trace = [];                                                    // [{t, mark, space, p1, p2}]

// ---------------------------------------------------------------- state and URL
function spread() { return 10 ** state.spreadLog; }
function readHash() {
  const h = new URLSearchParams(location.hash.slice(1));
  for (const k of Object.keys(BASE)) if (h.has(k)) state[k] = k === "mod" ? h.get(k) : Number(h.get(k));
  if (h.has("p")) activePreset = Number(h.get("p"));
  else if ([...h.keys()].length) activePreset = -1;
}
function writeHash() {
  const h = new URLSearchParams();
  for (const k of Object.keys(BASE)) if (k !== "run") h.set(k, String(state[k]));
  if (activePreset >= 0) h.set("p", activePreset);
  window.history.replaceState(null, "", "#" + h);
}
function applyPreset(i) {
  const p = LIST[i];
  Object.assign(state, { ...BASE, run: state.run, seed: state.seed, track: state.track, snr: state.snr });
  if (p.key) { const [d, s] = PRESETS[p.key]; state.tau = d * 1e3; state.spreadLog = Math.log10(s); }
  Object.assign(state, p.set);
  activePreset = i;
}

// ---------------------------------------------------------------- controls
const SLIDERS = {
  tau: (v) => `${Number(v).toFixed(1)} ms`,
  spreadLog: (v) => { const s = 10 ** v; return s < 1 ? `${s.toFixed(2)} Hz` : `${s.toFixed(1)} Hz`; },
  snr: (v) => `${v} dB`,
};
function bind() {
  for (const [id, fmt] of Object.entries(SLIDERS)) {
    const el = $(id);
    el.addEventListener("input", () => { state[id] = Number(el.value); el.nextElementSibling.value = fmt(el.value); activePreset = -1; changed(id === "spreadLog"); });
  }
  for (const id of ["mod", "baud", "shift", "track", "run"]) {
    $(id).addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b) return;
      state[id] = id === "mod" ? b.dataset.v : Number(b.dataset.v);
      if (id !== "run" && id !== "track") activePreset = -1;
      if (id === "run" && state.run) lastWall = null;
      changed(false);
    });
  }
  $("reroll").addEventListener("click", () => { state.seed += 2; changed(true); });
  const pg = $("presets");
  LIST.forEach((p, i) => {
    const b = document.createElement("button");
    b.textContent = p.name;
    b.addEventListener("click", () => { applyPreset(i); changed(true); });
    pg.appendChild(b);
  });
}
function syncControls() {
  for (const [id, fmt] of Object.entries(SLIDERS)) { $(id).value = state[id]; $(id).nextElementSibling.value = fmt(state[id]); }
  for (const id of ["mod", "baud", "shift", "track", "run"]) {
    for (const b of $(id).querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset.v === String(state[id])));
  }
  [...$("presets").children].forEach((b, i) => b.setAttribute("aria-pressed", String(i === activePreset)));
  $("story").textContent = activePreset >= 0 ? LIST[activePreset].story : "Your own channel. Pick a preset to start from one of ITU-R F.1487's.";
}
function changed(newTaps) {
  if (newTaps || !taps) taps = [makeTap(spread(), state.seed), makeTap(spread(), state.seed + 1)];
  syncControls();
  writeHash();
  facts();
  drawScattering();
  if (!state.run) drawAll();
}

// ---------------------------------------------------------------- canvases
function fit(cv) {
  const r = cv.getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(10, Math.round(r.width * dpr)), h = Math.max(10, Math.round(r.height * dpr));
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; return true; }
  return false;
}
const RAMP = [[3, 10, 26], [11, 31, 63], [27, 79, 124], [189, 239, 255], [234, 227, 210]];
const DB_LO = -24, DB_HI = 9;                                        // 0 dB, the average, lands in the blues
function colour(db) {
  const x = Math.min(1, Math.max(0, (db - DB_LO) / (DB_HI - DB_LO))) * (RAMP.length - 1);
  const i = Math.min(RAMP.length - 2, Math.floor(x)), f = x - i;
  return RAMP[i].map((c, j) => Math.round(c + (RAMP[i + 1][j] - c) * f));
}

// waterfall: an offscreen strip NF wide, one row per frame, scrolled down
const strip = document.createElement("canvas");
strip.width = NF; strip.height = Math.round(HISTORY_S / FRAME_S);
const sctx = strip.getContext("2d");
sctx.fillStyle = "#030a1a"; sctx.fillRect(0, 0, strip.width, strip.height);
function pushRow(g1, g2) {
  sctx.drawImage(strip, 0, 1);
  const db = responseDb(g1, g2, FREQS, state.tau * 1e-3);
  const img = sctx.createImageData(NF, 1);
  db.forEach((v, i) => { const [r, g, b] = colour(v); img.data.set([r, g, b, 255], 4 * i); });
  sctx.putImageData(img, 0, 0);
}
function drawWaterfall() {
  const cv = $("wf"); fit(cv);
  const x = cv.getContext("2d"), W = cv.width, H = cv.height, dpr = W / cv.getBoundingClientRect().width;
  const L = 52 * dpr, B = 26 * dpr, T = 8 * dpr, R = 12 * dpr;
  x.clearRect(0, 0, W, H);
  x.imageSmoothingEnabled = false;
  x.drawImage(strip, L, T, W - L - R, H - T - B);
  const fx = (f) => L + (f + BAND / 2) / BAND * (W - L - R);
  // signal band and FSK tones
  const bw = state.baud * 1.35;
  x.strokeStyle = C.sodium; x.lineWidth = 1.5 * dpr; x.setLineDash([5 * dpr, 4 * dpr]);
  for (const f of [-bw / 2, bw / 2]) if (Math.abs(f) < BAND / 2) { x.beginPath(); x.moveTo(fx(f), T); x.lineTo(fx(f), H - B); x.stroke(); }
  x.setLineDash([]); x.strokeStyle = C.magenta;
  for (const f of [-state.shift / 2, state.shift / 2]) { x.beginPath(); x.moveTo(fx(f), T); x.lineTo(fx(f), T + 10 * dpr); x.stroke(); }
  // axes
  x.fillStyle = C.bone2; x.font = `${12 * dpr}px "Barlow Semi Condensed", sans-serif`; x.textAlign = "center";
  for (let f = -1500; f <= 1500; f += 500) {
    x.textAlign = f === -1500 ? "left" : f === 1500 ? "right" : "center";
    x.fillText(`${f > 0 ? "+" : ""}${f}${f === 1500 ? " Hz" : ""}`, fx(f), H - 8 * dpr);
  }
  x.textAlign = "right";
  for (let s = 0; s <= HISTORY_S; s += 5) { const y = T + s / HISTORY_S * (H - T - B); x.fillText(s === 0 ? "now" : `−${s} s`, L - 6 * dpr, y + 4 * dpr); }
}

function drawScattering() {
  const cv = $("sf"); fit(cv);
  const x = cv.getContext("2d"), W = cv.width, H = cv.height, dpr = W / cv.getBoundingClientRect().width;
  const L = 44 * dpr, B = 30 * dpr, T = 30 * dpr, R = 12 * dpr;
  x.clearRect(0, 0, W, H);
  const s = spread(), dmin = -0.6, dmax = 8, vmax = Math.max(1.5 * s, 0.6);
  const px = (d) => L + (d - dmin) / (dmax - dmin) * (W - L - R), py = (v) => T + (1 - (v + vmax) / (2 * vmax)) * (H - T - B);
  const sig = Math.max(s / 2, 1e-3);
  for (const d of [0, state.tau]) {
    const cx = px(d);
    const ry = Math.max(3 * dpr, (py(0) - py(sig * 2))), rx = 5 * dpr;
    x.save(); x.translate(cx, py(0)); x.scale(rx, ry);
    const gg = x.createRadialGradient(0, 0, 0, 0, 0, 1);
    gg.addColorStop(0, "rgba(189,239,255,.95)"); gg.addColorStop(0.5, "rgba(189,239,255,.35)"); gg.addColorStop(1, "rgba(189,239,255,0)");
    x.fillStyle = gg; x.beginPath(); x.arc(0, 0, 1, 0, 2 * Math.PI); x.fill(); x.restore();
  }
  x.strokeStyle = C.rule; x.lineWidth = dpr; x.strokeRect(L, T, W - L - R, H - T - B);
  x.fillStyle = C.bone2; x.font = `${12 * dpr}px "Barlow Semi Condensed", sans-serif`; x.textAlign = "center";
  for (let d = 0; d <= dmax; d += 2) x.fillText(`${d}`, px(d), H - 14 * dpr);
  x.fillText("delay (ms)", px(dmax / 2), H - 2 * dpr);
  x.textAlign = "right";
  for (const v of [-vmax, 0, vmax]) x.fillText(`${v > 0 ? "+" : ""}${v.toFixed(v === 0 ? 0 : 1)}`, L - 5 * dpr, py(v) + 4 * dpr);
  x.save(); x.translate(12 * dpr, py(0)); x.rotate(-Math.PI / 2); x.textAlign = "center"; x.fillText("Doppler (Hz)", 0, 0); x.restore();
}

function tapsAt(tt) { return [taps[0](tt), taps[1](tt)]; }
function hAt(g1, g2, f) { return responseDb(g1, g2, [f], state.tau * 1e-3)[0]; }

function drawTones() {
  const cv = $("tones"); fit(cv);
  const x = cv.getContext("2d"), W = cv.width, H = cv.height, dpr = W / cv.getBoundingClientRect().width;
  const L = 40 * dpr, B = 22 * dpr, T = 30 * dpr, R = 10 * dpr;
  x.clearRect(0, 0, W, H);
  const py = (db) => T + (1 - (Math.max(-30, Math.min(8, db)) + 30) / 38) * (H - T - B);
  const px = (age) => W - R - age / HISTORY_S * (W - L - R);
  x.strokeStyle = C.rule; x.lineWidth = dpr;
  for (const db of [0, -10, -20, -30]) { x.beginPath(); x.moveTo(L, py(db)); x.lineTo(W - R, py(db)); x.stroke(); }
  const line = (key, col, wdt, dash) => {
    x.strokeStyle = col; x.lineWidth = wdt * dpr; x.setLineDash(dash.map((d) => d * dpr)); x.beginPath();
    trace.forEach((p, i) => { const X = px(t - p.t), Y = py(p[key]); i ? x.lineTo(X, Y) : x.moveTo(X, Y); });
    x.stroke(); x.setLineDash([]);
  };
  line("p1", C.bone3, 1, [3, 3]); line("p2", C.bone3, 1, [1, 3]);
  line("space", C.ice, 1.6, []); line("mark", C.magenta, 1.6, []);
  x.fillStyle = C.bone2; x.font = `${12 * dpr}px "Barlow Semi Condensed", sans-serif`; x.textAlign = "right";
  for (const db of [0, -10, -20, -30]) x.fillText(`${db}`, L - 5 * dpr, py(db) + 4 * dpr);
  x.textAlign = "center";
  for (let s = 0; s <= HISTORY_S; s += 5) x.fillText(s === 0 ? "now" : `−${s} s`, px(s), H - 5 * dpr);
  x.textAlign = "left"; x.fillText("dB", 6 * dpr, T - 8 * dpr);
}

// symbols and noise fixed per symbol index, so the cloud does not flicker between frames
function hash(n) { let h = (n ^ 0x9E3779B9) >>> 0; h = Math.imul(h ^ (h >>> 16), 0x85EBCA6B); h = Math.imul(h ^ (h >>> 13), 0xC2B2AE35); return (h ^ (h >>> 16)) >>> 0; }
function drawConstellation() {
  const cv = $("con"); fit(cv);
  const x = cv.getContext("2d"), W = cv.width, H = cv.height, dpr = W / cv.getBoundingClientRect().width;
  x.clearRect(0, 0, W, H);
  const M = ORDERS[state.mod], k1 = Math.floor(t * state.baud);
  const sym = [], t1 = [], t2 = [], noise = [];
  const sigma = Math.sqrt(0.5 * 10 ** (-state.snr / 10));
  for (let i = 0; i < NSYM; i++) {
    const k = k1 - NSYM + 1 + i, r = rng(hash(k + 7919 * state.seed));
    sym.push(Math.floor(r() * M));
    noise.push([gauss(r) * sigma, gauss(r) * sigma]);
    const [g1, g2] = tapsAt(k / state.baud); t1.push(g1); t2.push(g2);
  }
  const pts = psk(sym, M, state.tau * 1e-3 * state.baud, t1, t2, noise, !!state.track);
  const cx = W / 2, cy = (H + 20 * dpr) / 2, sc = Math.min(W, H - 24 * dpr) / 2 / 2.0;
  x.strokeStyle = C.rule; x.lineWidth = dpr;
  x.beginPath(); x.moveTo(cx - 2 * sc, cy); x.lineTo(cx + 2 * sc, cy); x.moveTo(cx, cy - 2 * sc); x.lineTo(cx, cy + 2 * sc); x.stroke();
  x.beginPath(); x.arc(cx, cy, sc, 0, 2 * Math.PI); x.stroke();
  pts.forEach(([re, im], i) => {
    const a = 0.15 + 0.85 * i / NSYM;
    x.fillStyle = `rgba(189,239,255,${a.toFixed(2)})`;
    x.beginPath(); x.arc(cx + re * sc, cy - im * sc, 1.8 * dpr, 0, 2 * Math.PI); x.fill();
  });
  x.fillStyle = C.bone3; x.font = `${11 * dpr}px "Barlow Semi Condensed", sans-serif`; x.textAlign = "left";
  x.fillText(`last ${NSYM} symbols, ${(NSYM / state.baud).toFixed(NSYM / state.baud < 1 ? 2 : 1)} s`, 8 * dpr, H - 8 * dpr);
}

function drawAll() { drawWaterfall(); drawTones(); drawConstellation(); }

// ---------------------------------------------------------------- readouts
function fmtHz(f) { return f === Infinity ? "none" : f >= 1000 ? `${(f / 1000).toFixed(2)} kHz` : `${f.toFixed(0)} Hz`; }
function fmtS(s) {
  if (s === Infinity) return "never";
  if (s >= 1) return `${s.toFixed(1)} s`;
  const ms = s * 1e3;
  return `${ms >= 10 ? ms.toFixed(0) : ms.toPrecision(2)} ms`;
}
function facts() {
  const d = describe(state.tau * 1e-3, spread(), state.baud);
  const rows = [
    ["Notches every", fmtHz(d.notchSpacingHz)],
    ["A path fades about every", fmtS(d.fadeEveryS)],
    ["One symbol lasts", fmtS(d.symbolS)],
    ["The echo arrives", `<b>${d.echoSymbols.toFixed(2)}</b> symbols late`],
    ["The signal is", `${fmtHz(d.bandwidthHz)} wide`],
  ];
  $("facts").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
  let v;
  if (d.echoSymbols > 0.5) v = "The echo lands more than half a symbol late: intersymbol interference. No AGC or carrier loop removes it; an equalizer (MIL-STD-188-110's probes, STANAG 4285's known symbols) or slower symbols do.";
  else if (d.selective) v = "The band spans part of a notch spacing, so its edges fade unevenly, but the echo is still within a symbol: a short equalizer or a little coding copes.";
  else v = "The whole band fades together: flat fading. A receiver that follows the fading (AGC and carrier loop) takes most of it away; switch it on.";
  if (d.fast) v += " The channel also moves within a hundred symbols: the loop has to be quick.";
  $("verdict").textContent = v;
}

// ---------------------------------------------------------------- the clock
function frame(now) {
  if (state.run) {
    if (lastWall == null) lastWall = now;
    t += Math.min(0.25, (now - lastWall) / 1000);
    lastWall = now;
    const row = Math.floor(t / FRAME_S);
    if (row !== lastRow) {
      const steps = lastRow < 0 ? 1 : Math.min(row - lastRow, 10);
      for (let i = steps - 1; i >= 0; i--) {
        const tt = (row - i) * FRAME_S, [g1, g2] = tapsAt(tt);
        pushRow(g1, g2);
        const p = (g) => 10 * Math.log10(g[0] * g[0] + g[1] * g[1] + 1e-18);
        trace.push({ t: tt, mark: hAt(g1, g2, state.shift / 2), space: hAt(g1, g2, -state.shift / 2), p1: p(g1) - 3.01, p2: p(g2) - 3.01 });
      }
      while (trace.length && t - trace[0].t > HISTORY_S) trace.shift();
      lastRow = row;
    }
    drawAll();
  }
  requestAnimationFrame(frame);
}

readHash();
if (activePreset >= 0 && !location.hash.includes("tau")) applyPreset(activePreset);
bind();
changed(true);
// prefill the last 20 s so the page opens with history
t = HISTORY_S;
for (let r = 0; r <= HISTORY_S / FRAME_S; r++) {
  const tt = r * FRAME_S, [g1, g2] = tapsAt(tt);
  pushRow(g1, g2);
  const p = (g) => 10 * Math.log10(g[0] * g[0] + g[1] * g[1] + 1e-18);
  trace.push({ t: tt, mark: hAt(g1, g2, state.shift / 2), space: hAt(g1, g2, -state.shift / 2), p1: p(g1) - 3.01, p2: p(g2) - 3.01 });
}
lastRow = Math.floor(t / FRAME_S);
if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) state.run = 0;
syncControls();
drawAll();
new ResizeObserver(() => { drawScattering(); drawAll(); }).observe(document.querySelector("main"));
requestAnimationFrame(frame);
