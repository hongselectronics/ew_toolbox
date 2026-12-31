import { arrayRcs, braggAngles, dbsm, radarRangeM } from "./model.js";

const FREQ = 10e9, ROWS = 32, HORIZON_KM = 39.0;     // ship's radar 25 m up, array 20 m up, 4/3 earth
const THETA = Array.from({ length: 1801 }, (_, i) => -90 + i * 0.1);
const COLOURS = { total: "#EAE3D2", structural: "rgba(234,227,210,.42)", reflection: "#BDEFFF", phased: "#FF3D9E", bragg: "#FFC53A" };
const NAMES = { total: "Total", structural: "Face (plate)", reflection: "Reflection term", phased: "Phased term" };

const BASE = { scan: 30, d: 0.5, n: 32, tilt: 0, gConst: 0.2, gPhased: 0.3, bits: null, t: 1, structural: 1, taylor: 0 };
const PRESETS = [
  { name: "Beam at 30°", set: {}, story: "The face reflects like a mirror, straight back at 0°, and so does the reflection term. The phased term follows the beam to 30°. Half a wavelength apart, it also comes back at −30°: a Bragg lobe, as strong as the beam's own echo." },
  { name: "Wide spacing", set: { d: 0.8 }, story: "Cells 0.8 wavelength apart. Both antenna-mode terms now have Bragg lobes (the ticks along the top), at half the spacing a beam's grating lobes would need. The face has none: a continuous plate fills every cell." },
  { name: "Steer past 30°", set: { scan: 45, structural: 0, gConst: 0 }, story: "Face hidden, phased term alone. Steered past 30°, the Bragg lobe on the other side comes back stronger than the echo at the beam, because it lies nearer the elements' own broadside." },
  { name: "3-bit phase shifters", set: { scan: 20, structural: 0, gConst: 0, bits: 3 }, story: "The echo passes each phase shifter twice, so quantization errors count double. Three bits raise the echo's worst lobe away from the beam from about −20 dB to −8 dB. Try 6 bits." },
  { name: "Non-reciprocal", set: { t: -1 }, story: "Ferrite phase shifters add phase one way and take it off the other. The two passes cancel, and the phased term stops following the beam: it joins the reflection term at 0°." },
  { name: "Oblique, treated", set: { scan: 0, tilt: 20, structural: 0, taylor: 1 }, story: "Tilted 20° back, the mirror echo goes off to 20° and a radar on the platform's normal sees only sidelobes. With the face hidden and Taylor weights it detects the array at about 5 km instead of the horizon." },
];

const state = { ...BASE };
const $ = (id) => document.getElementById(id);
const plot = $("plot"), geo = $("geo"), tip = $("tip");
let last = null, hover = null, activePreset = 0;

// ---------------------------------------------------------------- state <-> URL
function readHash() {
  const h = new URLSearchParams(location.hash.slice(1));
  for (const k of Object.keys(BASE)) {
    if (!h.has(k)) continue;
    const v = h.get(k);
    state[k] = k === "bits" ? (v === "" ? null : Number(v)) : Number(v);
  }
  if (h.has("p")) activePreset = Number(h.get("p"));
  else if ([...h.keys()].length) activePreset = -1;
}
function writeHash() {
  const h = new URLSearchParams();
  for (const k of Object.keys(BASE)) h.set(k, state[k] == null ? "" : String(state[k]));
  if (activePreset >= 0) h.set("p", activePreset);
  history.replaceState(null, "", "#" + h.toString());
}

// ---------------------------------------------------------------- controls
const SLIDERS = {
  scan: (v) => `${v}°`, d: (v) => `${Number(v).toFixed(2)} λ`, n: (v) => `${v}`, tilt: (v) => `${v}°`,
  gConst: (v) => Number(v).toFixed(2), gPhased: (v) => Number(v).toFixed(2),
};
function bindControls() {
  for (const [id, fmt] of Object.entries(SLIDERS)) {
    const el = $(id), out = el.nextElementSibling;
    el.addEventListener("input", () => { state[id] = Number(el.value); out.value = fmt(el.value); activePreset = -1; update(); });
  }
  for (const id of ["bits", "t", "structural", "taylor"]) {
    $(id).addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b) return;
      state[id] = id === "bits" ? (b.dataset.v === "" ? null : Number(b.dataset.v)) : Number(b.dataset.v);
      activePreset = -1; update();
    });
  }
  const pg = $("presets");
  PRESETS.forEach((p, i) => {
    const b = document.createElement("button");
    b.textContent = p.name;
    b.addEventListener("click", () => { Object.assign(state, BASE, p.set); activePreset = i; update(); });
    pg.appendChild(b);
  });
}
function syncControls() {
  for (const [id, fmt] of Object.entries(SLIDERS)) { const el = $(id); el.value = state[id]; el.nextElementSibling.value = fmt(state[id]); }
  for (const id of ["bits", "t", "structural", "taylor"]) {
    for (const b of $(id).querySelectorAll("button")) {
      const v = id === "bits" ? (b.dataset.v === "" ? null : Number(b.dataset.v)) : Number(b.dataset.v);
      b.setAttribute("aria-pressed", String(v === state[id]));
    }
  }
  [...$("presets").children].forEach((b, i) => b.setAttribute("aria-pressed", String(i === activePreset)));
  $("story").textContent = activePreset >= 0 ? PRESETS[activePreset].story
    : "Your own settings. Pick a preset above to start from one of the cases in the guide.";
}

// ---------------------------------------------------------------- model
function compute() {
  const r = arrayRcs(THETA, { ...state, m: ROWS, freq: FREQ });
  const db = {};
  for (const k of ["total", "structural", "reflection", "phased"]) db[k] = r[k].map(dbsm);
  const bp = braggAngles(state.d, state.scan).map((a) => a + state.tilt).filter((a) => Math.abs(a) <= 90);
  const br = braggAngles(state.d, 0).map((a) => a + state.tilt).filter((a) => Math.abs(a) <= 90);
  return { r, db, braggPhased: bp, braggRefl: br };
}

// ---------------------------------------------------------------- drawing
function fit(canvas) {
  const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function plotFrame(w, h, top) {
  const L = 56, R = 16, T = 22, B = 34;
  const x = (a) => L + ((a + 90) / 180) * (w - L - R);
  const y = (v) => T + ((top - v) / 70) * (h - T - B);
  return { L, R, T, B, x, y, top, bottom: top - 70 };
}

function drawPlot() {
  const { ctx, w, h } = fit(plot);
  const top = Math.ceil((Math.max(...last.db.total) + 4) / 10) * 10;
  const f = plotFrame(w, h, top);
  ctx.clearRect(0, 0, w, h);
  ctx.font = "12px 'Barlow Semi Condensed', sans-serif";
  ctx.strokeStyle = "rgba(234,227,210,.08)"; ctx.fillStyle = "rgba(234,227,210,.45)"; ctx.lineWidth = 1;
  for (let v = f.bottom; v <= top; v += 10) {
    ctx.beginPath(); ctx.moveTo(f.L, f.y(v)); ctx.lineTo(w - f.R, f.y(v)); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(`${v}`, f.L - 6, f.y(v) + 4);
  }
  for (let a = -90; a <= 90; a += w < 640 ? 30 : 15) {
    ctx.beginPath(); ctx.moveTo(f.x(a), f.T); ctx.lineTo(f.x(a), h - f.B); ctx.stroke();
    ctx.textAlign = "center"; ctx.fillText(`${a}°`, f.x(a), h - f.B + 16);
  }
  ctx.save(); ctx.translate(14, (f.T + h - f.B) / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center";
  ctx.fillText("RCS, dBsm", 0, 0); ctx.restore();
  ctx.textAlign = "right"; ctx.fillText("radar angle from the platform's normal", w - f.R, h - 4);
  // beam direction
  const beam = state.scan + state.tilt;
  if (Math.abs(beam) <= 90) {
    ctx.setLineDash([4, 4]); ctx.strokeStyle = "rgba(255,61,158,.45)";
    ctx.beginPath(); ctx.moveTo(f.x(beam), f.T); ctx.lineTo(f.x(beam), h - f.B); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = "rgba(255,61,158,.8)"; ctx.textAlign = "left"; ctx.fillText("beam", f.x(beam) + 4, f.T + 12);
  }
  // curves
  ctx.save(); ctx.beginPath(); ctx.rect(f.L, f.T, w - f.L - f.R, h - f.T - f.B); ctx.clip();
  for (const k of ["structural", "reflection", "phased", "total"]) {
    const d = last.db[k];
    if (Math.max(...d) < f.bottom) continue;
    ctx.strokeStyle = COLOURS[k]; ctx.lineWidth = k === "total" ? 1.6 : 1.1; ctx.beginPath();
    for (let i = 0; i < THETA.length; i++) {
      const yy = f.y(Math.max(d[i], f.bottom - 5));
      i ? ctx.lineTo(f.x(THETA[i]), yy) : ctx.moveTo(f.x(THETA[i]), yy);
    }
    ctx.stroke();
  }
  ctx.restore();
  // Bragg ticks along the top
  const tick = (a, col, row) => {
    ctx.fillStyle = col; const xx = f.x(a), yy = f.T - 4 - row * 9;
    ctx.beginPath(); ctx.moveTo(xx, yy); ctx.lineTo(xx - 4, yy - 7); ctx.lineTo(xx + 4, yy - 7); ctx.closePath(); ctx.fill();
  };
  if (state.gConst > 0) last.braggRefl.forEach((a) => tick(a, COLOURS.reflection, 1));
  if (state.gPhased > 0) last.braggPhased.forEach((a) => tick(a, COLOURS.phased, 0));
  // hover
  if (hover != null) {
    const xx = f.x(hover);
    ctx.strokeStyle = "rgba(189,239,255,.6)"; ctx.beginPath(); ctx.moveTo(xx, f.T); ctx.lineTo(xx, h - f.B); ctx.stroke();
    const i = Math.round((hover + 90) / 0.1);
    for (const k of ["structural", "reflection", "phased", "total"]) {
      const v = last.db[k][i]; if (v < f.bottom) continue;
      ctx.fillStyle = COLOURS[k]; ctx.beginPath(); ctx.arc(xx, f.y(v), k === "total" ? 3.5 : 2.5, 0, 2 * Math.PI); ctx.fill();
    }
  }
  plot._frame = f;
}

function drawGeo() {
  const { ctx, w, h } = fit(geo);
  ctx.clearRect(0, 0, w, h);
  const cx = w / 2, cy = h - 30, R = Math.min(w / 2 - 30, h - 62);
  const rad = (a) => (a * Math.PI) / 180;
  const dir = (a, r) => [cx + r * Math.sin(rad(a)), cy - r * Math.cos(rad(a))];
  ctx.font = "12px 'Barlow Semi Condensed', sans-serif";
  // range rings for the polar echo: 0, -20, -40 dB below the peak
  ctx.strokeStyle = "rgba(234,227,210,.08)";
  for (const frac of [1, 2 / 3, 1 / 3]) { ctx.beginPath(); ctx.arc(cx, cy, R * frac, Math.PI, 2 * Math.PI); ctx.stroke(); }
  ctx.fillStyle = "rgba(234,227,210,.4)"; ctx.textAlign = "left";
  ctx.textAlign = "right";
  ctx.fillText("peak", cx - 4, cy - R + 12); ctx.fillText("−20 dB", cx - 4, cy - (2 * R) / 3 + 12); ctx.fillText("−40 dB", cx - 4, cy - R / 3 + 12);
  // platform normal
  ctx.setLineDash([2, 4]); ctx.strokeStyle = "rgba(234,227,210,.35)";
  ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx, cy - R - 6); ctx.stroke(); ctx.setLineDash([]);
  // Bragg directions of the phased term
  if (state.gPhased > 0) {
    ctx.strokeStyle = "rgba(255,197,58,.35)";
    for (const a of last.braggPhased) { const [x2, y2] = dir(a, R); ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(x2, y2); ctx.stroke(); }
  }
  // polar echo (total), 60 dB span
  const pk = Math.max(...last.db.total);
  ctx.strokeStyle = "rgba(234,227,210,.75)"; ctx.lineWidth = 0.9; ctx.beginPath();
  THETA.forEach((a, i) => {
    const r = R * Math.max(0, (last.db.total[i] - pk + 60) / 60);
    const [x2, y2] = dir(a, r); i ? ctx.lineTo(x2, y2) : ctx.moveTo(x2, y2);
  });
  ctx.stroke();
  // beam
  const beam = state.scan + state.tilt;
  ctx.strokeStyle = COLOURS.phased; ctx.lineWidth = 2;
  const [bx, by] = dir(beam, R * 0.55);
  ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(bx, by); ctx.stroke();
  ctx.fillStyle = COLOURS.phased; ctx.textAlign = "center"; ctx.fillText("beam", ...dir(beam, R * 0.55 + 12));
  // the face, tilted, with its elements
  const half = Math.min(110, R * 0.45) * (0.5 + state.n / 128);
  const ux = Math.cos(rad(state.tilt)), uy = Math.sin(rad(state.tilt));
  ctx.strokeStyle = "rgba(234,227,210,.85)"; ctx.lineWidth = 3;
  ctx.beginPath(); ctx.moveTo(cx - half * ux, cy - half * uy); ctx.lineTo(cx + half * ux, cy + half * uy); ctx.stroke();
  ctx.fillStyle = COLOURS.reflection;
  for (let k = 0; k < state.n; k++) {
    const s = -half + ((k + 0.5) / state.n) * 2 * half;
    ctx.fillRect(cx + s * ux - 1, cy + s * uy - 1, 2, 2);
  }
  // the radar at the hovered angle
  if (hover != null) {
    ctx.setLineDash([5, 4]); ctx.strokeStyle = COLOURS.reflection; ctx.lineWidth = 1.2;
    const [hx, hy] = dir(hover, R + 8);
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(hx, hy); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = COLOURS.reflection; ctx.fillText("radar", ...dir(hover, R + 20));
  }
  ctx.fillStyle = "rgba(234,227,210,.45)"; ctx.textAlign = "left";
  ctx.fillText("Top view: the echo against direction, the face tilted, its beam, and Bragg directions", 10, 16);
}

function drawReadout() {
  const tb = $("peaks").querySelector("tbody");
  tb.innerHTML = "";
  for (const k of ["total", "structural", "reflection", "phased"]) {
    const d = last.db[k];
    let i = 0; for (let j = 1; j < d.length; j++) if (d[j] > d[i]) i = j;
    const off = d[i] < -100;
    const tr = document.createElement("tr");
    tr.innerHTML = `<td><span class="sw" style="background:${COLOURS[k]}"></span>${NAMES[k]}</td>` +
      `<td class="num">${off ? "off" : d[i].toFixed(1) + " dBsm"}</td><td class="num">${off ? "" : (THETA[i] >= 0 ? "+" : "") + THETA[i].toFixed(1) + "°"}</td>`;
    tb.appendChild(tr);
  }
  const i0 = 900, s0 = last.r.total[i0], r0 = radarRangeM(s0, FREQ) / 1e3;
  let worst = 0;
  for (let i = 850; i <= 950; i++) worst = Math.max(worst, last.r.total[i]);
  const rw = radarRangeM(worst, FREQ) / 1e3;
  const lim = (km) => (km > HORIZON_KM ? `beyond the ${HORIZON_KM.toFixed(0)} km horizon` : `${Math.round((100 * km) / HORIZON_KM)} % of the horizon`);
  $("normal").innerHTML =
    `<dt>RCS</dt><dd><b>${dbsm(s0).toFixed(1)}</b> dBsm</dd>` +
    `<dt>Detected at</dt><dd><b>${r0.toFixed(1)}</b> km</dd>` +
    `<dt></dt><dd>${lim(r0)}</dd>` +
    `<dt>Worst within ±5°</dt><dd>${rw.toFixed(1)} km</dd>`;
}

function showTip(e) {
  const f = plot._frame, rect = plot.getBoundingClientRect(), px = e.clientX - rect.left;
  const a = ((px - f.L) / (rect.width - f.L - f.R)) * 180 - 90;
  if (a < -90 || a > 90) { hideTip(); return; }
  hover = Math.round(a * 10) / 10;
  const i = Math.round((hover + 90) / 0.1);
  const row = (k) => `<span class="k" style="color:${COLOURS[k]}">${NAMES[k]}</span>${last.db[k][i] < -100 ? "off" : last.db[k][i].toFixed(1) + " dBsm"}`;
  tip.innerHTML = `<b>${hover.toFixed(1)}°</b><br>${["total", "structural", "reflection", "phased"].map(row).join("<br>")}` +
    `<br><span class="k">Detected at</span>${(radarRangeM(last.r.total[i], FREQ) / 1e3).toFixed(1)} km`;
  tip.hidden = false;
  const tx = px + 14 + 190 > rect.width ? px - 200 : px + 14;
  tip.style.left = `${tx}px`; tip.style.top = `${Math.max(8, e.clientY - rect.top - 60)}px`;
  drawPlot(); drawGeo();
}
function hideTip() { hover = null; tip.hidden = true; drawPlot(); drawGeo(); }

function update() {
  syncControls(); writeHash();
  last = compute();
  drawPlot(); drawGeo(); drawReadout();
}

readHash();
if (activePreset >= 0 && !location.hash.includes("scan=")) Object.assign(state, BASE, PRESETS[activePreset].set);
bindControls();
plot.addEventListener("pointermove", showTip);
plot.addEventListener("pointerleave", hideTip);
new ResizeObserver(() => { if (last) { drawPlot(); drawGeo(); } }).observe(document.body);
update();
