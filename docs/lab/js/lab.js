// The lab page: talks to the Pyodide worker, draws the spectrum and lets a band be dragged out of it.
const $ = (id) => document.getElementById(id);
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
const pending = new Map();
let nextId = 1, ready = false, spec = null, band = null, busy = false;

function call(op, args = {}, onProgress = null) {
  const id = nextId++;
  worker.postMessage({ id, op, ...args }, args.transfer || []);
  return new Promise((resolve, reject) => pending.set(id, { resolve, reject, onProgress }));
}
worker.onmessage = (e) => {
  const m = e.data, p = pending.get(m.id);
  if (!p) return;
  if (m.progress) { p.onProgress && p.onProgress(m.progress); return; }
  pending.delete(m.id);
  m.error ? p.reject(new Error(m.error)) : p.resolve(m.result);
};
worker.onerror = (e) => status(`The lab could not start: ${e.message || "the worker failed"}`, false);

function status(text, ok = false) { const s = $("status"); s.textContent = text; s.classList.toggle("ok", ok); }
function enable(on) {
  document.querySelectorAll(".go").forEach((b) => {
    if (b.dataset.act) b.disabled = !on || !spec; else b.disabled = !on;
  });
}

// ---------------------------------------------------------------- output
function show(el, r, title = "") {
  const box = document.createElement("div");
  if (title) { const c = document.createElement("div"); c.className = "cap"; c.textContent = title; box.appendChild(c); }
  if (r.text && r.text.trim()) {
    const pre = document.createElement("pre");
    pre.textContent = r.text.trimEnd();
    if (r.ok === false) pre.classList.add("err");
    box.appendChild(pre);
  }
  for (const im of [...(r.images || []), ...(r.figures || [])]) {
    const img = document.createElement("img");
    const png = typeof im === "string" ? im : im.png;
    img.src = `data:image/png;base64,${png}`;
    img.alt = typeof im === "string" ? "figure" : im.name;
    box.appendChild(img);
  }
  el.prepend(box);
}
async function guarded(fn, label) {
  if (busy) return;
  busy = true; enable(false); status(label);
  try { await fn(); status("Ready", true); }
  catch (e) { status(`Error: ${e.message}`); }
  finally { busy = false; enable(true); }
}

// ---------------------------------------------------------------- spectrum and band
function fit(cv) {
  const r = cv.getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio || 1, 2);
  cv.width = Math.round(r.width * dpr); cv.height = Math.round(r.height * dpr);
  return dpr;
}
const M = { l: 48, r: 12, t: 10, b: 26 };
function xOf(f, W, dpr) { return M.l * dpr + (f - spec.f[0]) / (spec.f[spec.f.length - 1] - spec.f[0]) * (W - (M.l + M.r) * dpr); }
function fOf(x, W, dpr) { return spec.f[0] + (x - M.l * dpr) / (W - (M.l + M.r) * dpr) * (spec.f[spec.f.length - 1] - spec.f[0]); }
function drawSpec() {
  const cv = $("spec"), dpr = fit(cv), x = cv.getContext("2d"), W = cv.width, H = cv.height;
  x.clearRect(0, 0, W, H);
  if (!spec) {
    x.fillStyle = "rgba(234,227,210,.38)"; x.font = `${13 * dpr}px "Barlow Semi Condensed", sans-serif`;
    x.fillText("Make a test signal or open a recording.", M.l * dpr, H / 2);
    return;
  }
  const lo = -60, yOf = (db) => M.t * dpr + (1 - (Math.max(lo, db) - lo) / -lo) * (H - (M.t + M.b) * dpr);
  if (band) {
    x.fillStyle = "rgba(255,197,58,.14)";
    const a = xOf(band.centre - band.width / 2, W, dpr), b = xOf(band.centre + band.width / 2, W, dpr);
    x.fillRect(a, M.t * dpr, b - a, H - (M.t + M.b) * dpr);
  }
  x.strokeStyle = "rgba(234,227,210,.12)"; x.lineWidth = dpr;
  x.fillStyle = "rgba(234,227,210,.66)"; x.font = `${11.5 * dpr}px "Barlow Semi Condensed", sans-serif`;
  for (const db of [0, -20, -40, -60]) {
    x.beginPath(); x.moveTo(M.l * dpr, yOf(db)); x.lineTo(W - M.r * dpr, yOf(db)); x.stroke();
    x.textAlign = "right"; x.fillText(`${db} dB`, (M.l - 5) * dpr, yOf(db) + 4 * dpr);
  }
  const span = spec.f[spec.f.length - 1] - spec.f[0], step = [100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000].find((s) => span / s <= 8) || 500000;
  x.textAlign = "center";
  for (let f = Math.ceil(spec.f[0] / step) * step; f <= spec.f[spec.f.length - 1]; f += step) {
    x.fillText(Math.abs(f) >= 1000 ? `${(f / 1000).toFixed(f % 1000 ? 1 : 0)} kHz` : `${f} Hz`, xOf(f, W, dpr), H - 7 * dpr);
  }
  x.strokeStyle = "#BDEFFF"; x.lineWidth = 1.3 * dpr; x.beginPath();
  spec.f.forEach((f, i) => { const X = xOf(f, W, dpr), Y = yOf(spec.db[i]); i ? x.lineTo(X, Y) : x.moveTo(X, Y); });
  x.stroke();
}
function setSpectrum(s) {
  spec = s; band = null;
  $("specTitle").textContent = `Spectrum: ${s.name}`;
  $("bandNote").textContent = `${(s.fs / 1000).toFixed(s.fs < 10000 ? 2 : 1)} kHz sample rate, ${s.seconds} s. Drag across it to pick one signal.`;
  $("whole").hidden = true;
  drawSpec(); enable(true);
}
function bindSpectrum() {
  const cv = $("spec");
  let start = null;
  const at = (e) => { const r = cv.getBoundingClientRect(), dpr = cv.width / r.width; return fOf((e.clientX - r.left) * dpr, cv.width, dpr); };
  cv.addEventListener("pointerdown", (e) => { if (!spec) return; start = at(e); cv.setPointerCapture(e.pointerId); });
  cv.addEventListener("pointermove", (e) => {
    if (start == null) return;
    const f = at(e); band = { centre: (start + f) / 2, width: Math.abs(f - start) }; drawSpec();
  });
  cv.addEventListener("pointerup", () => {
    if (start == null) return;
    start = null;
    if (!band || band.width < 20) { band = null; drawSpec(); return; }
    $("bandNote").textContent = `The tools will work on ${band.width.toFixed(0)} Hz centred at ${band.centre >= 0 ? "+" : ""}${band.centre.toFixed(0)} Hz.`;
    $("whole").hidden = false;
  });
  $("whole").addEventListener("click", () => { band = null; $("whole").hidden = true; drawSpec(); $("bandNote").textContent = "The tools work on the whole box."; });
  new ResizeObserver(drawSpec).observe(cv);
}

// ---------------------------------------------------------------- controls
const EXAMPLES = ["mode-id --list", "mode-id", "bit-reader", "hf-fading --no-curves", "cyclic-spectrum", "vdsl-check", "signal-id"];
const CODE = `from ew_toolbox.modclass import modes, identify
import matplotlib.pyplot as plt

r = modes.name(x, fs)
print(r.summary())

plt.figure(figsize=(8, 3))
plt.specgram(x, Fs=fs, NFFT=256, noverlap=192)
plt.title("The current signal")`;

function bind() {
  for (const [tab, pane, other, otherPane] of [["tabMake", "paneMake", "tabFile", "paneFile"], ["tabFile", "paneFile", "tabMake", "paneMake"]]) {
    $(tab).addEventListener("click", () => { $(tab).setAttribute("aria-selected", "true"); $(other).setAttribute("aria-selected", "false"); $(pane).hidden = false; $(otherPane).hidden = true; });
  }
  $("snr").addEventListener("input", () => { $("snrOut").value = `${$("snr").value} dB`; });
  $("make").addEventListener("click", () => guarded(async () => {
    setSpectrum(await call("make", { key: $("mode").value, snr: Number($("snr").value), channel: $("channel").value, seed: Math.floor(Math.random() * 1e6) }));
  }, "Making the signal…"));
  const openFiles = (files) => guarded(async () => {
    const list = [...files];
    const main = list.find((f) => /\.sigmf-meta$/i.test(f.name)) || list.find((f) => /\.wav$/i.test(f.name)) || list[0];
    if (!main) throw new Error("no file");
    const data = await Promise.all(list.map(async (f) => ({ name: f.name, data: await f.arrayBuffer() })));
    setSpectrum(await call("file", { files: data, open: main.name, transfer: data.map((d) => d.data) }));
  }, "Reading the file…");
  $("file").addEventListener("change", (e) => openFiles(e.target.files));
  const drop = $("drop");
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); openFiles(e.dataTransfer.files); });

  document.querySelectorAll("[data-act]").forEach((b) => b.addEventListener("click", () => guarded(async () => {
    const r = await call("analyse", { action: b.dataset.act, centre: band ? band.centre : null, width: band ? band.width : null });
    show($("out"), r, `${b.textContent}${band ? ` (${band.width.toFixed(0)} Hz at ${band.centre.toFixed(0)} Hz)` : ""}, ${spec.name}`);
  }, `${b.textContent}…`)));

  $("cmdForm").addEventListener("submit", (e) => { e.preventDefault(); runCommand($("cmd").value); });
  $("cmdEx").innerHTML = EXAMPLES.map((c) => `<button type="button">${c}</button>`).join("");
  $("cmdEx").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) { $("cmd").value = b.textContent; runCommand(b.textContent); } });
  $("code").value = CODE;
  $("runCode").addEventListener("click", () => guarded(async () => {
    show($("codeOut"), await call("run", { code: $("code").value }));
  }, "Running…"));
}
function argvOf(line) {
  const out = []; let cur = "", q = null;
  for (const ch of line.trim().replace(/^ew-toolbox\s+/, "")) {
    if (q) { if (ch === q) q = null; else cur += ch; }
    else if (ch === '"' || ch === "'") q = ch;
    else if (/\s/.test(ch)) { if (cur) { out.push(cur); cur = ""; } }
    else if (ch === "#") break;
    else cur += ch;
  }
  if (cur) out.push(cur);
  return out;
}
function runCommand(line) {
  const argv = argvOf(line);
  if (!argv.length) return;
  guarded(async () => { show($("cmdOut"), await call("command", { argv }), `ew-toolbox ${argv.join(" ")}`); }, `ew-toolbox ${argv[0]}…`);
}

// ---------------------------------------------------------------- start
async function start() {
  bind(); bindSpectrum(); drawSpec(); enable(false);
  const base = new URLSearchParams(location.search).get("pyodide");
  try {
    const r = await call("init", { base }, (msg) => status(`${msg}…`));
    $("mode").innerHTML = r.modes.map((m) => `<option value="${m.key}">${m.name}</option>`).join("");
    $("mode").value = "sitor-b";
    $("versions").textContent = `EW Toolbox ${r.ew_toolbox} · Python ${r.python} · NumPy ${r.numpy} · ` +
      (r.matplotlib ? `Matplotlib ${r.matplotlib}` : "figures unavailable (Matplotlib did not load)");
    ready = true; status("Ready", true); enable(true);
    const h = new URLSearchParams(location.hash.slice(1));
    if (h.has("cmd")) { $("cmd").value = h.get("cmd"); runCommand(h.get("cmd")); }
    if (h.has("code")) $("code").value = h.get("code");
  } catch (e) {
    status(`The lab could not start: ${e.message}`);
  }
}
start();
