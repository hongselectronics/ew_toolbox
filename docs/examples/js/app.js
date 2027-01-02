// The examples gallery: lists the scripts, shows one as cells with their saved output, and runs them in the lab's
// Pyodide worker on demand. Python loads on the first Run, so reading costs nothing.
const $ = (id) => document.getElementById(id);
const REPO = "hongselectronics/ew_toolbox";
let index = [], current = null, worker = null, starting = null, nextId = 1, busy = false;
const pending = new Map();
let ranUpTo = -1;                          // cells of the current script run in this Python session, in order

// ---------------------------------------------------------------- the worker
function call(op, args = {}, onProgress = null) {
  const id = nextId++;
  worker.postMessage({ id, op, ...args });
  return new Promise((resolve, reject) => pending.set(id, { resolve, reject, onProgress }));
}
function status(text, ok = false) { const s = $("status"); s.textContent = text; s.classList.toggle("ok", ok); }
function python() {
  if (starting) return starting;
  worker = new Worker(new URL("../../lab/js/worker.js", import.meta.url), { type: "module" });
  worker.onmessage = (e) => {
    const m = e.data, p = pending.get(m.id);
    if (!p) return;
    if (m.progress) { p.onProgress && p.onProgress(m.progress); return; }
    pending.delete(m.id);
    m.error ? p.reject(new Error(m.error)) : p.resolve(m.result);
  };
  const base = new URLSearchParams(location.search).get("pyodide");
  starting = call("init", { base }, (msg) => status(`${msg}…`)).then((r) => {
    status(`Python ${r.python} ready · EW Toolbox ${r.ew_toolbox}`, true);
    return r;
  });
  starting.catch((e) => { status(`Python could not start: ${e.message}`); starting = null; });
  return starting;
}

// ---------------------------------------------------------------- list
function listItem(e) {
  const n = e.name.slice(0, 2);
  const tags = (e.browser ? "" : '<span class="tag">Colab only</span>') + (e.slow ? '<span class="tag">slow</span>' : "");
  return `<li><a href="#${e.name}" data-name="${e.name}"><span class="n">${n}</span>${esc(e.title)}${tags}</a></li>`;
}
function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }
function renderList() {
  const q = $("filter").value.trim().toLowerCase();
  $("list").innerHTML = index.filter((e) => !q || (e.title + " " + e.about + " " + e.name).toLowerCase().includes(q)).map(listItem).join("");
  markCurrent();
}
function markCurrent() {
  for (const a of $("list").querySelectorAll("a")) a.toggleAttribute("aria-current", a.dataset.name === (current && current.name));
  for (const a of $("list").querySelectorAll("a[aria-current]")) a.setAttribute("aria-current", "page");
}

// ---------------------------------------------------------------- one script
function outputHtml(c, live) {
  let h = "";
  if (c.out && c.out.trim()) h += `<pre class="${c.ok === false ? "err" : ""}">${esc(c.out.trimEnd())}</pre>`;
  for (const f of c.figs || []) {
    h += live ? `<img src="data:image/png;base64,${f}" alt="figure">`
              : `<img src="img/${f}" alt="figure from ${esc(c.title)}" loading="lazy">`;
  }
  return h;
}
function sizeArea(t) { t.style.height = "auto"; t.style.height = `${t.scrollHeight + 4}px`; }
async function show(name) {
  const e = index.find((x) => x.name === name) || index[0];
  const d = await (await fetch(`data/${e.name}.json`)).json();
  current = d; ranUpTo = -1; markCurrent();
  document.title = `EW Toolbox · ${d.title}`;
  const colab = `https://colab.research.google.com/github/${REPO}/blob/main/docs/examples/notebooks/${d.name}.ipynb`;
  const raw = `https://raw.githubusercontent.com/${REPO}/main/examples/${d.file}`;
  let notes = "";
  if (!d.browser) notes += `<p class="note warn">This one does not run in a browser: it ${esc(d.why)}. Its saved output is below; run it in Colab or your own Python.</p>`;
  if (d.slow) notes += `<p class="note warn">A long one: about ${Math.round(e.seconds)} s in desktop Python, and longer here. Run its cells one at a time, or use Colab.</p>`;
  if (d.outputs_from) notes += `<p class="note">Outputs below were saved from desktop Python (EW Toolbox ${esc(d.outputs_from)}). Run a cell to run it here instead; earlier cells run first if they have not.</p>`;
  $("head").innerHTML = `<h1>${esc(d.title)}</h1>${d.about ? `<p class="about">${esc(d.about)}</p>` : ""}
    <div class="toolbar">
      <button class="go" id="runAll" ${d.browser ? "" : "disabled"}>Run all</button>
      <button class="plain" id="reset" ${d.browser ? "" : "disabled"}>Reset</button>
      <a class="plain" href="${colab}" target="_blank" rel="noopener">Open in Colab</a>
      <a class="plain" href="${raw}" download="${d.file}">Download ${esc(d.file)}</a>
      <a class="plain" href="https://github.com/${REPO}/blob/main/examples/${d.file}" target="_blank" rel="noopener">On GitHub</a>
    </div>${notes}`;
  $("cells").innerHTML = d.cells.map((c, i) => `
    <div class="cell" id="cell-${i}">
      ${c.title ? `<h3>${esc(c.title)}</h3>` : ""}
      <textarea spellcheck="false" aria-label="Code of cell ${i + 1}">${esc(c.code)}</textarea>
      <div class="bar2"><button class="go run" data-i="${i}" ${d.browser ? "" : "disabled"}>Run</button><span class="when"></span></div>
      <div class="out">${outputHtml(c, false)}${(c.out || (c.figs || []).length) ? '<p class="saved">saved output</p>' : ""}</div>
    </div>`).join("");
  $("cells").querySelectorAll("textarea").forEach((t) => {
    sizeArea(t);
    t.addEventListener("input", () => sizeArea(t));
    t.addEventListener("keydown", (ev) => {
      if (ev.key === "Tab" && !ev.shiftKey) { ev.preventDefault(); t.setRangeText("    ", t.selectionStart, t.selectionEnd, "end"); }
      if (ev.key === "Enter" && (ev.shiftKey || ev.ctrlKey || ev.metaKey)) { ev.preventDefault(); const i = Number(t.closest(".cell").id.slice(5)); runTo(i); }
    });
  });
  $("cells").querySelectorAll("button.run").forEach((b) => b.addEventListener("click", () => runTo(Number(b.dataset.i))));
  if ($("runAll")) $("runAll").addEventListener("click", () => runTo(d.cells.length - 1));
  if ($("reset")) $("reset").addEventListener("click", async () => { if (busy) return; if (worker) await call("reset"); ranUpTo = -1; status("Reset: variables cleared", true); });
  window.scrollTo(0, 0);
}

// run cell i, and the cells before it that have not run in this session
async function runTo(i) {
  if (busy || !current || !current.browser) return;
  busy = true;
  document.querySelectorAll("button.run, #runAll").forEach((b) => (b.disabled = true));
  try {
    await python();
    if (ranUpTo < 0) await call("reset");
    const from = Math.min(ranUpTo + 1, i);
    for (let k = from; k <= i; k++) {
      const el = $(`cell-${k}`), code = el.querySelector("textarea").value;
      el.querySelector(".when").textContent = "running…";
      status(`Running cell ${k + 1} of ${current.cells.length}…`);
      const t = performance.now();
      const r = await call("run", { code });
      const secs = ((performance.now() - t) / 1000).toFixed(1);
      el.querySelector(".out").innerHTML = outputHtml({ out: r.text, figs: r.images, ok: r.ok, title: "" }, true);
      el.classList.toggle("live", r.ok); el.classList.toggle("err", !r.ok);
      el.querySelector(".when").textContent = r.ok ? `ran here in ${secs} s` : `stopped with an error after ${secs} s`;
      ranUpTo = Math.max(ranUpTo, k);
      if (!r.ok) break;
    }
    status("Ready", true);
  } catch (e) {
    status(`Error: ${e.message}`);
  } finally {
    busy = false;
    document.querySelectorAll("button.run, #runAll").forEach((b) => (b.disabled = !current.browser));
  }
}

// ---------------------------------------------------------------- start
async function start() {
  index = await (await fetch("data/index.json")).json();
  $("filter").addEventListener("input", renderList);
  renderList();
  const go = () => show(decodeURIComponent(location.hash.slice(1)) || index[0].name);
  window.addEventListener("hashchange", go);
  await go();
}
start().catch((e) => status(`Could not load the examples: ${e.message}`));
