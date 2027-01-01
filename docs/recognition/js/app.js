// The recognition page: reads data.json (tools/build_recognition.py) and draws a heatmap by mode and SNR, a
// confusion matrix, and a reliability diagram. Everything is counted here from the raw rows.

const $ = (id) => document.getElementById(id);
const CH_NAMES = { all: "All four", awgn: "White noise", good: "Good", moderate: "Moderate", poor: "Poor" };
const state = { channel: "all", metric: "right", minSnr: 0, cal: "raw" };
let D = null;

function readHash() {
  const h = new URLSearchParams(location.hash.slice(1));
  for (const k of Object.keys(state)) if (h.has(k)) state[k] = k === "minSnr" ? Number(h.get(k)) : h.get(k);
}
function writeHash() { window.history.replaceState(null, "", "#" + new URLSearchParams(Object.entries(state))); }

function rowsFor(channel) {
  const ci = D.channels.indexOf(channel);
  return channel === "all" ? D.rows : D.rows.filter((r) => r[2] === ci);
}

// ice ramp for shares, magenta for wrong names
function shade(share, metric) {
  if (share == null) return "transparent";
  if (metric === "wrong") return `rgba(255,61,158,${(0.08 + 0.9 * Math.min(1, share * 3)).toFixed(3)})`;
  if (metric === "unknown") return `rgba(234,227,210,${(0.05 + 0.5 * share).toFixed(3)})`;
  const stops = [[11, 31, 63], [27, 79, 124], [110, 170, 200], [189, 239, 255]];
  const x = Math.max(0, Math.min(1, share)) * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(x)), f = x - i;
  const c = stops[i].map((v, j) => Math.round(v + (stops[i + 1][j] - v) * f));
  return `rgb(${c})`;
}
function ink(share, metric) {
  if (metric === "wrong" || metric === "unknown") return "var(--bone)";
  return share > 0.62 ? "#06122A" : "var(--bone)";
}

// ---------------------------------------------------------------- heatmap
function heat() {
  const rows = rowsFor(state.channel), nS = D.snrs.length;
  const cells = D.modes.map(() => D.snrs.map(() => ({ n: 0, right: 0, proved: 0, wrong: 0, unknown: 0 })));
  for (const [m, s, , , named, st] of rows) {
    const c = cells[m][s];
    c.n++;
    if (named === m) { c.right++; if (st === 2) c.proved++; }
    else if (named < 0) c.unknown++;
    else c.wrong++;
  }
  let html = `<thead><tr><th class="mode">Mode</th>${D.snrs.map((s) => `<th>${s} dB</th>`).join("")}</tr></thead><tbody>`;
  D.modes.forEach((md, mi) => {
    html += `<tr><th class="mode">${md.name}${md.proof ? "" : '<span class="tag">no proof test</span>'}</th>`;
    for (let si = 0; si < nS; si++) {
      const c = cells[mi][si], share = c.n ? c[state.metric] / c.n : null;
      const t = `${md.name} at ${D.snrs[si]} dB, ${CH_NAMES[state.channel].toLowerCase()}: ${c.right} of ${c.n} right (${c.proved} proved), ${c.wrong} named wrongly, ${c.unknown} unknown`;
      html += `<td style="background:${shade(share, state.metric)};color:${ink(share, state.metric)}" data-tip="${t}">${c.n ? Math.round(100 * share) : ""}</td>`;
    }
    html += "</tr>";
  });
  $("heat").innerHTML = html + "</tbody>";
  const what = { right: "named right", proved: "named and proved", wrong: "given a wrong name", unknown: "left unknown" }[state.metric];
  $("heatNote").textContent = `Per cent of the ${D.trials} test signals in each cell ${what}. Hover a cell for the counts.`;
}

// ---------------------------------------------------------------- confusion matrix
function confusion() {
  const si0 = D.snrs.findIndex((s) => s >= state.minSnr);
  const rows = rowsFor(state.channel).filter((r) => r[1] >= si0);
  const n = D.modes.length, M = Array.from({ length: n }, () => new Array(n + 1).fill(0));
  for (const [m, , , , named] of rows) M[m][named < 0 ? n : named]++;
  const short = (md) => md.name.replace(/\s*\(.*\)/, "");
  let html = `<thead><tr><th></th>${D.modes.map((md) => `<th>${short(md)}</th>`).join("")}<th>Unknown</th></tr></thead><tbody>`;
  M.forEach((row, mi) => {
    const tot = row.reduce((a, b) => a + b, 0);
    html += `<tr><th class="mode">${short(D.modes[mi])}</th>`;
    row.forEach((v, j) => {
      const share = tot ? v / tot : 0, diag = j === mi, unk = j === n;
      let bg = "transparent", col = "var(--bone-3)";
      if (v) {
        if (diag) { bg = shade(share, "right"); col = ink(share, "right"); }
        else if (unk) { bg = shade(share, "unknown"); col = "var(--bone)"; }
        else { bg = shade(share, "wrong"); col = "var(--bone)"; }
      }
      const name = unk ? "unknown" : D.modes[j].name;
      html += `<td class="${diag ? "diag" : ""}" style="background:${bg};color:${col}" data-tip="${D.modes[mi].name} named ${name}: ${v} of ${tot}">${v || ""}</td>`;
    });
    html += "</tr>";
  });
  $("conf").innerHTML = html + "</tbody>";
  $("minSnrOut").value = `${state.minSnr} dB up`;
}

// ---------------------------------------------------------------- reliability diagram
function chance(table, st, conf) {
  if (st === 2) return table.proved;
  return conf >= D.calibration.weak_below ? table.probable : table.probable_weak;
}
function reliability() {
  const named = rowsFor(state.channel).filter((r) => r[4] >= 0);
  const table = D.calibration.table;
  const conf = named.map((r) => state.cal === "raw" ? r[6] : chance(table, r[5], r[6]));
  const right = named.map((r) => (r[4] === r[0] ? 1 : 0));
  const bins = Array.from({ length: 10 }, () => ({ n: 0, c: 0, r: 0 }));
  conf.forEach((c, i) => { const b = bins[Math.min(9, Math.floor(c * 10))]; b.n++; b.c += c; b.r += right[i]; });
  const total = named.length;
  let ece = 0;
  for (const b of bins) if (b.n) ece += (b.n / total) * Math.abs(b.c / b.n - b.r / b.n);

  const S = 360, L = 44, R = 12, T = 14, B = 40, W = S - L - R, H = S - T - B;
  const X = (v) => L + v * W, Y = (v) => T + (1 - v) * H;
  const maxN = Math.max(...bins.map((b) => b.n), 1);
  let svg = "";
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    svg += `<line x1="${X(0)}" x2="${X(1)}" y1="${Y(v)}" y2="${Y(v)}" stroke="rgba(234,227,210,.12)"/>`;
    svg += `<text x="${L - 6}" y="${Y(v) + 4}" text-anchor="end">${v * 100}%</text>`;
    svg += `<text x="${X(v)}" y="${S - B + 16}" text-anchor="middle">${v * 100}%</text>`;
  }
  svg += `<line x1="${X(0)}" y1="${Y(0)}" x2="${X(1)}" y2="${Y(1)}" stroke="rgba(234,227,210,.45)" stroke-dasharray="4 4"/>`;
  bins.forEach((b, i) => {                                           // how many answers fell in each bin
    const h = 0.18 * H * (b.n / maxN);
    svg += `<rect x="${X(i / 10) + 2}" y="${Y(0) - h}" width="${W / 10 - 4}" height="${h}" fill="rgba(27,79,124,.55)"><title>${b.n} answers at ${i * 10} to ${i * 10 + 10} %</title></rect>`;
  });
  bins.forEach((b) => {
    if (!b.n) return;
    const cx = X(b.c / b.n), cy = Y(b.r / b.n), r = 3 + 7 * Math.sqrt(b.n / maxN);
    svg += `<line x1="${cx}" y1="${cy}" x2="${cx}" y2="${Y(b.c / b.n)}" stroke="#FF3D9E" stroke-width="1.5"/>`;
    svg += `<circle cx="${cx}" cy="${cy}" r="${r.toFixed(1)}" fill="#BDEFFF" stroke="#06122A" stroke-width="2"><title>${b.n} answers given at ${(100 * b.c / b.n).toFixed(0)} %: ${(100 * b.r / b.n).toFixed(0)} % right</title></circle>`;
  });
  svg += `<text x="${X(0.5)}" y="${S - 6}" text-anchor="middle">confidence given</text>`;
  svg += `<text transform="translate(12 ${Y(0.5)}) rotate(-90)" text-anchor="middle">share right</text>`;
  $("rel").innerHTML = svg;

  const ho = D.calibration.held_out;
  $("calFacts").innerHTML = [
    ["Named answers here", total.toLocaleString()],
    ["Calibration error here", `<b>${(100 * ece).toFixed(1)}</b> points`],
    ["Held out, as said", `${(100 * ho.raw.ece).toFixed(1)} points`],
    ["Held out, corrected", `${(100 * ho.calibrated.ece).toFixed(1)} points`],
  ].map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
  const t = D.calibration.table;
  $("calNote").textContent = state.cal === "raw"
    ? `Proved names sit near the diagonal. Probable names are said at 75 % but were right far more often; the few weaker ones (under ${Math.round(100 * D.calibration.weak_below)} %) far less. Magenta lines run from each point to where it should be.`
    : `The correction, fitted on the even trials and scored on the odd ones: proved ${Math.round(100 * t.proved)} %, probable ${Math.round(100 * t.probable)} %, weak probable ${Math.round(100 * t.probable_weak)} %. The namer reports it as "names like this were right ... of the time in tests".`;
}

function totals() {
  const rows = rowsFor(state.channel);
  let right = 0, proved = 0, wrong = 0, unknown = 0;
  for (const [m, , , , named, st] of rows) {
    if (named === m) { right++; if (st === 2) proved++; } else if (named < 0) unknown++; else wrong++;
  }
  const pct = (v) => `${(100 * v / rows.length).toFixed(1)} %`;
  $("totals").innerHTML = [
    ["Test signals", rows.length.toLocaleString()], ["Named right", pct(right)], ["of them proved", pct(proved)],
    ["Named wrongly", `<b>${pct(wrong)}</b>`], ["Unknown", pct(unknown)],
  ].map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
  $("lede").textContent = `${D.rows.length.toLocaleString()} test signals given to the HF mode namer: what it got right, what it named wrongly, and whether its confidence can be believed.`;
}

function render() {
  for (const id of ["channel", "metric", "calView"]) {
    const key = id === "calView" ? "cal" : id;
    for (const b of $(id).querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset.v === state[key]));
  }
  $("minSnr").value = state.minSnr;
  heat(); confusion(); reliability(); totals(); writeHash();
}

function bind() {
  $("channel").innerHTML = ["all", ...D.channels].map((c) => `<button data-v="${c}">${CH_NAMES[c]}</button>`).join("");
  for (const id of ["channel", "metric", "calView"]) {
    $(id).addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b) return;
      state[id === "calView" ? "cal" : id] = b.dataset.v; render();
    });
  }
  $("minSnr").addEventListener("input", (e) => { state.minSnr = Number(e.target.value); render(); });
  const tip = document.createElement("div"); tip.className = "tipc"; tip.hidden = true; document.body.appendChild(tip);
  document.addEventListener("mousemove", (e) => {
    const c = e.target.closest("[data-tip]");
    if (!c) { tip.hidden = true; return; }
    tip.textContent = c.dataset.tip; tip.hidden = false;
    const x = Math.min(window.innerWidth - tip.offsetWidth - 8, e.clientX + 14);
    tip.style.left = `${x}px`; tip.style.top = `${e.clientY + 14}px`;
  });
}

readHash();
fetch("data.json").then((r) => r.json()).then((d) => { D = d; bind(); render(); })
  .catch((e) => { $("lede").textContent = `Could not load the data: ${e}`; });
