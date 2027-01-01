// The docs site: renders the guides in docs/*.md in the browser, searches them and the API reference.
// Routes: #page, #page:heading-anchor, #api, #api:module, #api:module:member. site.json and api.json come from
// tools/build_docs_site.py.
import { marked } from "./vendor/marked.esm.js";
import DOMPurify from "./vendor/purify.es.mjs";
import MiniSearch from "./vendor/minisearch.js";

const REPO = "https://github.com/hongselectronics/ew_toolbox";
const BLOB = `${REPO}/blob/main/`, TREE = `${REPO}/tree/main/`, RAW = "https://raw.githubusercontent.com/hongselectronics/ew_toolbox/main/";
const MERMAID = "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";
const $ = (id) => document.getElementById(id);
const esc = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

let NAV = [], TITLES = {}, API = null, index = null, indexing = null;
const mdCache = new Map();

// ---------------------------------------------------------------- GitHub-style heading anchors
function slugger() {
  const seen = new Map();
  return (text) => {
    let s = text.toLowerCase().trim().replace(/<[^>]+>/g, "").replace(/[^\p{L}\p{N}\s_-]/gu, "").replace(/\s/g, "-");
    const n = seen.get(s) || 0;
    seen.set(s, n + 1);
    return n ? `${s}-${n}` : s;
  };
}
const plain = (html) => html.replace(/<[^>]+>/g, "").replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">")
  .replace(/&quot;/g, '"').replace(/&#39;/g, "'");

// ---------------------------------------------------------------- links and images inside a guide
function normalise(path) {              // a path relative to docs/, '..' resolved against the repo root
  const out = [];
  for (const part of ("docs/" + path).split("/")) {
    if (part === "..") out.pop(); else if (part !== "." && part !== "") out.push(part);
  }
  return out.join("/");
}
function linkTarget(href, page) {
  if (!href) return href;
  if (/^[a-z]+:/i.test(href)) return href;
  if (href.startsWith("#")) return `#${page}:${href.slice(1)}`;
  const [path, frag] = href.split("#");
  const full = normalise(path.replace(/^docs\//, ""));
  const m = full.match(/^docs\/([A-Za-z0-9_]+)\.md$/);
  if (m && TITLES[m[1]]) return `#${m[1]}${frag ? ":" + frag : ""}`;
  if (full.startsWith("docs/") && !/\.(md|py|csv|json|txt)$/.test(full) && /\.[a-z0-9]+$/i.test(full)) return "../" + full.slice(5);
  return (path.endsWith("/") || !/\.[a-z0-9]+$/i.test(full) ? TREE : BLOB) + full + (frag ? "#" + frag : "");
}
function imageSrc(src) {
  if (/^[a-z]+:/i.test(src)) return src;
  const full = normalise(src);
  return full.startsWith("docs/") ? "../" + full.slice(5) : RAW + full;
}

function render(md, page) {
  const slug = slugger(), toc = [];
  const renderer = {
    heading(text, level) {
      const id = slug(plain(text));
      if (level === 2 || level === 3) toc.push({ id, text: plain(text), level });
      const a = level > 1 ? `<a class="anchor" href="#${page}:${id}" aria-label="Link to this section">#</a>` : "";
      return `<h${level} id="${id}">${text}${a}</h${level}>\n`;
    },
    link(href, title, text) {
      const t = linkTarget(href, page), ext = /^https?:/.test(t) && !t.startsWith(location.origin);
      return `<a href="${esc(t)}"${title ? ` title="${esc(title)}"` : ""}${ext ? ' rel="noopener"' : ""}>${text}</a>`;
    },
    image(href, title, text) {
      return `<img src="${esc(imageSrc(href))}" alt="${esc(text || "")}" loading="lazy"${title ? ` title="${esc(title)}"` : ""}>`;
    },
    code(code, lang) {
      if ((lang || "").trim() === "mermaid") return `<pre class="mermaid">${esc(code)}</pre>`;
      return `<pre><code${lang ? ` class="language-${esc(lang)}"` : ""}>${esc(code)}</code></pre>${runLinks(code, lang)}`;
    },
  };
  marked.use({ renderer, gfm: true });
  const html = DOMPurify.sanitize(marked.parse(md), { ADD_ATTR: ["loading"] });
  return { html, toc };
}

// ---------------------------------------------------------------- data
async function fetchMd(page) {
  if (!mdCache.has(page)) {
    mdCache.set(page, fetch(`../${page}.md`).then((r) => { if (!r.ok) throw new Error(r.status); return r.text(); }));
  }
  return mdCache.get(page);
}
async function loadApi() {
  if (!API) API = fetch("api.json").then((r) => r.json()).then((j) => j.modules);
  return API;
}

// ---------------------------------------------------------------- navigation
function buildNav(current) {
  const nav = $("nav");
  if (!nav.dataset.built) {
    let html = "";
    for (const g of NAV) {
      html += `<h3>${esc(g.name)}</h3><ul>`;
      for (const p of g.pages) html += `<li><a href="#${p.page}" data-page="${p.page}">${esc(p.title)}</a></li>`;
      html += "</ul>";
    }
    html += `<h3>Reference</h3><ul><li><a href="#api" data-page="api">API reference</a></li><li><a href="${BLOB}CHANGELOG.md">What changed</a></li></ul>`;
    nav.innerHTML = html;
    nav.dataset.built = "1";
  }
  for (const a of nav.querySelectorAll("a[data-page]")) {
    if (a.dataset.page === current) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  }
}
function setToc(toc) {
  const el = $("toc");
  if (!toc.length) { el.innerHTML = ""; return; }
  el.innerHTML = "<h3>On this page</h3>" + toc.map((t) =>
    `<a href="${t.href}" class="${t.level === 3 ? "sub" : ""}">${esc(t.text)}</a>`).join("");
}

// ---------------------------------------------------------------- pages
async function showHome() {
  $("doc").dataset.page = "";
  document.title = "EW Toolbox · Guides";
  let html = `<h1>Guides</h1><p>Each part of EW Toolbox has a guide with its method, its results and what it leaves out.
    Search above covers every guide and the docstring of every public function. New here? Start with
    <a href="#tour">the tour</a>, or <a href="#spyder">set up Spyder</a> to run the examples cell by cell.</p>`;
  for (const g of NAV) {
    html += `<h2 id="${slugger()(g.name)}">${esc(g.name)}</h2><ul>`;
    for (const p of g.pages) html += `<li><a href="#${p.page}">${esc(p.title)}</a></li>`;
    html += "</ul>";
  }
  html += `<h2 id="reference">Reference</h2><ul><li><a href="#api">API reference</a>: every public module, function and class</li></ul>`;
  $("doc").innerHTML = html;
  $("source").href = REPO;
  $("source").textContent = "The code on GitHub";
  setToc([]);
  buildNav("");
}

async function showPage(page, anchor) {
  buildNav(page);
  $("doc").innerHTML = '<p class="loading">Loading…</p>';
  let md;
  try { md = await fetchMd(page); } catch {
    $("doc").innerHTML = `<h1>Not found</h1><p class="missing">There is no guide called “${esc(page)}”. <a href="#">See all guides</a>.</p>`;
    setToc([]); return;
  }
  const { html, toc } = render(md, page);
  $("doc").innerHTML = html;
  document.title = `${TITLES[page] || page} · EW Toolbox`;
  $("source").href = `${BLOB}docs/${page}.md`;
  $("source").textContent = "Read this page on GitHub";
  setToc(toc.map((t) => ({ ...t, href: `#${page}:${t.id}` })));
  if ($("doc").querySelector("pre.mermaid")) drawMermaid();
  scrollTo(anchor);
}

async function drawMermaid() {
  try {
    const { default: mermaid } = await import(MERMAID);
    mermaid.initialize({ startOnLoad: false, theme: "neutral", securityLevel: "strict" });
    await mermaid.run({ nodes: $("doc").querySelectorAll("pre.mermaid") });
  } catch { /* offline or blocked: the diagram's source stays readable */ }
}

function scrollTo(anchor) {
  if (anchor) {
    const el = document.getElementById(anchor);
    if (el) { el.scrollIntoView(); return; }
  }
  window.scrollTo(0, 0);
}

// "Run in the browser" links under code blocks: each ew-toolbox command that needs no file, network or radio opens the
// lab and runs there; a Python block opens in the lab's editor.
const OFFLINE_ONLY = /--input|--live|live-check|spyserver|kiwi|cmo-live|sar-rfi-scan|--device|--uhd|--pluto|--soapy|hardware|serve\b/;
function runLinks(code, lang) {
  const l = (lang || "").trim();
  if (l === "python" || l === "py") {
    if (!/ew_toolbox/.test(code) || code.length > 6000) return "";
    return `<p class="run"><a href="../lab/#code=${encodeURIComponent(code)}">Open in the browser lab</a></p>`;
  }
  if (!/^(bash|sh|shell|console|text|)$/.test(l)) return "";
  const cmds = code.split("\n").map((s) => s.replace(/\s+#.*$/, "").trim())
    .filter((s) => /^ew-toolbox\s+[a-z]/.test(s) && !OFFLINE_ONLY.test(s)).slice(0, 6);
  if (!cmds.length) return "";
  return `<p class="run">Run in the browser: ${cmds.map((c) => `<a href="../lab/#cmd=${encodeURIComponent(c)}"><code>${esc(c.replace(/^ew-toolbox\s+/, ""))}</code></a>`).join(" ")}</p>`;
}

const docText = (s) => esc(s || "").replace(/``([^`]+)``/g, "<code>$1</code>").replace(/`([^`]+)`/g, "<code>$1</code>");

async function showApi(module, member) {
  $("doc").dataset.page = "";
  buildNav("api");
  $("doc").innerHTML = '<p class="loading">Loading…</p>';
  const mods = await loadApi();
  $("source").href = REPO + "/tree/main/ew_toolbox";
  $("source").textContent = "The code on GitHub";
  if (!module) {
    document.title = "API reference · EW Toolbox";
    const groups = new Map();
    for (const m of mods) {
      const top = m.module.split(".").slice(0, 2).join(".");
      if (!groups.has(top)) groups.set(top, []);
      groups.get(top).push(m);
    }
    let html = `<h1>API reference</h1><p>Every public module of the package, read from the source. Each guide says how the
      parts fit together; this is what each function takes and returns.</p>`;
    for (const [top, list] of groups) {
      const first = list[0].doc.split("\n")[0];
      html += `<h2 id="${top}">${esc(top)}</h2>${first ? `<p>${docText(first)}</p>` : ""}<ul class="api-index">`;
      for (const m of list) html += `<li><a href="#api:${m.module}">${esc(m.module)}</a><small>${docText(m.doc.split("\n")[0])}</small></li>`;
      html += "</ul>";
    }
    $("doc").innerHTML = html;
    setToc([]);
    window.scrollTo(0, 0);
    return;
  }
  const m = mods.find((x) => x.module === module);
  if (!m) { $("doc").innerHTML = `<h1>Not found</h1><p class="missing">No module “${esc(module)}”. <a href="#api">All modules</a>.</p>`; setToc([]); return; }
  document.title = `${module} · EW Toolbox`;
  const path = module.replace(/\./g, "/");
  $("source").href = `${BLOB}${path}.py`;
  let html = `<p><a href="#api">API reference</a></p><h1>${esc(module)}</h1><div class="mod-doc">${docText(m.doc)}</div>`;
  for (const x of m.members) {
    html += `<section class="member" id="${x.name}"><h3><span class="kw">${x.kind === "class" ? "class " : ""}</span>${esc(x.name)}` +
      `<span class="sig">${x.kind === "class" ? (x.bases.length ? `(${esc(x.bases.join(", "))})` : "") : esc(x.sig)}</span></h3>`;
    if (x.doc) html += `<div class="docstr">${docText(x.doc)}</div>`;
    if (x.methods && x.methods.length) {
      html += '<div class="methods">';
      for (const f of x.methods) html += `<h4>${esc(f.name)}<span class="sig">${esc(f.sig)}</span></h4>${f.doc ? `<div class="docstr">${docText(f.doc)}</div>` : ""}`;
      html += "</div>";
    }
    html += "</section>";
  }
  $("doc").innerHTML = html;
  setToc(m.members.map((x) => ({ id: x.name, text: x.name, level: 2, href: `#api:${module}:${x.name}` })));
  scrollTo(member);
}

// ---------------------------------------------------------------- search
function sections(md, page) {
  const slug = slugger(), out = [];
  let cur = { heading: TITLES[page] || page, id: "", text: [] }, fence = false;
  const flush = () => out.push({ id: `${page}:${cur.id}`, kind: "guide", title: cur.heading, page: TITLES[page] || page,
    route: cur.id ? `#${page}:${cur.id}` : `#${page}`,
    text: cur.text.join(" ").replace(/!\[[^\]]*\]\([^)]*\)/g, "").replace(/\]\([^)]*\)/g, "]").replace(/[[\]]/g, "") });
  for (const line of md.split("\n")) {
    if (line.startsWith("```")) fence = !fence;
    const h = !fence && line.match(/^(#{1,4})\s+(.*)$/);
    if (h) {
      if (h[1].length === 1) { slug(h[2]); cur.heading = h[2]; continue; }
      flush();
      cur = { heading: h[2].replace(/`/g, ""), id: slug(plain(marked.parseInline(h[2]))), text: [] };
    } else cur.text.push(line);
  }
  flush();
  return out;
}
async function buildIndex() {
  if (index) return index;
  if (!indexing) {
    indexing = (async () => {
      const docs = [];
      const pages = NAV.flatMap((g) => g.pages.map((p) => p.page));
      const mds = await Promise.all(pages.map((p) => fetchMd(p).catch(() => "")));
      pages.forEach((p, i) => docs.push(...sections(mds[i], p)));
      for (const m of await loadApi()) {
        docs.push({ id: `api:${m.module}`, kind: "module", title: m.module, page: "API reference", route: `#api:${m.module}`, text: m.doc });
        for (const x of m.members) {
          docs.push({ id: `api:${m.module}:${x.name}`, kind: x.kind, title: x.name, page: m.module,
            route: `#api:${m.module}:${x.name}`, text: `${x.doc} ${(x.methods || []).map((f) => f.name + " " + f.doc).join(" ")}` });
        }
      }
      const ms = new MiniSearch({ fields: ["title", "page", "text"], storeFields: ["kind", "title", "page", "route", "text"],
        searchOptions: { boost: { title: 4, page: 1.5 }, prefix: true, fuzzy: 0.15, combineWith: "AND" } });
      ms.addAll(docs);
      index = ms;
      return ms;
    })();
  }
  return indexing;
}
function snippet(text, terms) {
  const t = text.replace(/\s+/g, " ").replace(/[*`|#>]/g, "").replace(/ -{3,}/g, "").trim();
  const lower = t.toLowerCase();
  let at = -1;
  for (const term of terms) { at = lower.indexOf(term.toLowerCase()); if (at >= 0) break; }
  const start = Math.max(0, at - 50);
  let s = (start ? "…" : "") + t.slice(start, start + 140) + (t.length > start + 140 ? "…" : "");
  s = esc(s);
  for (const term of terms) if (term.length > 1) s = s.replace(new RegExp(`(${term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")})`, "gi"), "<mark>$1</mark>");
  return s;
}
let selected = -1;
async function search(q) {
  const hits = $("hits");
  if (!q.trim()) { hits.hidden = true; return; }
  hits.hidden = false;
  if (!index) hits.innerHTML = '<li class="none">Reading the guides…</li>';
  const ms = await buildIndex();
  if ($("q").value !== q) return;
  const res = ms.search(q).slice(0, 14);
  selected = -1;
  if (!res.length) { hits.innerHTML = `<li class="none">Nothing found for “${esc(q)}”.</li>`; return; }
  hits.innerHTML = res.map((r) => `<li><a href="${r.route}"><span class="kind">${r.kind === "guide" ? "guide" : esc(r.kind)}</span>` +
    `${esc(r.title)}<small>${esc(r.page)} · ${snippet(r.text, r.terms)}</small></a></li>`).join("");
}
function bindSearch() {
  const q = $("q"), hits = $("hits");
  q.addEventListener("focus", () => { buildIndex(); if (q.value) search(q.value); });
  q.addEventListener("input", () => search(q.value));
  q.addEventListener("keydown", (e) => {
    const links = [...hits.querySelectorAll("a")];
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (!links.length) return;
      selected = (selected + (e.key === "ArrowDown" ? 1 : -1) + links.length) % links.length;
      links.forEach((a, i) => a.setAttribute("aria-selected", String(i === selected)));
      links[selected].scrollIntoView({ block: "nearest" });
    } else if (e.key === "Enter") {
      const a = links[Math.max(selected, 0)];
      if (a) { location.hash = a.getAttribute("href"); hits.hidden = true; q.blur(); }
    } else if (e.key === "Escape") { hits.hidden = true; q.blur(); }
  });
  hits.addEventListener("click", () => { hits.hidden = true; });
  document.addEventListener("click", (e) => { if (!e.target.closest(".search")) hits.hidden = true; });
  document.addEventListener("keydown", (e) => {
    if (e.key === "/" && document.activeElement !== q && !/input|textarea/i.test(document.activeElement.tagName)) { e.preventDefault(); q.focus(); }
  });
}

// ---------------------------------------------------------------- router
async function route() {
  $("nav").classList.remove("open");
  $("menu").setAttribute("aria-expanded", "false");
  const h = decodeURIComponent(location.hash.slice(1));
  if (!h) return showHome();
  const [first, ...rest] = h.split(":");
  if (first === "api") return showApi(rest[0], rest[1]);
  const same = $("doc").dataset.page === first;
  $("doc").dataset.page = first;
  if (same && rest[0]) return scrollTo(rest.join(":"));
  return showPage(first, rest.join(":"));
}

async function start() {
  const site = await fetch("site.json").then((r) => r.json());
  NAV = site.nav;
  for (const g of NAV) for (const p of g.pages) TITLES[p.page] = p.title;
  $("menu").addEventListener("click", () => {
    const open = $("nav").classList.toggle("open");
    $("menu").setAttribute("aria-expanded", String(open));
  });
  bindSearch();
  window.addEventListener("hashchange", route);
  route();
}
start();
