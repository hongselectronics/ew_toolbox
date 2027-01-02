// Runs Pyodide off the page's thread: loads Python, NumPy and Matplotlib from the Pyodide CDN, unpacks the toolbox
// from this site, and answers the page's requests through lab_glue.py.
const CDN = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
let py = null, glue = null;

const say = (id, msg) => postMessage({ id, progress: msg });

async function init(id, base) {
  // a same-site copy of Pyodide may stand in for the CDN (for testing); nothing from another site
  const indexURL = base && base.startsWith("/") && !base.startsWith("//") ? base : CDN;
  say(id, "Loading Python 3.14 (Pyodide, about 10 MB the first time)");
  const { loadPyodide } = await import(indexURL + "pyodide.mjs");
  py = await loadPyodide({ indexURL });
  say(id, "Loading NumPy");
  await py.loadPackage("numpy");
  let figures = true;
  say(id, "Loading Matplotlib");
  try { await py.loadPackage("matplotlib"); } catch (e) { figures = false; }
  say(id, "Unpacking EW Toolbox");
  const zip = await (await fetch(new URL("../ew_toolbox.zip", import.meta.url))).arrayBuffer();
  py.unpackArchive(zip, "zip", { extractDir: "/home/pyodide" });
  const src = await (await fetch(new URL("../lab_glue.py", import.meta.url))).text();
  py.FS.writeFile("/home/pyodide/lab_glue.py", src);
  py.runPython("import os, sys; os.environ['EW_LAB_DIR'] = '/home/pyodide'; sys.path.insert(0, '/home/pyodide')");
  glue = py.pyimport("lab_glue");
  const meta = await (await fetch(new URL("../bundle.json", import.meta.url))).json();
  return { ...toJs(glue.info()), figures, ew_toolbox: meta.version, modes: toJs(glue.modes()) };
}

function toJs(p) {
  if (p == null || typeof p !== "object" || !p.toJs) return p;
  const v = p.toJs({ dict_converter: Object.fromEntries, create_pyproxies: false });
  p.destroy();
  return v;
}

async function handle(m) {
  switch (m.op) {
    case "init": return init(m.id, m.base);
    case "make": return toJs(glue.make(m.key, m.snr, m.channel || null, m.seed || 1));
    case "file": {
      py.FS.mkdirTree("/home/pyodide/in");
      const safe = (n) => n.replace(/[\\/]/g, "_").replace(/^\.+/, "_");
      for (const f of m.files) py.FS.writeFile(`/home/pyodide/in/${safe(f.name)}`, new Uint8Array(f.data));
      return toJs(glue.load(`/home/pyodide/in/${safe(m.open)}`));
    }
    case "analyse": return toJs(glue.analyse(m.action, m.centre ?? null, m.width ?? null));
    case "command": return toJs(glue.command(py.toPy(m.argv)));
    case "run": return toJs(glue.run(m.code));
    case "reset": return toJs(glue.reset());
    default: throw new Error(`unknown request ${m.op}`);
  }
}

onmessage = async (e) => {
  const m = e.data;
  try { postMessage({ id: m.id, result: await handle(m) }); }
  catch (err) { postMessage({ id: m.id, error: String(err && err.message || err) }); }
};
