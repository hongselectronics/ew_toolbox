"""Build the examples gallery (docs/examples/): every Spyder script in examples/ split into its cells, with each
cell's saved output, and a Colab notebook of each.

    python tools/build_examples.py                 # code and notebooks only; keeps saved outputs whose cells are unchanged
    python tools/build_examples.py --outputs       # also runs every script and saves its outputs (about 20 minutes)
    python tools/build_examples.py --outputs 38_hf_fading.py 40_mode_id.py

The code shown is always the scripts' own (tests/test_examples_gallery.py fails otherwise). Saved outputs are
refreshed with each release, like the lab's bundle, so the repository does not grow by megabytes of pictures a
commit; a cell whose code (or any cell's before it) changed since loses its saved output until the next run.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
OUT = ROOT / "docs" / "examples"
DATA, IMG, NB = OUT / "data", OUT / "img", OUT / "notebooks"
REPO = "hongselectronics/ew_toolbox"

# what cannot run in a browser tab, and why (the page shows it; Colab and your own Python run everything)
NOT_IN_BROWSER = {
    "34_spyserver.py": "starts a local SpyServer on a socket in a thread, which a browser tab cannot do",
}


# a saved output that shows the build machine's network setup is replaced by a plain note
PRIVATE = re.compile(r"agent proxy|Tunnel connection failed|proxy|/home/|/root/|/Users/|[A-Z]:\\Users", re.I)


def _slow() -> set:
    src = (ROOT / "tests" / "test_examples.py").read_text()
    m = re.search(r"SLOW = \{(.*?)\}", src, re.S)
    return set(re.findall(r'"([^"]+\.py)"', m.group(1))) if m else set()


def parse(path: Path) -> dict:
    """A script's docstring and its ``# %%`` cells: title and code."""
    text = path.read_text(encoding="utf-8")
    parts = re.split(r"^# %%[ \t]*(.*)$", text, flags=re.M)
    head, rest = parts[0], parts[1:]
    doc = ""
    m = re.search(r'"""(.*?)"""', head, re.S)
    if m:
        doc = m.group(1).strip()
    cells, running = [], hashlib.sha256()
    for title, code in zip(rest[0::2], rest[1::2]):
        code = code.strip("\n")
        running.update(code.encode())
        cells.append({"title": title.strip(), "code": code, "key": running.hexdigest()[:16]})
    lines = [s for s in doc.splitlines()]
    title = lines[0].rstrip(".") if lines else path.stem
    about = " ".join(s.strip() for s in lines[1:] if s.strip())
    about = re.sub(r"\s*Spyder:.*$", "", about, flags=re.S).strip()
    return {"name": path.stem, "file": path.name, "title": title, "about": about, "cells": cells}


RUNNER = r'''
import base64, contextlib, io, json, os, sys, time, traceback, warnings
warnings.filterwarnings("ignore", message=".*non-interactive.*")
warnings.filterwarnings("ignore", message=".*FigureCanvasAgg.*")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
cells = json.loads(sys.stdin.read())
ns = {"__name__": "__main__"}
out = []
for code in cells:
    buf = io.StringIO()
    t = time.time()
    ok = True
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            exec(compile(code, "<cell>", "exec"), ns)
        except Exception:
            ok = False
            traceback.print_exc()
    figs = []
    for n in plt.get_fignums():
        b = io.BytesIO()
        plt.figure(n).savefig(b, format="png", dpi=80, bbox_inches="tight")
        figs.append(base64.b64encode(b.getvalue()).decode())
    plt.close("all")
    out.append({"out": buf.getvalue(), "figs": figs, "ok": ok, "seconds": round(time.time() - t, 2)})
    if not ok:
        break
print(json.dumps(out))
'''


def run(ex: dict, timeout: float) -> list | None:
    """Run a script's cells in order in a fresh Python; each cell's printout and figures (PNG)."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        env = dict(os.environ, MPLBACKEND="Agg", PYTHONPATH=str(ROOT))
        try:
            p = subprocess.run([sys.executable, "-c", RUNNER], input=json.dumps([c["code"] for c in ex["cells"]]),
                               capture_output=True, text=True, cwd=d, env=env, timeout=timeout)
        except subprocess.TimeoutExpired:
            print(f"  {ex['file']}: timed out after {timeout:.0f} s", file=sys.stderr)
            return None
    if p.returncode != 0:
        print(f"  {ex['file']}: runner failed\n{p.stderr[-1500:]}", file=sys.stderr)
        return None
    return json.loads(p.stdout.strip().splitlines()[-1])


def webp(png_b64: str, path: Path, width: int = 880) -> None:
    from PIL import Image
    im = Image.open(io.BytesIO(base64.b64decode(png_b64))).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    im.save(path, "WEBP", quality=72, method=6)


def notebook(ex: dict) -> dict:
    def md(s):
        return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(True)}

    def code(s):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": s.splitlines(True)}

    cells = [md(f"# {ex['title']}\n\n{ex['about']}\n\nFrom [EW Toolbox](https://github.com/{REPO}), "
                f"`examples/{ex['file']}`. Also runs in the browser: "
                f"[examples gallery](https://hongselectronics.github.io/ew_toolbox/examples/#{ex['name']})."),
             code(f'%pip install -q "ew-toolbox @ git+https://github.com/{REPO}"')]
    for c in ex["cells"]:
        if c["title"]:
            cells.append(md(f"### {c['title']}"))
        cells.append(code(c["code"]))
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                         "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def version() -> str:
    return re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outputs", action="store_true", help="run the scripts and save their outputs")
    ap.add_argument("only", nargs="*", help="with --outputs, just these scripts")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=1800)
    a = ap.parse_args()
    for d in (DATA, IMG, NB):
        d.mkdir(parents=True, exist_ok=True)
    slow = _slow()
    scripts = sorted(EXAMPLES.glob("[0-9][0-9]_*.py"))
    exs = [parse(p) for p in scripts]

    # saved outputs from before, by the running hash of the code up to each cell
    old = {}
    for ex in exs:
        f = DATA / f"{ex['name']}.json"
        if f.exists():
            prev = json.loads(f.read_text())
            old[ex["name"]] = ({c["key"]: c for c in prev["cells"] if "key" in c}, prev.get("outputs_from"))

    todo = [ex for ex in exs if a.outputs and (not a.only or ex["file"] in a.only)]
    results = {}
    if todo:
        with ThreadPoolExecutor(a.jobs) as pool:
            for ex, res in zip(todo, pool.map(lambda e: run(e, a.timeout), todo)):
                results[ex["name"]] = res
                print(f"ran {ex['file']}: " + ("failed" if res is None else
                      f"{sum(len(r['figs']) for r in res)} figures, {sum(r['seconds'] for r in res):.0f} s"))

    index = []
    for ex in exs:
        name = ex["name"]
        prev_cells, prev_from = old.get(name, ({}, None))
        res = results.get(name)
        outputs_from = version() if res is not None else prev_from
        if res is not None:
            for f in IMG.glob(f"{name}-*.webp"):
                f.unlink()
        keep = set()
        for i, c in enumerate(ex["cells"]):
            if res is not None:
                r = res[i] if i < len(res) else None
                if r is None:
                    continue
                figs = []
                for k, png in enumerate(r["figs"]):
                    fn = f"{name}-{i:02d}-{k}.webp"
                    webp(png, IMG / fn)
                    figs.append(fn)
                out = re.sub(r"(?:/private)?/(?:tmp|var/folders/[^/\s]+/[^/\s]+/T)/tmp\w+/", "", r["out"][-6000:])
                if PRIVATE.search(out):                      # nothing about the machine that built the page
                    out = "(needs the internet; run it in Colab or your own Python to see this cell's output)\n"
                c.update(out=out, figs=figs, ok=r["ok"], seconds=r["seconds"])
            elif c["key"] in prev_cells:
                p = prev_cells[c["key"]]
                for k in ("out", "figs", "ok", "seconds"):
                    if k in p:
                        c[k] = p[k]
            keep.update(c.get("figs", []))
        if res is None:                                      # pictures no kept cell shows any more
            for f in IMG.glob(f"{name}-*.webp"):
                if f.name not in keep:
                    f.unlink()
        browser = NOT_IN_BROWSER.get(ex["file"])
        page = dict(ex, slow=ex["file"] in slow, browser=browser is None, why=browser, outputs_from=outputs_from)
        (DATA / f"{name}.json").write_text(json.dumps(page, indent=1, ensure_ascii=False) + "\n")
        (NB / f"{name}.ipynb").write_text(json.dumps(notebook(ex), indent=1, ensure_ascii=False) + "\n")
        index.append({"name": name, "file": ex["file"], "title": ex["title"], "about": ex["about"][:300],
                      "cells": len(ex["cells"]), "slow": page["slow"], "browser": page["browser"],
                      "figures": sum(len(c.get("figs", [])) for c in ex["cells"]),
                      "seconds": round(sum(c.get("seconds", 0) for c in ex["cells"]), 1)})
    (DATA / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False) + "\n")
    size = sum(f.stat().st_size for f in IMG.glob("*.webp"))
    print(f"wrote {len(exs)} examples, {sum(len(e['cells']) for e in exs)} cells, "
          f"{len(list(IMG.glob('*.webp')))} figures ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
