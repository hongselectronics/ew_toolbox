"""Write the analyzer's data for ``docs/specan``, or the whole view as one HTML file that opens anywhere."""

from __future__ import annotations

import base64
import json
import os
import re

from .scene import mission_scene

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.normpath(os.path.join(HERE, "..", "..", "docs"))


def write_data(out_dir: str = os.path.join(DOCS, "specan", "data"), log=None, **kw) -> str:
    """Build the scene and write ``specan.json`` into ``out_dir``. Returns the file's path."""
    os.makedirs(out_dir, exist_ok=True)
    scene = mission_scene(log=log, **kw)
    path = os.path.join(out_dir, "specan.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(scene, f, separators=(",", ":"))
    if log:
        log(f"  specan.json  {os.path.getsize(path) / 1e3:.0f} kB")
    return path


def single_file(out: str, scene: dict | None = None, page_dir: str = os.path.join(DOCS, "specan"), log=None, inline_data: bool = True) -> str:
    """The view, its styles, fonts, scripts and scene in one HTML file (or with the scene left in data/specan.json beside it)."""
    scene = scene or mission_scene(log=log)
    read = lambda *p: open(os.path.join(page_dir, *p), encoding="utf-8").read()            # noqa: E731
    html, css = read("index.html"), read("specan.css")

    def font(m):
        path = os.path.normpath(os.path.join(page_dir, m.group(1)))
        with open(path, "rb") as f:
            return 'url("data:font/woff2;base64,' + base64.b64encode(f.read()).decode("ascii") + '")'

    css = re.sub(r'url\("([^"]+\.woff2)"\)', font, css)
    core = read("js", "core.js").replace("export ", "")
    app = re.sub(r"^import .*?;\n", "", read("js", "app.js"), flags=re.M)
    data = json.dumps(scene, separators=(",", ":")).replace("</", "<\\/")
    html = html.replace('<link rel="stylesheet" href="specan.css">', f"<style>\n{css}\n</style>")
    html = html.replace('<a href="../specan.md">how the analyzer is modelled</a>',
                        '<a href="https://github.com/hongselectronics/ew_toolbox/blob/main/docs/specan.md">how the analyzer is modelled</a>')
    html = html.replace('<script type="module" src="js/app.js"></script>',
                        (f'<script type="application/json" id="scene-data">{data}</script>\n' if inline_data else "")
                        + f'<script type="module">\n{core}\n{app}\n</script>')
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    if log:
        log(f"  {out}  {os.path.getsize(out) / 1e6:.1f} MB")
    return out
