"""Build the data behind the docs site at docs/guide/: the guides' navigation and the API reference.

    python tools/build_docs_site.py          # writes docs/guide/site.json and docs/guide/api.json
    python tools/build_docs_site.py --check  # exits 1 if either is out of date

The site itself (docs/guide/index.html) renders the guides' markdown in the browser, so only these two files are
generated. The navigation follows the README's tables of parts; every other guide in docs/ goes under More. The API
reference is read from the source with ``ast``, so nothing is imported and optional dependencies don't matter.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT = DOCS / "guide"
FIRST = ["tour", "spyder", "tools"]
LAST = ["layout", "references"]


def title_of(md: Path) -> str:
    for line in md.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return md.stem.replace("_", " ")


def nav() -> list:
    """Groups of guides in the README's order, then everything else under More."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    body = readme.split("## What's in it", 1)[1].split("\n## ", 1)[0]
    groups, seen, current = [], set(), None
    for line in body.splitlines():
        m = re.match(r"^\*\*(.+)\*\*\s*$", line.strip())
        if m:
            current = {"name": m.group(1), "pages": []}
            groups.append(current)
            continue
        if current is None or not line.startswith("|"):
            continue
        for stem in re.findall(r"\(docs/([A-Za-z0-9_]+)\.md(?:#[^)]*)?\)", line):
            if stem not in seen and (DOCS / f"{stem}.md").exists() and stem not in FIRST + LAST:
                seen.add(stem)
                current["pages"].append(stem)
    start = {"name": "Start here", "pages": [s for s in FIRST if (DOCS / f"{s}.md").exists()]}
    rest = sorted(p.stem for p in DOCS.glob("*.md") if p.stem not in seen | set(FIRST) | set(LAST))
    more = {"name": "More", "pages": rest + [s for s in LAST if (DOCS / f"{s}.md").exists()]}
    out = []
    for g in [start, *groups, more]:
        pages = [{"page": s, "title": title_of(DOCS / f"{s}.md")} for s in g["pages"]]
        if pages:
            out.append({"name": g["name"], "pages": pages})
    return out


def _signature(node, src: str) -> str:
    """The signature as written in the source (defaults such as ``10e9`` kept as they are)."""
    def seg(n):
        return " ".join((ast.get_source_segment(src, n) or ast.unparse(n)).split())
    a = node.args
    parts = []
    pos = a.posonlyargs + a.args
    defaults = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
    for arg, d in zip(pos, defaults):
        if arg.arg in ("self", "cls"):
            continue
        s = arg.arg + (f": {seg(arg.annotation)}" if arg.annotation else "")
        parts.append(s + (f" = {seg(d)}" if d is not None else ""))
    if a.vararg:
        parts.append("*" + a.vararg.arg)
    elif a.kwonlyargs:
        parts.append("*")
    for arg, d in zip(a.kwonlyargs, a.kw_defaults):
        s = arg.arg + (f": {seg(arg.annotation)}" if arg.annotation else "")
        parts.append(s + (f" = {seg(d)}" if d is not None else ""))
    if a.kwarg:
        parts.append("**" + a.kwarg.arg)
    ret = f" -> {seg(node.returns)}" if node.returns else ""
    return f"({', '.join(parts)}){ret}"


def _public(name: str) -> bool:
    return not name.startswith("_")


def api() -> list:
    """Every public module with its docstring and public top-level functions and classes."""
    mods = []
    for path in sorted((ROOT / "ew_toolbox").rglob("*.py")):
        rel = path.relative_to(ROOT).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if any(p.startswith("_") for p in parts[1:]) or "cli" in parts or "__pycache__" in parts:
            continue
        name = ".".join(parts)
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        members = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and _public(node.name):
                members.append({"kind": "function", "name": node.name, "sig": _signature(node, src),
                                "doc": ast.get_docstring(node) or ""})
            elif isinstance(node, ast.ClassDef) and _public(node.name):
                methods = [{"name": f.name, "sig": _signature(f, src), "doc": ast.get_docstring(f) or ""}
                           for f in node.body if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
                           and (_public(f.name) or f.name == "__init__")]
                members.append({"kind": "class", "name": node.name,
                                "bases": [ast.unparse(b) for b in node.bases], "doc": ast.get_docstring(node) or "",
                                "methods": methods})
        doc = ast.get_docstring(tree) or ""
        if members or doc:
            mods.append({"module": name, "doc": doc, "members": members})
    return mods


def build() -> dict:
    return {"site.json": {"nav": nav()}, "api.json": {"modules": api()}}


def dump(obj, compact: bool = False) -> str:
    """Navigation indented for readable diffs; the API reference one module to a line."""
    if compact:
        return "{\"modules\": [\n" + ",\n".join(json.dumps(m, ensure_ascii=False) for m in obj["modules"]) + "\n]}\n"
    return json.dumps(obj, ensure_ascii=False, indent=1) + "\n"


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    out = build()
    stale = [n for n, obj in out.items() if not (OUT / n).exists()
             or (OUT / n).read_text(encoding="utf-8") != dump(obj, n == "api.json")]
    if "--check" in argv:
        if stale:
            print(f"out of date: {', '.join(stale)}; run python tools/build_docs_site.py")
            return 1
        print("docs site data is current")
        return 0
    OUT.mkdir(exist_ok=True)
    for n, obj in out.items():
        (OUT / n).write_text(dump(obj, n == "api.json"), encoding="utf-8", newline="\n")
    print(f"wrote {', '.join(out)} ({sum(len(g['pages']) for g in out['site.json']['nav'])} guides, "
          f"{len(out['api.json']['modules'])} modules)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
