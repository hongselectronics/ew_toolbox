"""Render the live demo's film to an MP4 on this computer, with the browser's own graphics card.

    python tools/render_film.py --seconds 5 --out try.mp4        # a quick try: the first five seconds
    python tools/render_film.py --out film.mp4                   # the whole film, 1920 x 1080 at 30 frames a second
    python tools/render_film.py --size 3840x2160 --out film_4k.mp4 --hero docs/demo/hero.gif
    python tools/render_film.py --film sar --out radar_clip.mp4  # the one-minute radar-image clip
    python tools/render_film.py --hero-only docs/demo/hero.gif   # only the README's animation, without rendering a film

The page is opened with its clock stopped. The script steps it one frame at a time, takes a picture of each
frame and hands the pictures to ffmpeg, so the film does not depend on how fast the computer is and comes out
the same on every run. A graphics card only makes each frame quicker to draw.

It needs two packages, ``pip install playwright imageio-ffmpeg`` (or ``pip install -e ".[film]"``), and a
Chromium browser. Google Chrome or Microsoft Edge are used as installed; failing both, Playwright's own
(``python -m playwright install chromium``).
"""

from __future__ import annotations

import argparse
import http.server
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RENDERER = """() => { const gl = document.createElement('canvas').getContext('webgl2');
  const info = gl && gl.getExtension('WEBGL_debug_renderer_info');
  return gl ? String(gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER)) : 'no WebGL 2'; }"""
HERO = (("hunt", "fix", 4.5, 10.0, 9), ("sar", "height", 3.0, 11.4, 14), ("ops", "shots", 2.5, 10.0, 12))   # shot, window in it (s), every nth frame at 30 a second


def serve(site: Path):
    """The demo folder on a local port, quietly."""

    class Quiet(http.server.SimpleHTTPRequestHandler):
        # Named here because Windows can report .js as text/plain, and a browser then refuses the page's modules.
        extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".mjs": "text/javascript",
                          ".json": "application/json", ".css": "text/css", ".html": "text/html", ".woff2": "font/woff2", ".svg": "image/svg+xml"}

        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(site), **k)

        def log_message(self, *a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Quiet)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def launch(p, channel, headed: bool, path, extra):
    args = ["--ignore-gpu-blocklist", "--force-color-profile=srgb", "--hide-scrollbars", *extra]
    if path:
        return p.chromium.launch(executable_path=path, headless=not headed, args=args), Path(path).name
    last = None
    for name in ([channel] if channel else ["chrome", "msedge", None]):
        try:
            return p.chromium.launch(headless=not headed, args=args, **({"channel": name} if name else {})), name or "Playwright's Chromium"
        except Exception as err:                                                   # that browser is not installed: try the next
            last = err
    raise SystemExit(f"No Chromium browser could be started ({str(last).splitlines()[0]}).\n"
                     "Install Google Chrome or Microsoft Edge, or run:  python -m playwright install chromium")


def software(renderer: str) -> bool:
    return any(word in renderer.lower() for word in ("swiftshader", "llvmpipe", "software", "basic render", "no webgl"))


def build_hero(ffmpeg: str, film: Path, shots: list, fps: int, out: Path) -> None:
    """A small looping GIF of three shots, for the README."""
    start, picks = 0.0, []
    for shot in shots:
        for scene, cap, a, b, nth in HERO:
            if (shot["scene"], shot["cap"]) == (scene, cap):
                picks.append(f"between(t,{start + a:.3f},{start + b:.3f})*not(mod(n,{max(1, round(nth * fps / 30))}))")
        start += shot["seconds"]
    if len(picks) != len(HERO):
        raise SystemExit("The film no longer has the three shots the README animation is cut from; edit HERO in this script.")
    graph = f"select='{'+'.join(picks)}',setpts=N/(6*TB),{GIF}"
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(film), "-vf", graph, "-r", "6", "-loop", "0", str(out)], check=True)
    print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB)")


GIF = "scale=600:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"


def hero_only(page, ffmpeg: str, shots: list, quality: int, out: Path) -> None:
    """The README's animation straight from the page: only the frames it shows are drawn."""
    enc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", "6", "-c:v", "mjpeg", "-i", "-", "-vf", GIF, "-loop", "0", str(out)],
                           stdin=subprocess.PIPE)
    count = 0
    for scene, cap, start, end, nth in HERO:
        index = next((i for i, shot in enumerate(shots) if (shot["scene"], shot["cap"]) == (scene, cap)), None)
        if index is None:
            raise SystemExit("The film no longer has the three shots the README animation is cut from; edit HERO in this script.")
        page.evaluate("(i) => { window.demo.startFilm(i, 'main'); window.demo.step(0.0001, 1); }", index)
        page.evaluate("(dt) => window.demo.step(dt, 1)", start)
        at = start
        while at < end:
            enc.stdin.write(page.screenshot(type="jpeg", quality=quality))
            page.evaluate("(dt) => window.demo.step(dt, 1)", nth / 30.0)
            at, count = at + nth / 30.0, count + 1
    enc.stdin.close()
    if enc.wait():
        raise SystemExit("ffmpeg stopped with an error; the animation was not written")
    print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB, {count} frames)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="ew_toolbox_film.mp4", help="The MP4 to write")
    ap.add_argument("--site", default=str(ROOT / "docs" / "demo"), help="The demo folder to film (default: docs/demo beside this script)")
    ap.add_argument("--size", default="1920x1080", help="Frame size, such as 1280x720, 1920x1080 or 3840x2160")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--seconds", type=float, default=None, help="Stop after this many seconds of film (a quick try)")
    ap.add_argument("--crf", type=int, default=20, help="x264 quality: lower is better and larger (18 to 26 is the useful range)")
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality of the frames handed to ffmpeg")
    ap.add_argument("--film", default="main", help="Which film to render: main, or sar for the radar-image clip (default: main)")
    ap.add_argument("--hero", default=None, help="Also write the README's looping GIF here (needs the whole main film)")
    ap.add_argument("--hero-only", default=None, metavar="GIF", help="Write only the README's looping GIF, drawing just the frames it shows")
    ap.add_argument("--reuse", action="store_true", help="Do not render: cut --hero from the --out film that is already there")
    ap.add_argument("--channel", default=None, choices=["chrome", "msedge", "chromium"], help="Which installed browser to use (default: Chrome, then Edge)")
    ap.add_argument("--browser", default=None, help="Path to a Chromium browser, instead of an installed one")
    ap.add_argument("--headed", action="store_true", help="Show the browser window while it works")
    ap.add_argument("--browser-arg", action="append", default=[], help="An extra argument for the browser (may be given more than once)")
    args = ap.parse_args()

    try:
        import imageio_ffmpeg
        from playwright.sync_api import sync_playwright
    except ImportError as err:
        raise SystemExit(f"{err}.\nInstall what this script needs with:  python -m pip install playwright imageio-ffmpeg") from None
    ffmpeg, out, site = imageio_ffmpeg.get_ffmpeg_exe(), Path(args.out), Path(args.site)
    if not (site / "index.html").exists():
        raise SystemExit(f"There is no index.html in {site}")
    try:
        width, height = (int(x) for x in args.size.lower().split("x"))
    except ValueError:
        raise SystemExit("--size is WIDTHxHEIGHT, for example 1920x1080") from None
    if width % 2 or height % 2:
        raise SystemExit("--size needs even numbers: the MP4 format does not take odd ones")
    server = serve(site)
    url = f"http://127.0.0.1:{server.server_address[1]}/index.html#still"
    with sync_playwright() as p:
        channel = None if args.channel == "chromium" else args.channel
        browser, name = launch(p, channel, args.headed, args.browser, args.browser_arg)
        page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
        renderer = page.evaluate(RENDERER)
        if software(renderer) and not args.headed and not args.browser:               # a hidden browser sometimes gets no graphics card
            browser.close()
            browser, name = launch(p, channel, True, None, args.browser_arg)
            page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
            renderer = page.evaluate(RENDERER)
            print("The hidden browser had no graphics card, so a window is open instead. Leave it alone until this finishes.")
        if renderer.startswith("no WebGL"):
            raise SystemExit(f"{name} has no WebGL 2 here, so the page cannot draw. Try --channel msedge or --channel chrome.")
        print(f"Browser: {name}\nDrawing with: {renderer}" + ("   (software: this will be slow)" if software(renderer) else ""))
        faults = []
        page.on("pageerror", lambda err: faults.append(str(err)))
        page.on("console", lambda msg: faults.append(msg.text) if msg.type == "error" else None)
        page.goto(url)
        try:
            page.wait_for_function("() => window.demo && window.demo.ready", timeout=60000)
        except Exception:
            raise SystemExit("The page did not start. It reported:\n  " + ("\n  ".join(faults[:6]) or "nothing")) from None
        shots = page.evaluate("""async (name) => { await window.demo.ready; await document.fonts.ready;
            return (window.demo.FILMS[name] ?? []).map((f) => ({ scene: f.scene, cap: f.cap ?? '', seconds: f.seconds })); }""", args.film)
        if not shots:
            raise SystemExit(f"The page has no film called {args.film}.")
        if args.hero_only:
            if args.film != "main":
                raise SystemExit("--hero-only is cut from the main film")
            hero_only(page, ffmpeg, shots, args.quality, Path(args.hero_only))
            browser.close()
            server.shutdown()
            return
        if args.hero and args.film != "main":
            raise SystemExit("--hero is cut from the main film")
        total = sum(s["seconds"] for s in shots)
        seconds = total if args.seconds is None else min(args.seconds, total)
        frames = round(seconds * args.fps)
        if not args.reuse:
            print(f"Film: {len(shots)} shots, {total:.1f} s. Rendering {seconds:.1f} s as {frames} frames of {width} x {height}.")
            page.evaluate("(name) => window.demo.startFilm(0, name)", args.film)
            enc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(args.fps), "-c:v", "mjpeg", "-i", "-",
                                    "-c:v", "libx264", "-preset", "medium", "-crf", str(args.crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                                   stdin=subprocess.PIPE)
            began = time.time()
            for i in range(1, frames + 1):
                page.evaluate("(dt) => window.demo.step(dt, 1)", 1.0 / args.fps)
                enc.stdin.write(page.screenshot(type="jpeg", quality=args.quality))
                if i % (args.fps * 5) == 0 or i == frames:
                    spent = time.time() - began
                    print(f"  {i:5d} of {frames}   {i / spent:5.1f} frames a second   about {(frames - i) * spent / i:4.0f} s left", flush=True)
            enc.stdin.close()
            if enc.wait():
                raise SystemExit("ffmpeg stopped with an error; the film was not written")
            for fault in faults[:6]:
                print(f"The page reported: {fault}")
            print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB, {seconds:.1f} s) in {time.time() - began:.0f} s")
        browser.close()
    server.shutdown()
    if args.hero:
        if not out.exists() or (seconds < total and not args.reuse):
            raise SystemExit("--hero is cut from the whole film: render it without --seconds first")
        build_hero(ffmpeg, out, shots, args.fps, Path(args.hero))


if __name__ == "__main__":
    sys.exit(main())
