"""Serve the spectrum analyzer on this computer, fed live from CMO through the bridge file.

``ew-toolbox cmo-live`` watches ``ImportExport/ewtb_live.inst``, builds the analyzer's scene from the
snapshots (:class:`.live.LiveScene`) and serves ``docs/`` with the scene at ``/specan/live.json``. Open
``http://127.0.0.1:8781/specan/?live`` and the page polls it. It listens on 127.0.0.1 only.
"""

from __future__ import annotations

import json
import os
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from .bridge import parse, watch
from .live import LiveScene

DOCS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs"))


class _State:
    def __init__(self):
        self.lock = threading.Lock()
        self.body = b"null"
        self.count = 0


def handler(state: _State, page_dir: str):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=page_dir, **kw)

        def do_GET(self):
            if self.path.split("?")[0].endswith("/live.json"):
                with state.lock:
                    body = state.body
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            super().do_GET()

        def log_message(self, *a):
            pass

    return Handler


def feed(snapshots, live: LiveScene, state: _State, record=None, log=print):
    """Add each snapshot to the scene and publish the new scene."""
    for snap in snapshots:
        live.add(snap)
        scene = live.scene()
        body = json.dumps(scene, separators=(",", ":")).encode()
        with state.lock:
            state.body = body
            state.count += 1
        if record is not None:
            record(snap)
        n_em = len(scene["emitters"]) if scene else 0
        on = sum(1 for e, r in scene["variants"]["live"]["on"].items() if r and r[-1][1] >= scene["duration"]) if scene else 0
        log(f"  {snap.player}  t+{snap.time - live.t0:7.0f} s  {len(snap.units):4d} units  {on:3d} of {n_em:3d} emitters on  "
            f"{len(snap.emissions):3d} heard  {len(body) / 1e3:6.0f} kB")


def replay(path: str, speed: float = 10.0, sleep=None):
    """Snapshots from a recording (one ``EWTB2;...`` line each), paced by their scenario times / ``speed``."""
    import time

    sleep = sleep or time.sleep
    with open(path, encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.startswith("EWTB2;")]
    prev = None
    for ln in lines:
        snap = parse(ln)
        if prev is not None and speed > 0:
            sleep(max(0.0, (snap.time - prev) / speed))
        prev = snap.time
        yield snap


def serve(inst: str | None = None, replay_file: str | None = None, port: int = 8781, receivers=None, record_file: str | None = None,
          speed: float = 10.0, page_dir: str = DOCS, log=print, db_paths=None) -> None:
    state, live = _State(), LiveScene(receivers=receivers, db_paths=db_paths, log=log)
    rec_f = open(record_file, "a", encoding="utf-8") if record_file else None

    def keep(snap):
        if rec_f is not None:
            rec_f.write(snap.raw + "\n")
            rec_f.flush()

    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", port), handler(state, page_dir))
    except OSError as e:
        raise SystemExit(f"Port {port} is already in use ({e.strerror}). Pick another with --port, for example --port {port + 1}.")
    snaps = replay(replay_file, speed) if replay_file else watch(inst)
    t = threading.Thread(target=feed, args=(snaps, live, state, keep if rec_f else None, log), daemon=True)
    t.start()
    src = replay_file or inst
    log(f"Watching {src}")
    log(f"Open http://127.0.0.1:{port}/specan/?live  (Ctrl+C stops)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        if rec_f:
            rec_f.close()
