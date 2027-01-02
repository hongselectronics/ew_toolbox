"""What the browser lab calls in Pyodide: make or load a signal, show its spectrum, name it, read it, run a command
or a snippet. Plain CPython runs it too (tests/test_lab.py), so everything here is tested off the browser.

Results are dicts of text and pictures (PNG as base64), which the page's worker passes back as they are.
"""

from __future__ import annotations

import base64
import contextlib
import io
import os
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("EW_LAB_DIR", tempfile.gettempdir())) / "ew_lab"
WORK.mkdir(parents=True, exist_ok=True)
STATE = {"x": None, "fs": None, "name": None}
NS: dict = {}                                   # the snippet runner's namespace, kept between runs


def _mpl():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception:                           # the lab still names and reads signals without figures
        return None


def info() -> dict:
    plt = _mpl()
    return {"python": sys.version.split()[0], "numpy": np.__version__,
            "matplotlib": None if plt is None else __import__("matplotlib").__version__}


def _figures() -> list:
    plt = _mpl()
    if plt is None:
        return []
    out = []
    for n in plt.get_fignums():
        buf = io.BytesIO()
        plt.figure(n).savefig(buf, format="png", dpi=100, bbox_inches="tight")
        out.append(base64.b64encode(buf.getvalue()).decode())
    plt.close("all")
    return out


@contextlib.contextmanager
def _captured():
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        yield out, err


def modes() -> list:
    from ew_toolbox.modclass import modes as M
    return [{"key": m.key, "name": m.name, "group": m.group} for m in M.LIBRARY]


def spectrum(points: int = 600) -> dict:
    """The current signal's power spectrum, averaged and thinned to ``points`` for drawing: Hz and dB."""
    x, fs = STATE["x"], STATE["fs"]
    nfft = 1 << int(np.clip(np.log2(max(len(x) // 16, 256)), 8, 14))
    k = max(1, len(x) // nfft)
    w = np.hanning(nfft)
    p = np.zeros(nfft)
    for i in range(k):
        seg = x[i * nfft:(i + 1) * nfft]
        if len(seg) < nfft:
            break
        p += np.abs(np.fft.fft(seg * w)) ** 2
    p = np.fft.fftshift(p) + 1e-30
    f = np.fft.fftshift(np.fft.fftfreq(nfft, 1 / fs))
    step = max(1, nfft // points)
    n = nfft // step * step
    db = 10 * np.log10(p[:n].reshape(-1, step).mean(axis=1))
    fr = f[:n].reshape(-1, step).mean(axis=1)
    return {"f": [round(float(v), 2) for v in fr], "db": [round(float(v), 2) for v in db - db.max()],
            "fs": float(fs), "n": int(len(x)), "seconds": round(len(x) / fs, 3), "name": STATE["name"]}


def make(key: str, snr_db: float = 15.0, channel: str | None = None, seed: int = 1) -> dict:
    """A test signal of one mode, kept as the current signal."""
    from ew_toolbox.modclass import modes as M
    x, fs, truth = M.make(key, float(snr_db), np.random.default_rng(int(seed)), channel=channel or None)
    STATE.update(x=np.asarray(x, complex), fs=float(fs),
                 name=f"{M.BY_KEY[key].name}, {snr_db:g} dB" + (f", {channel} channel" if channel else ""))
    return spectrum()


def load(path: str) -> dict:
    """A recording (WAV: IQ or mono audio; SigMF; raw with its sample rate in the name) as the current signal."""
    from ew_toolbox import recordings
    rec = recordings.read(path)
    if not rec.sample_rate:
        raise ValueError("the file does not give its sample rate")
    x = np.asarray(rec.x[0], complex)
    if len(x) > 30 * rec.sample_rate:                       # the namer looks at a few seconds; keep it quick
        x = x[: int(30 * rec.sample_rate)]
    STATE.update(x=x, fs=float(rec.sample_rate), name=f"{Path(path).name} ({rec.datatype})")
    return spectrum()


def _box(centre_hz, width_hz):
    x, fs = STATE["x"], STATE["fs"]
    if x is None:
        raise ValueError("make or load a signal first")
    if width_hz:
        from ew_toolbox.modclass import identify as I
        return I.cut(x, fs, float(centre_hz or 0.0), float(width_hz))
    return x, fs


def analyse(action: str, centre_hz: float | None = None, width_hz: float | None = None) -> dict:
    """Run one tool on the current signal, or on the band chosen in the spectrum: mode, bits, identify or cyclic."""
    try:
        with _captured() as (out, err):
            x, fs = _box(centre_hz, width_hz)
            if action == "mode":
                from ew_toolbox.modclass import modes as M
                print(M.name(x, fs).summary())
            elif action == "bits":
                from ew_toolbox.modclass import bits as B
                r = B.read(x, fs)
                print(r.summary())
                plt = _mpl()
                if plt is not None and getattr(r, "demod", None) is not None and len(r.demod.soft):
                    dm = r.demod
                    n = min(len(dm.soft), dm.os * 80)
                    fig, ax = plt.subplots(figsize=(10, 3))
                    ax.plot(np.arange(n) / dm.os, dm.soft[:n], color="#1c7ed6", lw=0.9)
                    p0, _ = B._clock(dm.soft, dm.os)
                    ax.plot(np.arange(p0, n, dm.os) / dm.os, dm.soft[p0:n:dm.os], "o", color="#e03131", ms=3)
                    ax.axhline(0, color="0.6", lw=0.6)
                    ax.set_xlabel("bits")
                    ax.set_title("The demodulated signal, and where each bit is read", fontsize=10, loc="left")
            elif action == "identify":
                from ew_toolbox.modclass import identify as I
                print(I.identify(x, fs).summary())
            elif action == "cyclic":
                from ew_toolbox.modclass import cyclo as C
                print(C.features(x, fs).summary())
                if _mpl() is not None:
                    C.figure(x, fs, STATE["name"] or "")
            else:
                raise ValueError(f"unknown action {action!r}")
        return {"ok": True, "text": out.getvalue() + err.getvalue(), "images": _figures()}
    except Exception as e:
        return {"ok": False, "text": f"{type(e).__name__}: {e}", "images": _figures()}


def command(argv: list) -> dict:
    """Run ``ew-toolbox`` with ``argv`` (without the program name) in a fresh folder; return what it printed and
    the pictures it wrote."""
    from ew_toolbox import cli
    d = Path(tempfile.mkdtemp(dir=WORK))
    old_argv, old_cwd = sys.argv, os.getcwd()
    code = 0
    with _captured() as (out, err):
        try:
            os.chdir(d)
            sys.argv = ["ew-toolbox", *argv]
            cli.main()
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
            if e.code not in (None, 0) and not isinstance(e.code, int):
                print(e.code, file=sys.stderr)
        except Exception:
            code = 1
            traceback.print_exc()
        finally:
            sys.argv = old_argv
            os.chdir(old_cwd)
    images = [{"name": p.name, "png": base64.b64encode(p.read_bytes()).decode()}
              for p in sorted(d.rglob("*.png"))]
    return {"ok": code == 0, "text": out.getvalue() + err.getvalue(), "images": images, "figures": _figures()}


def reset() -> dict:
    """Forget every variable the snippets made, close their figures, and start them in a fresh folder."""
    NS.clear()
    plt = _mpl()
    if plt is not None:
        plt.close("all")
    os.chdir(tempfile.mkdtemp(dir=WORK))
    return {"ok": True}


def run(code: str) -> dict:
    """Run a snippet in a namespace kept between runs; return what it printed and its open figures."""
    import warnings
    warnings.filterwarnings("ignore", message=".*non-interactive.*")     # plt.show() under Agg
    warnings.filterwarnings("ignore", message=".*FigureCanvasAgg.*")
    NS.setdefault("__name__", "__main__")
    NS.setdefault("np", np)
    if STATE["x"] is not None:
        NS["x"], NS["fs"] = STATE["x"], STATE["fs"]
    ok = True
    with _captured() as (out, err):
        try:
            exec(compile(code, "<lab>", "exec"), NS)
        except SystemExit:
            pass
        except Exception:
            ok = False
            traceback.print_exc()
    return {"ok": ok, "text": out.getvalue() + err.getvalue(), "images": _figures()}
