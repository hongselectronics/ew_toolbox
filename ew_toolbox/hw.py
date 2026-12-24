"""What is installed and plugged in for the toolbox's radios, and what to do about what is not: ``ew-toolbox hw-check``.

The checks look, they do not transmit. With ``probe`` each radio found is opened and listens for a moment
(receive only, at the frequency given), which shows the driver, the USB link and the samples all work.

Radios the toolbox drives itself (:mod:`ew_toolbox.iq.sdr`): USRP B205mini-i, B206mini-i and B210 through UHD's
Python API, and the ADALM-Pluto through pyadi-iio and libiio. Receivers it reads recordings from (SigMF, raw or
WAV, :mod:`ew_toolbox.recordings`): a KrakenSDR (its own DAQ software records), and spectrum analysers such as a
Signal Hound BB60 or a Tektronix RSA306B, whose own programs export IQ. For those it only notes whether the
vendor's library is on this computer.
"""

from __future__ import annotations

import ctypes.util
import importlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

OK, INFO, FIX = "ok", "--", "!!"


@dataclass
class Check:
    status: str          # OK, INFO (nothing wrong, or not needed), FIX (something to do)
    name: str
    detail: str
    fix: str = ""

    def lines(self) -> list[str]:
        out = [f"[{self.status}] {self.name}: {self.detail}"]
        for k, line in enumerate(self.fix.splitlines()):
            out.append(("       fix: " if k == 0 else "            ") + line)
        return out


def _version(mod) -> str:
    for attr in ("__version__", "version"):
        v = getattr(mod, attr, None)
        if v:
            return ".".join(str(p) for p in v) if isinstance(v, tuple) else str(v)
    f = getattr(mod, "get_version_string", None)
    return str(f()) if callable(f) else "?"


def _import(name: str):
    try:
        return importlib.import_module(name), ""
    except Exception as exc:          # ImportError, or a driver library that fails to load
        return None, f"{type(exc).__name__}: {exc}"


def _run(cmd: list[str], timeout: float = 20.0) -> tuple[int, str]:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr)
    except FileNotFoundError:
        return -1, ""
    except subprocess.TimeoutExpired:
        return -2, ""


def _uhd_devices(uhd) -> list[dict]:
    """Devices UHD can see: its Python ``find`` if it has one, else the ``uhd_find_devices`` program."""
    find = getattr(uhd, "find", None)
    if callable(find):
        try:
            return [dict(d) if not isinstance(d, dict) else d for d in find("")]
        except Exception:
            pass
    code, text = _run(["uhd_find_devices"])
    devs, cur = [], {}
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("Device Address"):
            if cur:
                devs.append(cur)
            cur = {}
        elif ":" in line and cur is not None:
            k, v = (p.strip() for p in line.split(":", 1))
            if k in ("serial", "name", "product", "type"):
                cur[k] = v
    if cur:
        devs.append(cur)
    return devs


def _uhd_images() -> tuple[Path | None, list[str]]:
    env = os.environ.get("UHD_IMAGES_DIR")
    cands = [Path(env)] if env else []
    cands += [Path(sys.prefix) / "share" / "uhd" / "images", Path(sys.prefix) / "Library" / "share" / "uhd" / "images"]
    for d in cands:
        if d.is_dir():
            return d, sorted(p.name for p in d.glob("usrp_b2*"))
    return None, []


def check(probe: bool = False, fc: float = 915e6, fs: float = 2e6) -> list[Check]:
    """Every check, in order. ``probe`` opens each radio found and listens for 10 ms at ``fc``."""
    out = [Check(OK, "Python", f"{platform.python_version()} on {platform.system()} {platform.release()} "
                               f"({sys.executable})")]
    import matplotlib

    import ew_toolbox
    try:
        from importlib.metadata import version as _dist_version
        tb_version = _dist_version("ew-toolbox")
    except Exception:
        tb_version = getattr(ew_toolbox, "__version__", "not installed as a package")
    out.append(Check(OK, "ew_toolbox", f"{tb_version} from "
                                       f"{Path(ew_toolbox.__file__).parent}"))
    out.append(Check(OK, "NumPy / Matplotlib", f"{np.__version__} / {matplotlib.__version__}"))
    win = platform.system() == "Windows"

    # ---- UHD: B205mini-i, B206mini-i, B210
    uhd, err = _import("uhd")
    if uhd is None:
        out.append(Check(FIX, "UHD Python API (B205mini-i, B206mini-i, B210)", f"not importable ({err})",
                         'conda install -c conda-forge "uhd>=4.9"   (the B206mini-i needs 4.9 or newer)\n'
                         "then: uhd_images_downloader"))
    else:
        v = _version(uhd)
        old = v[:1].isdigit() and tuple(int(p) for p in v.split(".")[:2] if p.isdigit()) < (4, 9)
        out.append(Check(FIX if old else OK, "UHD Python API", f"version {v}",
                         'B206mini-i needs UHD 4.9: conda install -c conda-forge "uhd>=4.9"' if old else ""))
        d, imgs = _uhd_images()
        if getattr(uhd, "__fake__", False):
            pass
        elif not imgs:
            out.append(Check(FIX, "UHD FPGA images", f"none found ({d or 'no images folder'})",
                             "uhd_images_downloader   (or set UHD_IMAGES_DIR to where they are)"))
        else:
            out.append(Check(OK, "UHD FPGA images", f"{len(imgs)} B2xx files in {d}"))
        devs = _uhd_devices(uhd)
        if devs:
            for dv in devs:
                out.append(Check(OK, "USRP found", ", ".join(f"{k} {v}" for k, v in dv.items())))
        else:
            out.append(Check(FIX, "USRP found", "none",
                             "plug it into a USB 3 port (blue), wait for the LED, run uhd_find_devices\n"
                             + ("Windows: install the UHD USB driver (WinUSB) for the B2xx from Ettus's "
                                "Windows driver package" if win else
                                "Linux: install UHD's udev rules (uhd-usrp.rules) and replug")))
    # ---- libiio / pyadi-iio: ADALM-Pluto
    adi, err_a = _import("adi")
    iio, err_i = _import("iio")
    if adi is None or iio is None:
        out.append(Check(FIX, "pyadi-iio / libiio (ADALM-Pluto)",
                         f"adi: {'ok' if adi else err_a}; iio: {'ok' if iio else err_i}",
                         "conda install -c conda-forge libiio pylibiio pyadi-iio"
                         + ("\nWindows: install Analog Devices' PlutoSDR-M2k USB drivers" if win else "")))
    else:
        out.append(Check(OK, "pyadi-iio / libiio", f"adi {_version(adi)}, iio {_version(iio)}"))
        try:
            ctx = dict(iio.scan_contexts())
        except Exception as exc:
            ctx, err = {}, str(exc)
        plutos = {u: dsc for u, dsc in ctx.items() if "pluto" in dsc.lower() or "adalm" in dsc.lower()}
        if plutos:
            for u, dsc in plutos.items():
                out.append(Check(OK, "Pluto found", f"{u}  {dsc}"))
        else:
            out.append(Check(FIX, "Pluto found", "none on USB",
                             "plug it in (the USB port marked with the plug, not PWR), wait for the LED to blink\n"
                             "over its USB network link it answers at ip:192.168.2.1 (iio_info -u ip:192.168.2.1)"))
    # ---- receivers read from recordings
    out.append(Check(INFO, "KrakenSDR", "record with its own DAQ software, then ew-toolbox df-file (SigMF, .npy or "
                                        "one raw RTL-SDR file per channel)"))
    for name, libs, how in (("Signal Hound BB60 API", ("bb_api",), "export IQ from Spike, or record with its API"),
                            ("Tektronix RSA API", ("RSA_API", "RSA300API"), "export IQ from SignalVu-PC")):
        found = next((ctypes.util.find_library(lb) for lb in libs if ctypes.util.find_library(lb)), None)
        out.append(Check(INFO, name, f"{'library found: ' + found if found else 'library not found'}; the toolbox "
                                     f"reads recordings ({how}) in SigMF, raw or WAV form"))
    # ---- the recording path itself
    from . import recordings
    with tempfile.TemporaryDirectory() as tmp:
        x = (np.exp(2j * np.pi * 0.1 * np.arange(1000)) * 0.5).astype(np.complex64)
        recordings.write_sigmf(Path(tmp) / "check", np.vstack([x, x]), 1e6, 915e6, "ci16_le")
        r = recordings.read(Path(tmp) / "check.sigmf-meta")
        good = r.channels == 2 and np.max(np.abs(r.x[0] - x)) < 1e-3
    out.append(Check(OK if good else FIX, "SigMF write and read", "two-channel ci16 round trip "
                     + ("exact to 16 bits" if good else "FAILED"), "" if good else "report this as a bug"))
    # ---- listen
    if probe:
        out += _probe(out, fc, fs)
    return out


def _probe(found: list[Check], fc: float, fs: float) -> list[Check]:
    from .iq.sdr import RadioSettings, open_radio

    out = []
    targets = []
    for c in found:
        if c.status == OK and c.name == "USRP found":
            serial = next((p.split(" ", 1)[1] for p in c.detail.split(", ") if p.startswith("serial ")), "")
            product = next((p.split(" ", 1)[1] for p in c.detail.split(", ") if p.startswith("product ")), "")
            targets.append(("b210" if "B210" in product.upper() else "uhd", f"serial={serial}" if serial else None,
                            None, 2 if "B210" in product.upper() else 1))
        if c.status == OK and c.name == "Pluto found" and not any(t[0] == "pluto" for t in targets):
            targets.append(("pluto", None, c.detail.split()[0], 1))           # the first one listed
    if not targets:
        return [Check(INFO, "listen", "no radio found to open")]
    for kind, args, uri, nch in targets:
        try:
            r = open_radio(kind, uhd_args=args, pluto_uri=uri or "ip:192.168.2.1", rx_channels=nch)
            r.configure_rx(RadioSettings(fs=fs, fc=fc))
            x = r.capture_rx(int(0.01 * fs))
            rms = 20 * np.log10(np.sqrt(np.mean(np.abs(x) ** 2, axis=1)) + 1e-12)
            dc = 20 * np.log10(np.abs(x.mean(axis=1)) + 1e-12)
            clip = np.mean(np.maximum(np.abs(x.real), np.abs(x.imag)) > 0.99) * 100
            msg = (f"{r.describe()}: {x.shape[0]} x {x.shape[1]} samples at {fc / 1e6:g} MHz, level "
                   + " / ".join(f"{v:.1f}" for v in rms) + " dBFS, DC " + " / ".join(f"{v:.1f}" for v in dc)
                   + f" dBFS, {clip:.2f} % clipped, {getattr(r, 'rx_overflows', 0)} overflows")
            bad = clip > 1.0 or getattr(r, "rx_overflows", 0)
            out.append(Check(FIX if bad else OK, "listen", msg,
                             "lower the gain (clipping) or the rate, or use USB 3 (overflows)" if bad else ""))
            r.close()
        except Exception as exc:
            out.append(Check(FIX, "listen", f"{kind}: {type(exc).__name__}: {exc}",
                             "check the device opens in the vendor's own tool (uhd_usrp_probe, iio_info)"))
    return out


def report(checks: list[Check]) -> str:
    lines = []
    for c in checks:
        lines += c.lines()
    n_fix = sum(c.status == FIX for c in checks)
    lines.append(f"{n_fix} thing{'s' if n_fix != 1 else ''} to fix" if n_fix else "all good")
    return "\n".join(lines)


def which(names) -> dict:
    """Which of the vendor command-line tools are on PATH (for the hardware-day notes)."""
    return {n: shutil.which(n) for n in names}
