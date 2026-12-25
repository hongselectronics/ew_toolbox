"""KiwiSDR receivers: the public list, recording IQ through KiwiSDR's own ``kiwirecorder.py``, and reading its
WAV files with their GNSS time stamps.

**Recording.** This module doesn't speak the KiwiSDR protocol itself; it runs ``kiwirecorder.py`` from KiwiSDR's
own Python client (github.com/jks-prv/kiwiclient), which you download separately, and reads what it writes. Point
``EW_TOOLBOX_KIWICLIENT`` (or ``kiwiclient=``) at the folder that holds ``kiwirecorder.py``. ``record(...,
dry_run=True)`` returns the command without running it, to check against ``kiwirecorder.py --help``.

**The WAV format.** With ``-m iq --kiwi-wav``, each block of samples is a ``data`` chunk (16-bit I and Q,
interleaved, little-endian) preceded by a ``kiwi`` chunk of 10 bytes: a flag that changes when a fresh GNSS fix
arrives, a pad byte, then the GNSS seconds of the week and nanoseconds of the block's first sample (two unsigned
32-bit integers, little-endian). A straight line through those stamps gives the true sample rate, which differs
from the nominal one because each KiwiSDR samples from its own oscillator.

**Etiquette.** Public KiwiSDRs have a few listener slots each. :func:`record` refuses more than ``max_seconds``
(default 120), names itself as ``ew_toolbox``, and :func:`choose` skips receivers the list shows as full.
"""

from __future__ import annotations

import html
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

from .base import Capture, Receiver

PUBLIC_LIST = "http://kiwisdr.com/public/"
USER = "ew_toolbox"
NOMINAL_FS = 12000.0                    # IQ mode; "wide" KiwiSDRs give about 20250


# ------------------------------------------------------------------ WAV with GNSS time stamps
def write_kiwi_wav(path, x: np.ndarray, fs: float, t0_s: float, block: int = 512, fs_true: float | None = None,
                   jitter_s: float = 0.0, seed: int = 0) -> Path:
    """Write IQ in the KiwiSDR layout (for tests and for converting): ``block`` samples per data chunk, each with a
    ``kiwi`` chunk holding the GNSS time of its first sample, ``t0_s + start / fs_true``."""
    rng = np.random.default_rng(seed)
    fs_true = fs if fs_true is None else fs_true
    x = np.asarray(x)
    scale = 32767 / max(1e-12, float(np.max(np.abs(np.r_[x.real, x.imag]))))
    iq = np.empty(2 * len(x), "<i2")
    iq[0::2] = np.round(x.real * scale)
    iq[1::2] = np.round(x.imag * scale)
    body = bytearray()
    body += b"fmt " + struct.pack("<IHHIIHH", 16, 1, 2, int(round(fs)), int(round(fs)) * 4, 4, 16)
    for k, a in enumerate(range(0, len(x), block)):
        t = t0_s + a / fs_true + (rng.normal(0, jitter_s) if jitter_s else 0.0)
        sec = int(math.floor(t))
        nsec = int(round((t - sec) * 1e9))
        if nsec >= 1_000_000_000:
            sec, nsec = sec + 1, nsec - 1_000_000_000
        body += b"kiwi" + struct.pack("<IBBII", 10, k & 1, 0, sec, nsec)
        chunk = iq[2 * a:2 * min(a + block, len(x))].tobytes()
        body += b"data" + struct.pack("<I", len(chunk)) + chunk
    p = Path(path)
    p.write_bytes(b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WAVE" + bytes(body))
    return p


def is_kiwi_wav(path) -> bool:
    """Does this WAV carry KiwiSDR ``kiwi`` time-stamp chunks?"""
    try:
        with open(path, "rb") as f:
            head = f.read(1 << 16)
    except OSError:
        return False
    return head[:4] == b"RIFF" and head[8:12] == b"WAVE" and b"kiwi" in head


def read_kiwi_wav(path, receiver: Receiver | None = None, tuned_hz: float | None = None) -> Capture:
    """Samples and GNSS time stamps from a ``kiwirecorder.py -m iq --kiwi-wav`` file. The tuning, if not given, is
    taken from the file name (``20250616T212634Z_2500000_iq.wav``: the frequency in Hz after the time)."""
    raw = Path(path).read_bytes()
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"{path}: not a WAV file")
    i, fs, chans = 12, NOMINAL_FS, 2
    parts, starts, stamps, n = [], [], [], 0
    pending = None
    while i + 8 <= len(raw):
        cid, size = raw[i:i + 4], struct.unpack("<I", raw[i + 4:i + 8])[0]
        body = raw[i + 8:i + 8 + size]
        if cid == b"fmt ":
            _, chans, rate = struct.unpack("<HHI", body[:8])
            fs = float(rate)
        elif cid == b"kiwi" and size >= 10:
            _, _, sec, nsec = struct.unpack("<BBII", body[:10])
            pending = sec + nsec * 1e-9
        elif cid == b"data":
            a = np.frombuffer(body[: len(body) // 4 * 4], "<i2").astype(np.float32) / 32768.0
            if chans == 2:
                a = a[0::2] + 1j * a[1::2]
            if pending is not None:
                starts.append(n)
                stamps.append(pending)
                pending = None
            parts.append(a.astype(np.complex64))
            n += len(a)
        i += 8 + size + (size & 1)
    x = np.concatenate(parts) if parts else np.zeros(0, np.complex64)
    if tuned_hz is None:
        m = re.search(r"_(\d{4,})_", Path(path).name)
        tuned_hz = float(m.group(1)) if m else 0.0
    cap = Capture(x, fs, tuned_hz, receiver, np.array(starts, int), np.array(stamps), source=str(path))
    _fit_timing(cap)
    return cap


def _fit_timing(cap: Capture) -> None:
    """A straight line through (sample index, GNSS time): the true rate, the time of sample 0, the scatter. Week
    roll-overs are unwrapped; stamps that sit far off the line (a stale fix) are dropped."""
    if cap.times_s.size < 2:
        return
    t = np.unwrap(cap.times_s, period=604800.0)
    k = cap.block_starts.astype(float)
    keep = np.ones(t.size, bool)
    for _ in range(3):
        A = np.vstack([np.ones(keep.sum()), k[keep]]).T
        (t0, dt), *_ = np.linalg.lstsq(A, t[keep], rcond=None)
        res = t - (t0 + dt * k)
        s = 1.4826 * np.median(np.abs(res[keep])) + 1e-7
        keep = np.abs(res) < 5 * s
    cap.t0_s, cap.fs_measured = float(t0), float(1 / dt)
    cap.timing_rms_s = float(np.sqrt(np.mean(res[keep] ** 2)))
    cap.times_s = t


# ------------------------------------------------------------------ the public list
_FIELD = re.compile(r"<!--\s*([a-z_]+)=(.*?)\s*-->", re.S)


def parse_public_list(text: str) -> list:
    """Receivers from the public list's HTML (kiwisdr.com/public), whose entries carry their details in comments
    such as ``<!-- name=... -->``, ``<!-- gps=(52.1, 4.3) -->``, ``<!-- users=1 -->``, ``<!-- users_max=4 -->``,
    ``<!-- url=http://host:8073 -->`` and ``<!-- bands=0-30000000 -->``. Entries without an address are skipped.
    (The list's layout can change; if it does, give receivers by hand: :func:`receiver_from`.)"""
    out, cur = [], {}

    def flush():
        if cur.get("url"):
            out.append(_receiver(cur))

    for key, val in _FIELD.findall(text):
        val = html.unescape(val.strip())
        if key in cur and key in ("name", "url"):        # a new entry starts when a field comes round again
            flush()
            cur = {}
        cur[key] = val
    flush()
    return out


def _receiver(f: dict) -> Receiver:
    host, port = _host_port(f.get("url", ""))
    lat = lon = math.nan
    m = re.search(r"\(?\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\)?", f.get("gps", ""))
    if m:
        lat, lon = float(m.group(1)), float(m.group(2))
    lo, hi = 0.0, 30.0
    b = re.match(r"\s*(\d+)\s*-\s*(\d+)", f.get("bands", ""))
    if b:
        lo, hi = int(b.group(1)) / 1e6, int(b.group(2)) / 1e6
    gps_ok = bool(re.search(r"\d", f.get("fixes_hour", f.get("tdoa_id", "")))) or "gps" in f.get("sdr_hw", "").lower()

    def num(key):
        try:
            return int(re.sub(r"[^\d-]", "", f.get(key, "")) or -1)
        except ValueError:
            return -1
    return Receiver(name=f.get("name", host), host=host, port=port, lat=lat, lon=lon, users=num("users"),
                    users_max=num("users_max"), mhz=(lo, hi), antenna=f.get("antenna", ""), gps=gps_ok,
                    url=f.get("url", ""), extra={k: v for k, v in f.items() if k not in ("name", "url", "gps")})


def _host_port(url: str) -> tuple:
    m = re.match(r"(?:\w+://)?([^/:]+)(?::(\d+))?", url.strip())
    if not m:
        return "", 0
    return m.group(1), int(m.group(2) or 8073)


def receiver_from(text: str) -> Receiver:
    """A receiver given by hand: ``host:port``, or ``host:port,lat,lon[,name]``."""
    parts = [p.strip() for p in text.split(",")]
    host, port = _host_port(parts[0])
    lat = float(parts[1]) if len(parts) > 2 else math.nan
    lon = float(parts[2]) if len(parts) > 2 else math.nan
    name = parts[3] if len(parts) > 3 else host
    return Receiver(name=name, host=host, port=port, lat=lat, lon=lon, gps=True)


def fetch_public_list(url: str = PUBLIC_LIST, timeout: float = 20.0, cache: Path | None = None,
                      max_age_s: float = 3600.0) -> list:
    """The public list, fetched (on your own computer: it needs the internet) and cached for an hour."""
    cache = cache or Path("~/.ew_toolbox/kiwisdr_public.html").expanduser()
    if cache.exists() and time.time() - cache.stat().st_mtime < max_age_s:
        return parse_public_list(cache.read_text(encoding="utf-8", errors="replace"))
    req = urllib.request.Request(url, headers={"User-Agent": f"{USER} (github.com/hongselectronics/ew_toolbox)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        text = r.read().decode("utf-8", errors="replace")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(text, encoding="utf-8")
    return parse_public_list(text)


def distance_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    c = math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl)
    return 6371.0 * math.acos(max(-1.0, min(1.0, c)))


def choose(receivers: list, freq_hz: float, n: int = 6, near: tuple | None = None, gps: bool = True,
           min_spacing_km: float = 500.0) -> list:
    """Up to ``n`` receivers for a frequency: free, covering it, with GNSS time if ``gps``, and spread out (at least
    ``min_spacing_km`` apart, nearest to ``near`` first when given, else as listed)."""
    ok = [r for r in receivers if r.free and r.covers(freq_hz) and np.isfinite(r.lat) and (r.gps or not gps)]
    if near is not None:
        ok.sort(key=lambda r: distance_km(near[0], near[1], r.lat, r.lon))
    out = []
    for r in ok:
        if all(distance_km(r.lat, r.lon, o.lat, o.lon) >= min_spacing_km for o in out):
            out.append(r)
        if len(out) >= n:
            break
    return out


# ------------------------------------------------------------------ recording through kiwirecorder.py
def find_kiwirecorder(kiwiclient: str | os.PathLike | None = None) -> Path | None:
    for c in [kiwiclient, os.environ.get("EW_TOOLBOX_KIWICLIENT")]:
        if c:
            p = Path(c).expanduser()
            p = p / "kiwirecorder.py" if p.is_dir() else p
            if p.exists():
                return p
    w = shutil.which("kiwirecorder.py")
    return Path(w) if w else None


def record_command(receivers: list, freq_hz: float, seconds: float, outdir, kiwiclient=None,
                   passband_hz: tuple = (-6000.0, 6000.0), user: str = USER, password: str = "") -> list:
    """The ``kiwirecorder.py`` command that records IQ with GNSS time stamps from all ``receivers`` at once (one
    process, so the recordings start together)."""
    kr = find_kiwirecorder(kiwiclient)
    if kr is None:
        raise FileNotFoundError("kiwirecorder.py not found: download KiwiSDR's client (github.com/jks-prv/kiwiclient) "
                                "and set EW_TOOLBOX_KIWICLIENT to its folder")
    hosts = ",".join(r.host for r in receivers)
    ports = ",".join(str(r.port or 8073) for r in receivers)
    stations = ",".join(re.sub(r"[^A-Za-z0-9]+", "", r.name)[:16] or r.host for r in receivers)
    cmd = [sys.executable, str(kr), f"--server-host={hosts}", f"--server-port={ports}", f"--freq={freq_hz / 1e3:.3f}",
           "--modulation=iq", f"--lp-cutoff={passband_hz[0]:.0f}", f"--hp-cutoff={passband_hz[1]:.0f}",
           "--kiwi-wav", f"--station={stations}", f"--user={user}", f"--tlimit={seconds:g}", f"--dir={outdir}",
           "--quiet"]
    if password:
        cmd.append(f"--password={password}")
    return cmd


def record(receivers: list, freq_hz: float, seconds: float = 30.0, outdir=".", kiwiclient=None,
           max_seconds: float = 120.0, dry_run: bool = False, timeout_s: float | None = None, **kw):
    """Record ``seconds`` of IQ at ``freq_hz`` from each receiver (at once) and read the files back as captures.
    ``dry_run`` returns the command instead. Receivers the list shows as full are skipped."""
    if seconds > max_seconds:
        raise ValueError(f"{seconds} s is more than {max_seconds} s: public receivers are shared, keep it short")
    use = [r for r in receivers if r.free]
    if not use:
        raise RuntimeError("every receiver given is full")
    outdir = Path(outdir)
    cmd = record_command(use, freq_hz, seconds, outdir, kiwiclient, **kw)
    if dry_run:
        return cmd
    outdir.mkdir(parents=True, exist_ok=True)
    before = set(outdir.glob("*.wav"))
    subprocess.run(cmd, check=True, timeout=timeout_s or seconds + 60)
    caps = []
    for f in sorted(set(outdir.glob("*.wav")) - before):
        r = next((r for r in use if re.sub(r"[^A-Za-z0-9]+", "", r.name)[:16] in f.name), None)
        caps.append(read_kiwi_wav(f, receiver=r, tuned_hz=freq_hz))
    return caps
