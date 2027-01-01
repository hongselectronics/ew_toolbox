"""Read and write IQ recordings: SigMF, raw sample files, and two-channel IQ WAV.

The toolbox's estimators take complex NumPy arrays; this module turns what a receiver saved into one, with the
sample rate and centre frequency when the file says them. Nothing here talks to a radio.

* **SigMF** (``.sigmf-meta`` with ``.sigmf-data``): the open standard most SDR tools can write. Data types
  ``cf32_le``, ``cf64_le``, ``ci32_le``, ``ci16_le``, ``ci8``, ``cu8`` (and their big-endian ``_be`` forms where
  they have one); several channels interleaved sample by sample (``core:num_channels``); the first capture's
  frequency. :func:`write_sigmf` writes the same, so simulations can be shared with other tools.
* **Raw files**, by extension or by ``fmt``: ``.cfile``/``.fc32``/``.cf32`` (complex float32, GNU Radio),
  ``.cs16``/``.sc16`` (interleaved int16, UHD's ``rx_samples_to_file`` default "short"), ``.cs8`` (int8, HackRF),
  ``.cu8`` (uint8 centred on 127.5, RTL-SDR).
* **IQ WAV**: two-channel 16-bit PCM WAV with I left and Q right, as SDR# and similar programs record baseband.

Integer samples are scaled to about +-1.

The SigMF specification: https://github.com/sigmf/SigMF (core namespace, v1.x).
"""

from __future__ import annotations

import json
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

RAW_FORMATS = {
    ".cfile": "cf32_le", ".fc32": "cf32_le", ".cf32": "cf32_le", ".fc64": "cf64_le",
    ".cs16": "ci16_le", ".sc16": "ci16_le", ".cs8": "ci8", ".sc8": "ci8", ".cu8": "cu8",
}

_TYPES = {  # SigMF datatype: (numpy component type, scale to about 1, offset)
    "cf32": (np.float32, 1.0, 0.0), "cf64": (np.float64, 1.0, 0.0),
    "ci32": (np.int32, 2.0 ** 31, 0.0), "ci16": (np.int16, 32768.0, 0.0), "ci8": (np.int8, 128.0, 0.0),
    "cu8": (np.uint8, 127.5, 127.5), "cu16": (np.uint16, 32767.5, 32767.5),
}


@dataclass
class Recording:
    """Samples ``(channels, samples)`` with what the file said about them (``None`` where it did not)."""

    x: np.ndarray
    sample_rate: float | None = None
    center_freq: float | None = None
    datatype: str = "cf32_le"
    source: str = ""
    annotations: list = field(default_factory=list)

    @property
    def channels(self) -> int:
        return self.x.shape[0]

    @property
    def samples(self) -> int:
        return self.x.shape[1]

    def describe(self) -> str:
        rate = f"{self.sample_rate / 1e6:g} MS/s" if self.sample_rate else "sample rate unknown"
        freq = f"centre {self.center_freq / 1e6:g} MHz" if self.center_freq else "centre frequency unknown"
        dur = f", {self.samples / self.sample_rate:.4g} s" if self.sample_rate else ""
        power = 10 * np.log10(np.mean(np.abs(self.x) ** 2, axis=1) + 1e-30)
        return (f"{self.source}: {self.channels} channel{'s' if self.channels > 1 else ''} x {self.samples} samples "
                f"({self.datatype}), {rate}, {freq}{dur}; mean power " + ", ".join(f"{p:.1f}" for p in power) + " dBFS")


def _dtype(datatype: str):
    base = datatype.split("_")[0]
    if base not in _TYPES:
        raise ValueError(f"unsupported datatype {datatype!r}; supported: complex {', '.join(sorted(_TYPES))}")
    comp, scale, offset = _TYPES[base]
    dt = np.dtype(comp)
    if datatype.endswith("_be"):
        dt = dt.newbyteorder(">")
    elif dt.itemsize > 1:
        dt = dt.newbyteorder("<")
    return dt, scale, offset


def decode(raw: bytes | np.ndarray, datatype: str, channels: int = 1) -> np.ndarray:
    """Interleaved I/Q of ``datatype`` (SigMF names) to complex64 ``(channels, samples)``; channels interleaved sample
    by sample."""
    dt, scale, offset = _dtype(datatype)
    a = np.frombuffer(raw, dtype=dt) if isinstance(raw, (bytes, bytearray)) else np.asarray(raw).view(dt).ravel()
    a = a[: len(a) // (2 * channels) * 2 * channels].astype(np.float64)
    z = ((a[0::2] - offset) + 1j * (a[1::2] - offset)) / scale
    return z.reshape(-1, channels).T.astype(np.complex64)


def encode(x, datatype: str) -> bytes:
    """``(channels, samples)`` complex to interleaved bytes of ``datatype`` (integers rounded and clipped)."""
    x = np.atleast_2d(np.asarray(x))
    dt, scale, offset = _dtype(datatype)
    z = x.T.ravel()
    q = np.empty(2 * len(z))
    q[0::2], q[1::2] = z.real, z.imag
    q = q * scale + offset
    if np.issubdtype(dt, np.integer):
        info = np.iinfo(dt)
        q = np.clip(np.round(q), info.min, info.max)
    return q.astype(dt).tobytes()


def _meta_path(path: Path) -> Path:
    if path.suffix == ".sigmf-meta":
        return path
    if path.suffix == ".sigmf-data":
        return path.with_suffix(".sigmf-meta")
    return path.with_name(path.name + ".sigmf-meta") if not path.name.endswith(".sigmf") else path.with_suffix(".sigmf-meta")


def read_sigmf(path, samples: int | None = None, offset: int = 0) -> Recording:
    """A SigMF recording, given its ``.sigmf-meta`` or ``.sigmf-data`` path (or the base name)."""
    path = Path(path)
    meta_path = _meta_path(path)
    meta = json.loads(meta_path.read_text())
    glob = meta.get("global", {})
    datatype = glob.get("core:datatype")
    if not datatype:
        raise ValueError(f"{meta_path}: no core:datatype")
    if not datatype.startswith("c"):
        raise ValueError(f"{meta_path}: {datatype} is real-valued; only complex recordings are read")
    channels = int(glob.get("core:num_channels", 1))
    dt, _, _ = _dtype(datatype)
    frame = 2 * dt.itemsize * channels
    data_path = meta_path.with_suffix(".sigmf-data")
    count = -1 if samples is None else samples * frame
    with open(data_path, "rb") as fh:
        fh.seek(offset * frame)
        raw = fh.read(count if count >= 0 else -1)
    caps = meta.get("captures", [])
    freq = caps[0].get("core:frequency") if caps else None
    return Recording(decode(raw, datatype, channels), glob.get("core:sample_rate"), freq, datatype, str(data_path),
                     meta.get("annotations", []))


def write_sigmf(base, x, sample_rate: float, center_freq: float | None = None, datatype: str = "cf32_le",
                description: str = "", annotations=None, hw: str = "", datetime_utc: str = "",
                extra: dict | None = None) -> tuple[Path, Path]:
    """Write ``<base>.sigmf-data`` and ``<base>.sigmf-meta``; returns both paths. ``hw`` (``core:hw``) names the
    receiver, ``datetime_utc`` (``core:datetime``, ISO 8601) the capture's start, and ``extra`` adds global
    fields of its own namespace (such as ``"ew_toolbox:gain_db"``)."""
    base = Path(base)
    if base.suffix in (".sigmf-meta", ".sigmf-data"):
        base = base.with_suffix("")
    x = np.atleast_2d(np.asarray(x))
    data_path, meta_path = base.with_suffix(".sigmf-data"), base.with_suffix(".sigmf-meta")
    data_path.write_bytes(encode(x, datatype))
    glob = {"core:datatype": datatype, "core:sample_rate": float(sample_rate), "core:version": "1.0.0",
            "core:recorder": "ew_toolbox"}
    if x.shape[0] > 1:
        glob["core:num_channels"] = int(x.shape[0])
    if description:
        glob["core:description"] = description
    if hw:
        glob["core:hw"] = hw
    if extra:
        glob.update(extra)
    cap = {"core:sample_start": 0}
    if datetime_utc:
        cap["core:datetime"] = datetime_utc
    if center_freq is not None:
        cap["core:frequency"] = float(center_freq)
    meta = {"global": glob, "captures": [cap], "annotations": list(annotations or [])}
    meta_path.write_text(json.dumps(meta, indent=2))
    return data_path, meta_path


def read_raw(path, fmt: str | None = None, channels: int = 1, sample_rate: float | None = None,
             center_freq: float | None = None, samples: int | None = None, offset: int = 0) -> Recording:
    """A headerless sample file. ``fmt`` is a SigMF datatype name or taken from the extension (see module notes)."""
    path = Path(path)
    datatype = fmt or RAW_FORMATS.get(path.suffix.lower())
    if datatype is None:
        raise ValueError(f"{path}: unknown extension {path.suffix!r}; give fmt= one of {sorted(set(RAW_FORMATS.values()))}")
    dt, _, _ = _dtype(datatype)
    frame = 2 * dt.itemsize * channels
    with open(path, "rb") as fh:
        fh.seek(offset * frame)
        raw = fh.read(-1 if samples is None else samples * frame)
    return Recording(decode(raw, datatype, channels), sample_rate, center_freq, datatype, str(path))


def _pcm(raw: bytes, width: int) -> np.ndarray:
    """Little-endian PCM samples of 1 to 4 bytes as floats in -1..1 (8-bit WAV is unsigned)."""
    if width == 1:
        return (np.frombuffer(raw, np.uint8).astype(np.float64) - 128.0) / 128.0
    if width == 2:
        return np.frombuffer(raw, "<i2").astype(np.float64) / 32768.0
    if width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        return np.where(v >= 1 << 23, v - (1 << 24), v).astype(np.float64) / float(1 << 23)
    if width == 4:
        return np.frombuffer(raw, "<i4").astype(np.float64) / float(1 << 31)
    raise ValueError(f"{width}-byte WAV samples are not supported")


def analytic(x) -> np.ndarray:
    """The analytic signal of a real one: its positive frequencies doubled, its negative ones removed. A receiver's
    audio (USB, say) becomes a complex box with the signal at its audio frequency."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    X = np.fft.fft(x)
    h = np.zeros(n)
    h[0] = 1.0
    if n % 2 == 0:
        h[n // 2] = 1.0
        h[1:n // 2] = 2.0
    else:
        h[1:(n + 1) // 2] = 2.0
    return np.fft.ifft(X * h)


def read_wav(path, samples: int | None = None, offset: int = 0) -> Recording:
    """PCM WAV, 8 to 32 bits. Two channels are IQ (I left, Q right) and the WAV rate is the IQ sample rate. One
    channel is a receiver's audio, real, and is returned as its analytic signal (see :func:`analytic`), so a signal
    at 1500 Hz in the audio sits at +1500 Hz in the box."""
    path = Path(path)
    with wave.open(str(path), "rb") as w:
        ch, width = w.getnchannels(), w.getsampwidth()
        if ch not in (1, 2):
            raise ValueError(f"{path}: expected 1 channel (audio) or 2 (IQ), found {ch}")
        rate = w.getframerate()
        w.setpos(offset)
        raw = w.readframes(w.getnframes() - offset if samples is None else samples)
    if ch == 2 and width == 2:
        return Recording(decode(raw, "ci16_le"), float(rate), None, "ci16_le (wav)", str(path))
    v = _pcm(raw, width)
    if ch == 2:
        v = v.reshape(-1, 2)
        return Recording(np.atleast_2d(v[:, 0] + 1j * v[:, 1]).astype(np.complex64), float(rate), None,
                         f"ci{8 * width}_le (wav)",
                         str(path))
    return Recording(np.atleast_2d(analytic(v)).astype(np.complex64), float(rate), None,
                     f"real {8 * width}-bit audio (wav)", str(path))


def write_wav(path, x, sample_rate: float) -> Path:
    """Write one channel of complex samples as a two-channel 16-bit IQ WAV."""
    path = Path(path)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(int(round(sample_rate)))
        w.writeframes(encode(np.atleast_2d(x)[:1], "ci16_le"))
    return path


def read(path, **kw) -> Recording:
    """Any of the above, chosen by the file name: SigMF, WAV or a raw extension. Keyword arguments that do not apply
    to the file's kind (``fmt`` and ``channels`` for SigMF, say) are ignored; ``None`` values are dropped."""
    p = Path(path)
    name = p.name
    if name.endswith((".sigmf-meta", ".sigmf-data")) or Path(str(p) + ".sigmf-meta").exists():
        allowed = {k: v for k, v in kw.items() if k in ("samples", "offset")}
        return read_sigmf(p, **allowed)
    if p.suffix.lower() == ".wav":
        allowed = {k: v for k, v in kw.items() if k in ("samples", "offset")}
        rec = read_wav(p, **allowed)
        if kw.get("center_freq") is not None:
            rec.center_freq = kw["center_freq"]
        return rec
    kw = {k: v for k, v in kw.items() if v is not None}
    return read_raw(p, **kw)
