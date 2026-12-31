"""SpyServer receivers: Airspy's public directory, and full-band IQ over the network with our own client.

SpyServer is Airspy's streaming server for Airspy and RTL-SDR radios. Unlike a KiwiSDR, which sends one tuned
channel, it sends IQ of up to several megahertz of band, which is what the [band buffer](../search/retro.py) and
the signal identifier need. Airspy keeps a public directory of servers (about 220 at the end of 2026), with each
server's position, radio, frequency range, maximum IQ rate and whether a guest may tune it.

**The protocol** (as Airspy's SDR# and other open clients speak it; this client is written from that description,
with no code taken from any other client). Everything is little-endian 32-bit words over TCP:

* A command is ``[type, body length, body]``. HELLO (0) carries the protocol version and the client's name; SET
  (2) carries a setting and its value.
* A message from the server is a 20-byte header ``[protocol, message type, stream type, sequence, body size]`` and a
  body. DEVICE_INFO (0) gives the radio (type, serial, maximum sample rate and bandwidth, decimation stages, gain,
  frequency range, ADC bits, minimum IQ decimation, whether 8-bit IQ is forced); CLIENT_SYNC (1) whether this client
  may tune, and the current frequencies; 100 to 103 are IQ in unsigned 8-bit, 16-bit, 24-bit or float samples.
* After HELLO the client sets the streaming mode (IQ only), the IQ format, frequency and decimation (the IQ rate is
  the radio's maximum over two to that power), then enables streaming. Sequence numbers show lost messages.

**Etiquette.** Public servers have a few slots and their owners' bandwidth. :func:`SpyServerClient.capture` refuses
more than ``max_seconds`` (default 60), names itself as ``ew_toolbox``, never retunes a server that doesn't allow
guests to, and :func:`choose` skips full servers.

The sandbox this was written in can't reach the internet, so the client has been tested against
:class:`FakeSpyServer`, a local server speaking the same protocol, and not yet against a real one.
"""

from __future__ import annotations

import json
import math
import select
import socket
import struct
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .base import Capture, Receiver

DIRECTORY = "https://airspy.com/directory/status.json"
PROTOCOL_VERSION = (2 << 24) | (0 << 16) | 1700          # 2.0.1700
CLIENT_NAME = "ew_toolbox"

CMD_HELLO, CMD_GET, CMD_SET, CMD_PING = 0, 1, 2, 3
MSG_DEVICE_INFO, MSG_CLIENT_SYNC, MSG_PONG, MSG_READ_SETTING = 0, 1, 2, 3
MSG_IQ = {100: "uint8", 101: "int16", 102: "int24", 103: "float32"}
SET_STREAMING_MODE, SET_STREAMING_ENABLED, SET_GAIN = 0, 1, 2
SET_IQ_FORMAT, SET_IQ_FREQUENCY, SET_IQ_DECIMATION, SET_IQ_DIGITAL_GAIN = 100, 101, 102, 103
MODE_IQ_ONLY = 1
FORMATS = {"uint8": 1, "int16": 2, "int24": 3, "float32": 4}
DEVICES = {0: "none", 1: "Airspy R2/Mini", 2: "Airspy HF+", 3: "RTL-SDR"}


# ------------------------------------------------------------------ the public directory

def parse_directory(text: str) -> list:
    """Receivers from the directory's JSON (``{"servers": [...]}``)."""
    data = json.loads(text)
    servers = data.get("servers", data) if isinstance(data, dict) else data
    out = []
    for s in servers:
        if not s.get("online", True):
            continue
        host = s.get("streamingHost4") or s.get("streamingHost") or ""
        loc = s.get("antennaLocation") or {}
        lo, hi = float(s.get("minimumFrequency", 0)), float(s.get("maximumFrequency", 0))
        desc = (s.get("generalDescription") or "").strip()
        name = desc if desc and desc != "no description" else f"{s.get('deviceType', 'SpyServer')} {host}"
        out.append(Receiver(
            name=name[:60], host=host, port=int(s.get("streamingPort", 5555)),
            lat=float(loc.get("lat", math.nan)), lon=float(loc.get("long", math.nan)), kind="spyserver",
            users=int(s.get("currentClientCount", -1)), users_max=int(s.get("maxClients", -1)),
            mhz=(lo / 1e6, hi / 1e6), antenna=s.get("antennaType", "") or "", gps=False,
            url=f"sdr://{host}:{int(s.get('streamingPort', 5555))}",
            extra={"device": s.get("deviceType", ""), "max_iq_rate": float(s.get("maximumIQSampleRate", 0)),
                   "max_bandwidth": float(s.get("maximumStreamedBandwidth", 0)),
                   "tunable": bool(s.get("fullControlAllowed", False)),
                   "centre_hz": float(s.get("currentCenterFrequency", 0)), "version": s.get("serverVersion", "")}))
    return out


def fetch_directory(url: str = DIRECTORY, timeout: float = 20.0, cache: Path | None = None,
                    max_age_s: float = 3600.0) -> list:
    """The public directory, from ``cache`` if it is younger than ``max_age_s``."""
    if cache is not None:
        cache = Path(cache)
        if cache.exists() and time.time() - cache.stat().st_mtime < max_age_s:
            return parse_directory(cache.read_text())
    req = urllib.request.Request(url, headers={"User-Agent": CLIENT_NAME})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        text = r.read().decode("utf-8", "replace")
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(text)
    return parse_directory(text)


def can_hear(r: Receiver, freq_hz: float) -> bool:
    """Whether a server can give ``freq_hz``: in its range, and either tunable by guests or already tuned close
    enough (within half its streamed bandwidth)."""
    if not r.covers(freq_hz):
        return False
    if r.extra.get("tunable"):
        return True
    half = 0.5 * r.extra.get("max_bandwidth", 0.0)
    return abs(freq_hz - r.extra.get("centre_hz", 0.0)) < half


def choose(receivers: list, freq_hz: float, n: int = 8, near: tuple | None = None) -> list:
    """Up to ``n`` servers that can give ``freq_hz`` and have a free slot, nearest ``near`` (lat, lon) first."""
    from .kiwi import distance_km
    ok = [r for r in receivers if r.free and can_hear(r, freq_hz)]
    if near is not None:
        ok.sort(key=lambda r: distance_km(near[0], near[1], r.lat, r.lon) if np.isfinite(r.lat) else 1e9)
    return ok[:n]


# ------------------------------------------------------------------ the wire format

def pack_command(cmd: int, body: bytes = b"") -> bytes:
    """A command: its type, its body's length, its body."""
    return struct.pack("<II", cmd, len(body)) + body


def hello(name: str = CLIENT_NAME) -> bytes:
    return pack_command(CMD_HELLO, struct.pack("<I", PROTOCOL_VERSION) + name.encode("utf-8"))


def set_setting(setting: int, *values: int) -> bytes:
    return pack_command(CMD_SET, struct.pack("<I", setting) + b"".join(struct.pack("<I", int(v) & 0xFFFFFFFF)
                                                                    for v in values))


@dataclass
class Header:
    protocol: int
    message_type: int
    stream_type: int
    sequence: int
    size: int

    @classmethod
    def parse(cls, b: bytes) -> "Header":
        p, m, s, q, n = struct.unpack("<IIIII", b)
        return cls(p, m & 0xFFFF, s, q, n)

    def pack(self) -> bytes:
        return struct.pack("<IIIII", self.protocol, self.message_type, self.stream_type, self.sequence, self.size)

    @property
    def version(self) -> str:
        return f"{self.protocol >> 24}.{(self.protocol >> 16) & 0xFF}.{self.protocol & 0xFFFF}"


@dataclass
class DeviceInfo:
    device_type: int
    serial: int
    max_sample_rate: int
    max_bandwidth: int
    decimation_stages: int
    gain_stages: int
    max_gain: int
    min_frequency: int
    max_frequency: int
    adc_resolution: int
    min_iq_decimation: int
    forced_iq_format: int

    @classmethod
    def parse(cls, body: bytes) -> "DeviceInfo":
        return cls(*struct.unpack("<12I", body[:48]))

    @property
    def device(self) -> str:
        return DEVICES.get(self.device_type, f"device {self.device_type}")


@dataclass
class ClientSync:
    can_control: int
    gain: int
    device_centre: int
    iq_centre: int
    fft_centre: int
    min_iq_centre: int
    max_iq_centre: int
    min_fft_centre: int
    max_fft_centre: int

    @classmethod
    def parse(cls, body: bytes) -> "ClientSync":
        return cls(*struct.unpack("<9I", body[:36]))


def decode_iq(fmt: str, body: bytes) -> np.ndarray:
    """Interleaved I and Q in ``fmt`` to complex64, full scale 1."""
    if fmt == "uint8":
        a = (np.frombuffer(body, np.uint8).astype(np.float32) - 127.5) / 128.0
    elif fmt == "int16":
        a = np.frombuffer(body[: len(body) // 2 * 2], "<i2").astype(np.float32) / 32768.0
    elif fmt == "int24":
        b = np.frombuffer(body[: len(body) // 3 * 3], np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        a = v.astype(np.float32) / float(1 << 23)
    elif fmt == "float32":
        a = np.frombuffer(body[: len(body) // 4 * 4], "<f4").astype(np.float32)
    else:
        raise ValueError(f"unknown IQ format {fmt}")
    a = a[: len(a) // 2 * 2]
    return (a[0::2] + 1j * a[1::2]).astype(np.complex64)


def encode_iq(fmt: str, x: np.ndarray) -> bytes:
    """Complex samples (full scale 1) as interleaved I and Q in ``fmt`` (for :class:`FakeSpyServer`)."""
    a = np.empty(2 * len(x), np.float32)
    a[0::2], a[1::2] = np.real(x), np.imag(x)
    if fmt == "uint8":
        return np.clip(np.round(a * 128 + 127.5), 0, 255).astype(np.uint8).tobytes()
    if fmt == "int16":
        return np.clip(np.round(a * 32768), -32768, 32767).astype("<i2").tobytes()
    if fmt == "int24":
        v = np.clip(np.round(a * (1 << 23)), -(1 << 23), (1 << 23) - 1).astype(np.int32) & 0xFFFFFF
        return np.stack([v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF], axis=1).astype(np.uint8).tobytes()
    return a.astype("<f4").tobytes()


# ------------------------------------------------------------------ the client

class SpyServerClient:
    """One connection to a SpyServer. ``connect()`` says hello and reads the radio's description; ``tune()`` asks
    for IQ at a frequency and decimation; ``stream()`` yields blocks; ``capture()`` records a stretch."""

    def __init__(self, host: str, port: int = 5555, timeout: float = 10.0, name: str = CLIENT_NAME,
                 receiver: Receiver | None = None):
        self.host, self.port, self.timeout, self.name = host, int(port), timeout, name
        self.receiver = receiver or Receiver(name=f"SpyServer {host}", host=host, port=int(port), kind="spyserver")
        self.sock: socket.socket | None = None
        self.device: DeviceInfo | None = None
        self.sync: ClientSync | None = None
        self.server_version = ""
        self.fmt = "int16"
        self.decimation = 0
        self.freq_hz = 0.0

    # -- plumbing
    def _read(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("the server closed the connection")
            buf += chunk
        return bytes(buf)

    def _message(self) -> tuple:
        h = Header.parse(self._read(20))
        body = self._read(h.size) if h.size else b""
        return h, body

    def _absorb(self, h: Header, body: bytes) -> None:
        if h.message_type == MSG_DEVICE_INFO:
            self.device = DeviceInfo.parse(body)
            self.server_version = h.version
        elif h.message_type == MSG_CLIENT_SYNC:
            self.sync = ClientSync.parse(body)

    def connect(self) -> "SpyServerClient":
        self.sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        self.sock.settimeout(self.timeout)
        self.sock.sendall(hello(self.name))
        t_end = time.time() + self.timeout
        while (self.device is None or self.sync is None) and time.time() < t_end:
            self._absorb(*self._message())
        if self.device is None:
            raise ConnectionError("no device description from the server (busy, or no radio attached)")
        return self

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.sendall(set_setting(SET_STREAMING_ENABLED, 0))
            except OSError:
                pass
            self.sock.close()
            self.sock = None

    def __enter__(self):
        return self.connect()

    def __exit__(self, *exc):
        self.close()

    # -- control
    @property
    def can_tune(self) -> bool:
        return bool(self.sync and self.sync.can_control)

    def sample_rate(self, decimation: int | None = None) -> float:
        d = self.decimation if decimation is None else decimation
        return self.device.max_sample_rate / (1 << d)

    def decimation_for(self, rate_hz: float) -> int:
        """The smallest decimation whose IQ rate is at most ``rate_hz`` (within what the server allows)."""
        d = self.device.min_iq_decimation
        while d < self.device.decimation_stages - 1 and self.sample_rate(d) > rate_hz:
            d += 1
        return d

    def tune(self, freq_hz: float | None = None, rate_hz: float | None = None, fmt: str = "int16") -> float:
        """Ask for IQ at ``freq_hz`` (the server's current IQ centre if None, or if guests may not tune) at the
        largest rate up to ``rate_hz``. Returns the IQ sample rate."""
        if self.device.forced_iq_format:
            fmt = "uint8"
        self.fmt = fmt
        self.decimation = self.decimation_for(rate_hz) if rate_hz else self.device.min_iq_decimation
        if freq_hz is None or not self.can_tune:
            freq_hz = float(self.sync.iq_centre if self.sync else 0)
        self.freq_hz = float(freq_hz)
        for s, v in ((SET_STREAMING_MODE, MODE_IQ_ONLY), (SET_IQ_FORMAT, FORMATS[fmt]),
                     (SET_IQ_FREQUENCY, int(round(self.freq_hz))), (SET_IQ_DECIMATION, self.decimation),
                     (SET_STREAMING_ENABLED, 1)):
            self.sock.sendall(set_setting(s, v))
        return self.sample_rate()

    def stream(self, seconds: float):
        """Yield (samples, lost) for ``seconds`` of IQ: ``lost`` is how many samples the sequence numbers say were
        dropped before this block (estimated from the block size)."""
        fs = self.sample_rate()
        want = int(seconds * fs)
        got, last_seq, last_n = 0, None, 0
        while got < want:
            h, body = self._message()
            if h.message_type in MSG_IQ:
                x = decode_iq(MSG_IQ[h.message_type], body)
                lost = 0
                if last_seq is not None and h.sequence != (last_seq + 1) & 0xFFFFFFFF:
                    lost = ((h.sequence - last_seq - 1) & 0xFFFFFFFF) * (last_n or len(x))
                last_seq, last_n = h.sequence, len(x)
                got += len(x) + lost
                yield x, lost
            else:
                self._absorb(h, body)

    def capture(self, seconds: float, freq_hz: float | None = None, rate_hz: float | None = None,
                max_seconds: float = 60.0) -> Capture:
        """Record ``seconds`` (at most ``max_seconds``) of IQ; dropped samples are filled with zeros."""
        if seconds > max_seconds:
            raise ValueError(f"{seconds:g} s is more than {max_seconds:g} s: public servers are shared")
        fs = self.tune(freq_hz, rate_hz)
        parts = []
        for x, lost in self.stream(seconds):
            if lost:
                parts.append(np.zeros(lost, np.complex64))
            parts.append(x)
        x = np.concatenate(parts)[: int(seconds * fs)] if parts else np.zeros(0, np.complex64)
        return Capture(x, fs, self.freq_hz, self.receiver, source=f"spyserver {self.host}:{self.port}")


# ------------------------------------------------------------------ a local server for tests and demos

class FakeSpyServer:
    """A SpyServer on localhost that plays a band of samples (``source(n) -> complex samples``, full scale 1) at
    its IQ rate, for testing the client without the internet. ``drop_every`` drops one message in that many, so
    lost-sample handling can be checked."""

    def __init__(self, source, max_sample_rate: float = 192000.0, stages: int = 6, min_decimation: int = 0,
                 centre_hz: float = 7.1e6, can_control: bool = True, block: int = 2048, drop_every: int = 0,
                 realtime: bool = False, device_type: int = 2):
        self.source, self.rate, self.stages, self.min_dec = source, int(max_sample_rate), stages, min_decimation
        self.centre, self.can_control, self.block, self.drop_every = int(centre_hz), can_control, block, drop_every
        self.realtime, self.device_type = realtime, device_type
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(1)
        self.port = self.srv.getsockname()[1]
        self.settings: dict = {}
        self.hello_name = ""
        self._stop = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _send(self, conn, mtype, body, seq, stream=0):
        conn.sendall(Header(PROTOCOL_VERSION, mtype, stream, seq, len(body)).pack() + body)

    def _run(self):
        try:
            conn, _ = self.srv.accept()
        except OSError:
            return
        buf = b""
        seq = 0
        streaming = False
        try:
            conn.settimeout(30.0)                    # sends block until the client reads (a slow client is not an error)
            while not self._stop:
                # poll for commands without waiting while samples are due; never make the socket itself
                # non-blocking, or a full send buffer would end the stream
                ready, _, _ = select.select([conn], [], [], 0.0 if streaming else 0.05)
                if ready:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    buf += chunk
                while len(buf) >= 8:
                    cmd, n = struct.unpack("<II", buf[:8])
                    if len(buf) < 8 + n:
                        break
                    body, buf = buf[8:8 + n], buf[8 + n:]
                    if cmd == CMD_HELLO:
                        self.hello_name = body[4:].decode("utf-8", "replace")
                        info = struct.pack("<12I", self.device_type, 0x1234ABCD, self.rate, int(self.rate * 0.8),
                                           self.stages, 16, 16, 0, 31000000, 16, self.min_dec, 0)
                        self._send(conn, MSG_DEVICE_INFO, info, seq)
                        seq += 1
                        sync = struct.pack("<9I", int(self.can_control), 8, self.centre, self.centre, self.centre,
                                           0, 31000000, 0, 31000000)
                        self._send(conn, MSG_CLIENT_SYNC, sync, seq)
                        seq += 1
                    elif cmd == CMD_SET:
                        s, v = struct.unpack("<II", body[:8])
                        if s == SET_IQ_FREQUENCY and not self.can_control:
                            continue
                        self.settings[s] = v
                        if s == SET_STREAMING_ENABLED:
                            streaming = bool(v)
                if streaming:
                    fmt = {v: k for k, v in FORMATS.items()}.get(self.settings.get(SET_IQ_FORMAT, 2), "int16")
                    dec = self.settings.get(SET_IQ_DECIMATION, self.min_dec)
                    x = self.source(self.block, 1 << dec)
                    mtype = {v: k for k, v in MSG_IQ.items()}[fmt]
                    if not (self.drop_every and seq % self.drop_every == 0):
                        self._send(conn, mtype, encode_iq(fmt, x), seq, stream=1)
                    seq += 1
                    if self.realtime:
                        time.sleep(self.block / (self.rate / (1 << dec)))
        except (OSError, ConnectionError):
            pass
        finally:
            conn.close()

    def close(self):
        self._stop = True
        try:
            self.srv.close()
        except OSError:
            pass


def band_source(x: np.ndarray):
    """A source for :class:`FakeSpyServer` that plays ``x`` (at the server's full rate) round and round, decimated
    by simple block averaging when the client asks for less."""
    state = {"i": 0}

    def src(n: int, dec: int) -> np.ndarray:
        m = n * dec
        idx = (state["i"] + np.arange(m)) % len(x)
        state["i"] = (state["i"] + m) % len(x)
        y = x[idx]
        if dec > 1:
            y = y.reshape(n, dec).mean(axis=1)
        return y.astype(np.complex64)
    return src


# ------------------------------------------------------------------ the command

def command(args) -> int:
    if args.list:
        rx = fetch_directory(cache=Path.home() / ".ew_toolbox" / "spyserver_directory.json") if not args.directory \
            else parse_directory(Path(args.directory).read_text())
        near = tuple(float(v) for v in args.near.split(",")) if args.near else None
        pick = choose(rx, args.freq_mhz * 1e6, args.n, near) if args.freq_mhz else rx[: args.n]
        print(f"{len(rx)} servers online in the directory" + (f"; {len(pick)} can give {args.freq_mhz:g} MHz"
                                                               if args.freq_mhz else ""))
        print(f"  {'address':24s} {'radio':12s} {'MHz':>13s} {'max IQ':>9s} {'users':>5s}  tunable  place")
        for r in pick:
            e = r.extra
            print(f"  {r.address:24s} {e['device'][:12]:12s} {r.mhz[0]:6.1f}-{r.mhz[1]:6.1f} "
                  f"{e['max_iq_rate'] / 1e6:6.2f} MS/s {r.users:2d}/{r.users_max:<2d}  {'yes' if e['tunable'] else 'no ':7s}"
                  f"  {r.lat:6.2f}, {r.lon:7.2f}")
        return 0
    if args.demo or not args.host:
        from ..search import retro
        print("Demo: a local SpyServer plays a simulated band; the client streams it into the band buffer.\n")
        x, bursts = retro.demo_band(20.0, 192000.0, seed=args.seed,
                                    plan=[("BPSK", 1, 5, -60000, 14), ("2FSK", 6, 14, 30000, 14),
                                          ("CW", 2, 18, 70000, 14), ("Chirp", 9, 17, -20000, 12)])
        srv = FakeSpyServer(band_source(x / 4), max_sample_rate=192000.0, drop_every=97)
        cl = SpyServerClient("127.0.0.1", srv.port).connect()
        fs = cl.tune(7.1e6, rate_hz=200000)
        print(f"  server {cl.server_version}, {cl.device.device}, {cl.device.max_sample_rate / 1e3:.0f} kS/s max; "
              f"streaming {fs / 1e3:.0f} kS/s of int16 IQ at {cl.freq_hz / 1e6:.3f} MHz")
        buf = retro.BandBuffer(fs, 20.0, cl.freq_hz)
        buf.feed(cl.stream(20.0))
        cl.close()
        srv.close()
        print(f"  {buf.now_s:.1f} s in the buffer, {buf.lost} samples lost on the way (one message in 97 dropped "
              "on purpose)")
        boxes = retro.auto_boxes(buf)
        for b in boxes:
            retro.identify_box(buf, b, others=boxes)
            print(f"  {b.t0:5.1f}-{b.t1:5.1f} s {b.centre_hz / 1e3:+7.1f} kHz: {b.label} {b.confidence:.0%}")
        right = sum(1 for bu, bx in retro.match(boxes, bursts) if bx is not None and bx.label == bu.cls)
        print(f"  {right} of {len(bursts)} named right")
        return 0
    with SpyServerClient(args.host, args.port) as cl:
        print(f"{args.host}:{args.port}: server {cl.server_version}, {cl.device.device}, "
              f"{cl.device.min_frequency / 1e6:.1f}-{cl.device.max_frequency / 1e6:.1f} MHz, up to "
              f"{cl.device.max_sample_rate / 1e6:.2f} MS/s; guests {'may' if cl.can_tune else 'may not'} tune")
        cap = cl.capture(args.seconds, args.freq_mhz * 1e6 if args.freq_mhz else None, args.rate_khz * 1e3)
    print(f"  recorded {len(cap.x) / cap.fs:.1f} s at {cap.fs / 1e3:.1f} kS/s, {cap.tuned_hz / 1e6:.4f} MHz")
    meta = cap.write_sigmf(args.out)
    print(f"Saved {meta}")
    return 0
