"""A real-time telemetry host for Tacview.

Tacview's public real-time protocol runs over one TCP connection. The application with the data
is the server and Tacview is the client (in Tacview: Recording > Real-Time Telemetry, then the
address and port). On connecting:

1. the host sends ``XtraLib.Stream.0``, ``Tacview.RealTimeTelemetry.0`` and its name, each ended
   by a line feed, then a zero byte
2. Tacview answers with the same two protocol lines, its user name and a password hash, ended by
   a zero byte
3. the host sends ACMI 2.2 text exactly as it would be in a file (without a byte-order mark),
   one frame at a time, for as long as it likes

There is no keep-alive and no end marker: closing the socket ends the session. This host does
not check the password hash, so it listens on 127.0.0.1 unless told otherwise. Live telemetry
needs Tacview Advanced or higher.
"""

from __future__ import annotations

import socket
import time

from .acmi import Recording, split_frames

DEFAULT_PORT = 42674
PROTOCOL = ("XtraLib.Stream.0", "Tacview.RealTimeTelemetry.0")


class TacviewHost:
    """Listens for Tacview and plays recordings to it."""

    def __init__(self, host: str = "127.0.0.1", port: int = DEFAULT_PORT, name: str = "ew_toolbox"):
        self.name = name
        self.sock = socket.create_server((host, port))
        self.host, self.port = self.sock.getsockname()[:2]

    def close(self) -> None:
        self.sock.close()

    def __enter__(self) -> "TacviewHost":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def accept(self, timeout_s: float | None = None) -> tuple[socket.socket, str]:
        """Wait for one client and shake hands. Returns (connection, the client's user name)."""
        self.sock.settimeout(timeout_s)
        conn, _ = self.sock.accept()
        try:
            conn.settimeout(10.0)
            conn.sendall(("\n".join([*PROTOCOL, self.name]) + "\n\0").encode("utf-8"))
            reply = b""
            while not reply.endswith(b"\0"):
                chunk = conn.recv(1024)
                if not chunk or len(reply) > 4096:
                    raise ConnectionError("the client closed the connection during the handshake")
                reply += chunk
            lines = reply[:-1].decode("utf-8", "replace").split("\n")
            if tuple(lines[:2]) != PROTOCOL:
                raise ConnectionError(f"not a Tacview real-time client: it answered {lines[:2]}")
            conn.settimeout(None)
            return conn, (lines[2] if len(lines) > 2 else "")
        except Exception:
            conn.close()
            raise

    @staticmethod
    def play(conn: socket.socket, source, speed: float = 1.0, linger_s: float = 1.0, sleep=time.sleep,
             clock=time.monotonic) -> int:
        """Send a recording to a connected client, each frame at its own time divided by ``speed``.

        ``source`` is a :class:`Recording` or ACMI text. Returns the number of frames sent; fewer than
        the recording holds if the client went away.
        """
        text = source.text() if isinstance(source, Recording) else str(source)
        pre, frames = split_frames(text)
        sent = 0
        try:
            conn.sendall(("\n".join(pre) + "\n").encode("utf-8"))
            start, t0 = clock(), (frames[0][0] if frames else 0.0)
            for t, body in frames:
                wait = (t - t0) / max(speed, 1e-9) - (clock() - start)
                if wait > 0:
                    sleep(wait)
                conn.sendall(("\n".join([f"#{t:g}", *body]) + "\n").encode("utf-8"))
                sent += 1
            if linger_s > 0:
                sleep(linger_s)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        return sent


def serve(source, host: str = "127.0.0.1", port: int = DEFAULT_PORT, speed: float = 1.0, repeat: int = 1,
          timeout_s: float | None = None, log=print) -> int:
    """Wait for Tacview, play ``source`` to it ``repeat`` times (a new connection each time), and stop.

    Returns the number of frames sent in all.
    """
    total = 0
    with TacviewHost(host, port) as th:
        log(f"Waiting for Tacview on {th.host}:{th.port} (Recording > Real-Time Telemetry). Ctrl+C stops.")
        for k in range(repeat):
            conn, who = th.accept(timeout_s)
            log(f"Connected: {who or 'unnamed client'}. Playing at {speed:g}x.")
            with conn:
                total += th.play(conn, source, speed)
            log(f"Finished pass {k + 1} of {repeat}.")
    return total
