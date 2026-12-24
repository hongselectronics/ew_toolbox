"""Pieces the command groups share."""

from __future__ import annotations

import argparse


def _pair(txt):
    v = [float(x) for x in txt.split(",")]
    if len(v) != 2:
        raise argparse.ArgumentTypeError("expected two comma-separated numbers, e.g. 9,9")
    return tuple(v)


def _save_acmi(rec, path) -> None:
    n = rec.save(path)
    print(f"Saved {path} ({n} frames over {rec.duration_s:.0f} s). Open it in Tacview, or play it live: "
          f"ew-toolbox tacview-stream {path}")


_CHANNELS_HELP = ("Split the band into this many channels before detecting (a power of two, e.g. 8), so pulses "
                  "that overlap in time on different carriers are separated. 0 = one wideband channel")
