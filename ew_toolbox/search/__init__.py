"""Wideband search receiver: watch a wide slice of spectrum, notice when something keys up,
drop a narrowband channel onto it and demodulate it.

:mod:`.spectrum` (PSD, noise floor, CFAR), :mod:`.events` (grouping, tracking, lockouts,
leasing), :mod:`.channel` (channelizer, FM, CTCSS), :mod:`.pipeline` (end to end),
:mod:`.scene` (synthetic scene and IQ loaders) and :mod:`.timebase` (drift-free timestamps).
"""

from .events import Event, Lockout, Tracker, apply_lockouts, frame_runs, schedule_leases
from .pipeline import (
    Detection,
    SearchConfig,
    SearchResult,
    auto_nfft,
    detect,
    match_truth,
    report_lines,
    run_search,
)
from .scene import demo_scene, load_iq

__all__ = [
    "Detection", "Event", "Lockout", "SearchConfig", "SearchResult", "Tracker", "apply_lockouts", "auto_nfft",
    "demo_scene", "detect", "frame_runs", "load_iq", "match_truth", "report_lines", "run_search", "schedule_leases",
]
