"""Radar pulse deinterleaving testbed.

Synthetic generic pulse environments with ground truth
(:mod:`.scenario`), reference deinterleavers from the open literature
(:mod:`.algorithms`), scoring (:mod:`.metrics`) and a reproducible benchmark
harness (:mod:`.benchmark`). Plotting lives in :mod:`.plots` and is imported
on demand so the core stays numpy-only.
"""

from .algorithms import METHODS, DeinterleaveConfig, DeinterleaveResult, Train, deinterleave
from .metrics import Score, adjusted_rand_index, score
from .pdw import PDWs
from .scenario import PRI_MODES, Emitter, Receiver, Scenario, random_scenario

__all__ = [
    "PDWs",
    "Emitter",
    "Receiver",
    "Scenario",
    "random_scenario",
    "PRI_MODES",
    "deinterleave",
    "DeinterleaveConfig",
    "DeinterleaveResult",
    "Train",
    "METHODS",
    "score",
    "Score",
    "adjusted_rand_index",
]
