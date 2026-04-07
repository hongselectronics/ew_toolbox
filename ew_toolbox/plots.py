"""Plotting helpers for EW quick-look analysis."""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np

from .calculators import jammer_to_signal_ratio_db


@dataclass
class JsSweepResult:
    ranges_m: np.ndarray
    js_db: np.ndarray


def sweep_js_vs_range(
    jammer_eirp_dbw: float,
    radar_eirp_dbw: float,
    target_rcs_m2: float,
    frequency_hz: float,
    jammer_to_radar_range_m: float,
    range_min_m: float,
    range_max_m: float,
    points: int = 400,
) -> JsSweepResult:
    """Generate J/S curve over target range."""
    ranges = np.linspace(range_min_m, range_max_m, points)
    js = np.array(
        [
            jammer_to_signal_ratio_db(
                jammer_eirp_dbw,
                radar_eirp_dbw,
                target_rcs_m2,
                frequency_hz,
                r,
                jammer_to_radar_range_m,
            )
            for r in ranges
        ]
    )
    return JsSweepResult(ranges_m=ranges, js_db=js)


def plot_js_sweep(result: JsSweepResult, title: str = "J/S vs Target Range"):
    """Return matplotlib figure for a J/S sweep."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(result.ranges_m / 1_000.0, result.js_db, lw=2)
    ax.axhline(0.0, ls="--", lw=1, color="black", alpha=0.6)
    ax.set_xlabel("Target range (km)")
    ax.set_ylabel("J/S (dB)")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def plot_range_gate_pull_off(
    time_s: np.ndarray,
    initial_delay_s: float,
    pull_rate_s_per_s: float,
    hold_after_s: float,
):
    """Visualize a simple RGPO delay profile."""
    delay = initial_delay_s + np.clip(time_s, 0, hold_after_s) * pull_rate_s_per_s
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(time_s, delay * 1e6, lw=2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("False target delay (µs)")
    ax.set_title("Range Gate Pull-Off Delay Profile")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig
