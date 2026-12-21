"""Phased arrays and adaptive nulling: patterns, tapers, grating lobes, squint, errors, phase-shifter bits,
MVDR and sample-matrix inversion, sidelobe cancellers and monopulse."""

from .core import (C, beamwidth_deg, chebyshev, covariance, db, error_floor_db, grating_lobe_free_spacing, grating_lobes_deg,
                   monopulse, monopulse_ratio, mvdr, pattern, peak_sidelobe_db, positions_linear, quantise_phase, rmb_loss,
                   sidelobe_canceller, sinr, snapshots, squint_deg, steering, taper_efficiency, taylor, weights, with_errors)

__all__ = ["C", "beamwidth_deg", "chebyshev", "covariance", "db", "error_floor_db", "grating_lobe_free_spacing",
           "grating_lobes_deg", "monopulse", "monopulse_ratio", "mvdr", "pattern", "peak_sidelobe_db", "positions_linear",
           "quantise_phase", "rmb_loss", "sidelobe_canceller", "sinr", "snapshots", "squint_deg", "steering",
           "taper_efficiency", "taylor", "weights", "with_errors"]
