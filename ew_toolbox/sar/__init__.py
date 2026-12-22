"""Synthetic aperture radar: resolution, echoes, image formation by backprojection, a relief image, jamming, moving targets and height from two passes.

The model is in :mod:`.model`; ships at sea in :mod:`.maritime`, ocean waves in :mod:`.waves`, and
multichannel high-resolution wide-swath imaging in :mod:`.hrws`.
"""

from .model import (
    History,
    aperture_for,
    azimuth_shift_m,
    backproject,
    cross_range_resolution,
    doppler_for_shift_hz,
    echoes,
    height_of_ambiguity,
    heights_from_phases,
    interferogram,
    jamming_to_signal_db,
    phase_noise_rad,
    range_resolution,
    relief_image,
    repeater_erp_w,
    stripmap_limit,
    width_3db,
)

__all__ = ["History", "aperture_for", "azimuth_shift_m", "backproject", "cross_range_resolution", "doppler_for_shift_hz", "echoes",
           "height_of_ambiguity", "heights_from_phases", "interferogram", "jamming_to_signal_db", "phase_noise_rad", "range_resolution",
           "relief_image", "repeater_erp_w", "stripmap_limit", "width_3db"]
