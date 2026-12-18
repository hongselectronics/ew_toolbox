"""Synthetic aperture radar: resolution, echoes, image formation by backprojection, a relief image, and noise jamming.

The model is in :mod:`.model`.
"""

from .model import (
    History,
    aperture_for,
    backproject,
    cross_range_resolution,
    echoes,
    jamming_to_signal_db,
    range_resolution,
    relief_image,
    stripmap_limit,
    width_3db,
)

__all__ = ["History", "aperture_for", "backproject", "cross_range_resolution", "echoes", "jamming_to_signal_db",
           "range_resolution", "relief_image", "stripmap_limit", "width_3db"]
