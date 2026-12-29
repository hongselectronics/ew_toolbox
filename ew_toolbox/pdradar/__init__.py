"""Airborne pulse-Doppler radar from its own side: PRF choice, blind zones, clutter, detection, ambiguity resolution,
and its pulse train as an ESM receiver would see it."""

from .core import (
    PDRadar,
    blind_speed,
    clutter_map,
    clutter_patches,
    design_prfs,
    detection,
    doppler,
    m_of_n,
    mainlobe_clutter,
    pd_swerling1,
    preset,
    prf_class,
    target_snr,
    unambiguous_range,
    visibility,
    visible,
)

__all__ = ["PDRadar", "blind_speed", "clutter_map", "clutter_patches", "design_prfs", "detection", "doppler",
           "m_of_n", "mainlobe_clutter", "pd_swerling1", "prf_class", "preset", "target_snr", "unambiguous_range",
           "visibility", "visible"]
