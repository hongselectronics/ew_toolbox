"""HF propagation and HF radar tools (generic, textbook models).

* :mod:`.ionosphere` - quasi-parabolic E/F1/F2 layers, or any tabulated profile
* :mod:`.raytrace` - curved-Earth ray tracing, skip distance, MUF, ionograms, coverage
* :mod:`.surface` - ground-wave attenuation over a spherical Earth (sea vs land) and HFSWR Bragg sea echo
* :mod:`.antennas` - HF antennas over real ground: gain against elevation, arrays, curtains
* :mod:`.skywave` - skywave radar equation: detection range for a chosen pair of antennas
* :mod:`.plots` - ray fans, frequency-sweep animation, ionograms, coverage, dashboard
"""

from .ionosphere import EARTH_RADIUS_KM, Ionosphere, ProfileTable, QPLayer
from .raytrace import (
    RayFan,
    coverage_map,
    muf,
    muf_vs_range,
    oblique_ionogram,
    skip_distance,
    skip_distances,
    target_hits,
    trace_fan,
    vertical_ionogram,
)
from .surface import bragg_frequency_hz, ground_wave_attenuation, ground_wave_field_dbuv, sea_echo_spectrum

__all__ = [
    "EARTH_RADIUS_KM", "Ionosphere", "ProfileTable", "QPLayer", "RayFan", "trace_fan", "skip_distance",
    "skip_distances", "target_hits", "muf", "muf_vs_range", "vertical_ionogram", "oblique_ionogram", "coverage_map",
    "bragg_frequency_hz", "ground_wave_attenuation", "ground_wave_field_dbuv", "sea_echo_spectrum",
]
