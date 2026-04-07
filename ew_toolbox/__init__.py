"""Electronic warfare calculator and visualization toolbox."""

from .calculators import (
    burn_through_range,
    coherent_false_target_spacing,
    duty_cycle,
    effective_isotropic_radiated_power,
    free_space_path_loss_db,
    hop_overlap_fraction,
    jammer_to_signal_ratio_db,
    pulse_repetition_interval,
    radar_horizon_m,
    unambiguous_range_m,
)

__all__ = [
    "free_space_path_loss_db",
    "effective_isotropic_radiated_power",
    "jammer_to_signal_ratio_db",
    "burn_through_range",
    "coherent_false_target_spacing",
    "pulse_repetition_interval",
    "duty_cycle",
    "unambiguous_range_m",
    "radar_horizon_m",
    "hop_overlap_fraction",
]
