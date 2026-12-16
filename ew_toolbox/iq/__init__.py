"""IQ front end: generic pulse waveforms, SDR loopback, pulse detection to PDWs.

Hardware access (UHD for USRP B2xx incl. B205mini-i / B206mini-i, pyadi-iio
for ADALM-Pluto) lives in :mod:`.sdr` and is imported only when used.
"""

from .align import AlignmentReport, align
from .channelized import ChannelizerConfig, detect_pulses_channelized
from .detect import DetectorConfig, detect_pulses
from .monobit import MonobitConfig, detect_pulses_monobit
from .pipeline import IQ_DEINTERLEAVE, PipelineResult, format_report, run_pipeline
from .waveform import Waveform, load_cf32, random_iq_scenario, save_cf32, simulate_channel, synthesize

__all__ = [
    "Waveform", "synthesize", "random_iq_scenario", "simulate_channel", "save_cf32", "load_cf32",
    "DetectorConfig", "detect_pulses", "ChannelizerConfig", "detect_pulses_channelized", "MonobitConfig",
    "detect_pulses_monobit", "align", "AlignmentReport",
    "run_pipeline", "format_report", "PipelineResult", "IQ_DEINTERLEAVE",
]
