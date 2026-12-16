"""End-to-end: captured IQ -> PDWs -> truth alignment -> deinterleave -> score."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..deinterleave.algorithms import DeinterleaveConfig, DeinterleaveResult, deinterleave
from ..deinterleave.metrics import Score, score
from ..deinterleave.pdw import PDWs
from .align import AlignmentReport, align
from .channelized import ChannelizerConfig, detect_pulses_channelized
from .detect import DetectionInfo, DetectorConfig, detect_pulses
from .monobit import MonobitConfig, detect_pulses_monobit
from .waveform import Waveform

# IF emitters sit ~1 MHz apart, so the presort gap must be far below the
# 15 MHz default used for 2-18 GHz scenes (measured IF error is a few kHz).
# Density presort keeps a few overlap-corrupted pulses from bridging emitters.
IQ_DEINTERLEAVE = DeinterleaveConfig(presort=True, presort_freq_gap_hz=0.3e6, presort_mode="density")


@dataclass
class PipelineResult:
    pdws: PDWs  # detected, with labels from truth alignment
    detection: DetectionInfo
    alignment: AlignmentReport
    deinterleave: DeinterleaveResult
    score: Score
    method: str


def run_pipeline(wave: Waveform, rx_iq: np.ndarray, fs: float, method: str = "sdif",
                 presort: bool = True, detector: DetectorConfig | None = None,
                 config: DeinterleaveConfig | None = None, channels: int = 0,
                 monobit: MonobitConfig | None = None) -> PipelineResult:
    """``channels`` of 2 or more selects the channelized detector, which separates pulses that overlap in time.
    ``monobit`` selects the monobit-style FFT receiver of :mod:`.monobit` instead."""
    if monobit is not None:
        det, minfo = detect_pulses_monobit(rx_iq, fs, monobit)
        peak = float(np.abs(rx_iq).max()) if len(rx_iq) else 0.0
        info = DetectionInfo(minfo.noise_db - 20 * np.log10(monobit.nfft), 20 * np.log10(max(peak, 1e-10)), len(det))
    elif channels >= 2:
        det, cinfo = detect_pulses_channelized(rx_iq, fs, detector, ChannelizerConfig(n_channels=channels))
        info = cinfo.detection
    else:
        det, info = detect_pulses(rx_iq, fs, detector)
    labels, rep = align(det, wave.truth, wave.period_s, rx_iq.size / fs)
    pdws = PDWs(det.toa, det.freq - rep.cfo_hz, det.pw, det.amp, labels)
    cfg = replace(config or IQ_DEINTERLEAVE, presort=presort)
    res = deinterleave(pdws, method, cfg)
    return PipelineResult(pdws, info, rep, res, score(wave.scenario, labels, res), method)


def format_report(r: PipelineResult) -> str:
    a, s, d = r.alignment, r.score, r.detection
    lines = [
        f"Capture: noise floor {d.noise_floor_dbfs:.1f} dBFS, peak {d.peak_dbfs:.1f} dBFS",
        f"Detection: {a.n_detected} pulses, Pd {a.pd * 100:.1f}% of {a.n_expected} expected, "
        f"{a.false_frac * 100:.1f}% unmatched",
        f"Accuracy (median): TOA {a.toa_err_ns_median:.0f} ns, freq {a.freq_err_khz_median:.1f} kHz, "
        f"PW {a.pw_err_pct_median:.1f}%; latency offset {a.offset_s * 1e6:.1f} us, CFO {a.cfo_hz / 1e3:+.2f} kHz",
        f"Deinterleave ({r.method}): {r.deinterleave.n_emitters} clusters; recovery {s.recovery:.2f} "
        f"({s.n_recovered}/{s.n_true}), pulse accuracy {s.pulse_accuracy:.3f}, ARI {s.ari:.3f}, "
        f"false clusters {s.n_false}, PRI error {s.pri_rel_err:.2e}",
    ]
    if d.peak_dbfs > -1.0:
        lines.append("WARNING: capture peak near full scale - reduce TX or RX gain (clipping distorts PDWs).")
    if a.n_expected and d.peak_dbfs - d.noise_floor_dbfs < 25:
        lines.append("WARNING: low dynamic range - raise TX or RX gain, or check the cable/attenuator.")
    return "\n".join(lines)
