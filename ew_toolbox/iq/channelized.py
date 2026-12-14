"""Channelized pulse detector: resolve pulses that overlap in time on different carriers.

The single-channel detector in :mod:`.detect` sees the whole band at once, so two pulses
that overlap in time come out as one merged pulse ("pulse on pulse"). A channelized
receiver splits the band into narrower channels first. Pulses on different carriers land
in different channels and are measured separately.

Processing chain:

1. Split the band into ``n_channels`` uniform channels with the overlap-save channelizer
   (:func:`ew_toolbox.search.channel.os_channelize`), each sampled at twice its spacing.
2. Run the single-channel detector in every channel.
3. Arbitrate. One pulse is seen in more than one channel: by the neighbouring channel
   (whole on a boundary, attenuated through the filter's skirt, or in part when the pulse
   is short and so wider in frequency than a channel), and as short spikes at its edges in
   channels further away (the "rabbit ears" every channelized receiver has, caused by the
   pulse's own sin(x)/x spectrum). Detections are taken strongest first. A neighbour's
   copy with the same start and end is merged into it; a weaker detection inside it is
   dropped when it has the same frequency, or when it is a short spike at one of its edges.

The price is time resolution. A channel of bandwidth B responds in about 1/B, so pulse
edges are known less sharply than in the full band, and pulses much shorter than 1/B are
attenuated.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..deinterleave.pdw import PDWs
from ..search.channel import kaiser_lowpass, os_channelize
from .detect import DetectionInfo, DetectorConfig, detect_pulses


@dataclass
class ChannelizerConfig:
    n_channels: int = 8              # power of two; channel spacing is fs / n_channels
    pass_frac: float = 0.55          # passband edge, as a fraction of the spacing (channels overlap a little)
    trans_frac: float = 0.40         # transition width, as a fraction of the spacing
    atten_db: float = 70.0
    same_freq_frac: float = 0.3      # same signal seen twice: frequencies within this fraction of the spacing
    split_freq_frac: float = 0.1     # neighbours whose frequencies differ by more each hold part of a short pulse
    edge_frac: float = 1.25          # "at an edge" means within this many 1/spacing of a pulse's start or end
    ear_adjacent_db: float = 5.0     # an edge transient in the neighbouring channel is at least this much weaker,
    ear_far_db: float = 10.0         # ... and in channels further away at least this much
    spike_pw_frac: float = 2.0       # a spike this short (in 1/spacing) inside a pulse ear_far_db stronger is dropped
    extra_threshold_db: float = 3.0  # channels are quieter than the full band, so the threshold can sit higher


@dataclass
class ChannelizedInfo:
    spacing_hz: float
    fs_channel: float
    centers_hz: np.ndarray
    n_raw: int                       # detections summed over channels, before arbitration
    n_split: int                     # merged: the same pulse seen by a neighbouring channel at the same time
    n_same_signal: int               # dropped: the same pulse through a neighbouring filter
    n_edge_spikes: int               # dropped: rabbit ears
    detection: DetectionInfo
    raw: PDWs | None = None          # every per-channel detection, for inspection and plots
    raw_channel: np.ndarray | None = None
    raw_fate: np.ndarray | None = None   # 0 kept, 1 merged into a neighbour, 2 same signal, 3 edge transient


def channelize_uniform(iq, fs: float, cfg: ChannelizerConfig | None = None):
    """(centres Hz, channels [M x n], channel sample rate, filter delay s) for a uniform bank."""
    cfg = cfg or ChannelizerConfig()
    m = cfg.n_channels
    if m < 2 or m & (m - 1):
        raise ValueError("n_channels must be a power of two")
    spacing, decim = fs / m, m // 2
    centers = (np.arange(m) - m / 2 + 0.5) * spacing
    h = kaiser_lowpass(fs, cfg.pass_frac * spacing, cfg.trans_frac * spacing, cfg.atten_db)
    nfft = max(1024, 2 ** int(np.ceil(np.log2(8 * len(h)))))
    y = os_channelize(np.asarray(iq, np.complex64), fs, centers, h, decim, nfft)
    return centers, y, fs / decim, (len(h) - 1) / 2 / fs


def detect_pulses_channelized(iq, fs: float, detector: DetectorConfig | None = None,
                              channelizer: ChannelizerConfig | None = None) -> tuple[PDWs, ChannelizedInfo]:
    """Channelize, detect in every channel, arbitrate. Returns PDWs in the same form as ``detect_pulses``."""
    ccfg = channelizer or ChannelizerConfig()
    dcfg = detector or DetectorConfig()
    x = np.asarray(iq, np.complex64)
    if dcfg.dc_block_s:
        # Remove the receiver's DC offset as one constant. The single-channel detector subtracts a moving
        # average instead, which leaves steps about 40 dB under each strong pulse; the quieter channels would
        # detect those.
        x = x - x.mean()
    centers, y, fs_ch, delay = channelize_uniform(x, fs, ccfg)
    spacing = fs / ccfg.n_channels
    # Channel samples are 1 / (2 spacing) apart: keep the detector's time constants at least one sample long.
    dcfg = replace(dcfg, dc_block_s=None, smooth_s=max(dcfg.smooth_s, 2 / fs_ch), merge_gap_s=max(dcfg.merge_gap_s, 1 / fs_ch),
                   threshold_db=dcfg.threshold_db + ccfg.extra_threshold_db)
    # The detector's moving average is centred half a sample late when its length is even; undo that too.
    m_avg = max(1, int(round(dcfg.smooth_s * fs_ch)))
    delay -= 0.5 / fs_ch if m_avg % 2 == 0 else 0.0
    parts, chan, floors, peak = [], [], [], -np.inf
    for k in range(len(centers)):
        p, info = detect_pulses(y[k], fs_ch, dcfg)
        floors.append(info.noise_floor_dbfs)
        peak = max(peak, info.peak_dbfs)
        if len(p):
            parts.append(PDWs(p.toa - delay, p.freq + centers[k], p.pw, p.amp))
            chan.append(np.full(len(p), k))
    if not parts:
        det = DetectionInfo(float(np.median(floors)), peak, 0)
        return PDWs.empty(), ChannelizedInfo(spacing, fs_ch, centers, 0, 0, 0, 0, det)
    raw = PDWs.concatenate(parts)
    ch = np.concatenate(chan)
    toa, end, amp = raw.toa, raw.toa + raw.pw, raw.amp
    freq, power = raw.freq.copy(), 10 ** (raw.amp / 10)
    order = np.argsort(-amp)
    keep = np.zeros(len(raw), bool)
    fate = np.zeros(len(raw), int)
    edge = ccfg.edge_frac / spacing
    for i in order:
        k = np.flatnonzero(keep)
        k = k[(toa[k] - edge < toa[i]) & (end[i] < end[k] + edge)]              # stronger pulses that contain this one
        if k.size:
            near = np.abs(ch[k] - ch[i]) <= 1
            split = near & (np.abs(toa[i] - toa[k]) < edge) & (np.abs(end[i] - end[k]) < edge)
            if split.any():                                                      # the neighbour saw the same pulse
                j = k[split][0]
                apart = abs(freq[j] - freq[i]) > ccfg.split_freq_frac * spacing
                freq[j] = (power[j] * freq[j] + power[i] * freq[i]) / (power[j] + power[i])
                if apart:                                                        # each holds a different part of a
                    power[j] += power[i]                                         # short pulse's spectrum: powers add
                fate[i] = 1
                continue
            if (np.abs(freq[k] - freq[i]) < ccfg.same_freq_frac * spacing).any():
                fate[i] = 2                                                      # the same pulse through a filter skirt
                continue
            at_edge = (np.abs(toa[i] - toa[k]) < edge) | (np.abs(end[i] - end[k]) < edge)
            margin = np.where(near, ccfg.ear_adjacent_db, ccfg.ear_far_db)
            weaker = amp[k] - amp[i]
            short = raw.pw[i] < ccfg.spike_pw_frac / spacing
            if (at_edge & (weaker > margin)).any() or (short and (weaker > ccfg.ear_far_db).any()):
                fate[i] = 3                                                      # a transient at a pulse's edge
                continue
        keep[i] = True
    out = PDWs(toa[keep], freq[keep], raw.pw[keep], 10 * np.log10(power[keep])).sorted()
    det = DetectionInfo(float(np.median(floors)), peak, len(out))
    counts = np.bincount(fate, minlength=4)
    return out, ChannelizedInfo(spacing, fs_ch, centers, len(raw), int(counts[1]), int(counts[2]), int(counts[3]), det,
                                raw, ch, fate)
