"""Sounding video: the ray-fan sweep as an MP4 with the sound of an oblique chirp sounder.

What you hear
-------------
An FMCW (chirp) ionospheric sounder sweeps its transmitter linearly in
frequency at a rate k (Hz/s), while a receiver at the far end sweeps in
step. Mixing ("dechirping") the received signal with the local sweep turns
each propagation mode into a beat tone at

    f_beat = k * tau = k * P' / c

where P' is the mode's group path, so **pitch encodes group delay**. Real
chirp sounders (k ~ 100 kHz/s) give beat tones of a few hundred hertz,
which is why their audio sounds like a few drifting whistles.

The soundtrack uses the same echoes as the range panel: the receiver is at
the target, and each illuminating ray cluster (1E / 1F, low / high ray)
becomes one phase-continuous voice whose pitch follows its group range and
whose loudness follows how many rays reach the target. Slow Rayleigh-like
fading and a little receiver noise are added. The sweep runs much faster
than a real sounder, so the chirp rate is a display parameter (default
150 kHz/s: 1500 km of group path -> 750 Hz).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import wave

import numpy as np

C_KM_S = 299_792.458


def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
    raise RuntimeError("ffmpeg not found. Install it with:  python -m pip install imageio-ffmpeg")


def echo_tracks(hit_info, e_f_split_km: float = 150.0):
    """Per frame: list of (voice, group_range_km, n_rays).

    Voices are "1E low", "1E high", "1F low", "1F high". Within a frame the
    illuminating rays from the fine fan form contiguous runs in elevation;
    each run is one echo, labelled by apex height (E/F) and by order
    (lowest elevation = low ray).
    """
    frames = []
    for info in hit_info:
        echoes = []
        if info is not None:
            ff, idx, _pick, gt = info
            if idx.size:
                runs = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)
                by_mode: dict[str, list] = {"E": [], "F": []}
                for run in runs:
                    mode = "E" if np.median(ff.apex_km[run]) < e_f_split_km else "F"
                    by_mode[mode].append((float(np.nanmean(gt[run])), run.size, float(ff.elevation_deg[run].mean())))
                for mode, items in by_mode.items():
                    items.sort(key=lambda t: t[2])
                    for k, (g, n, _e) in enumerate(items[:2]):
                        echoes.append((f"1{mode} {'low' if k == 0 else 'high'}", g, n))
        frames.append(echoes)
    return frames


def synthesize_sounding_audio(hit_info, fps: float, sample_rate: int = 22050, chirp_rate_hz_s: float = 150e3,
                              noise_db: float = -38.0, seed: int = 0) -> np.ndarray:
    """Dechirped-sounder soundtrack matching the frames (int16 mono)."""
    rng = np.random.default_rng(seed)
    frames = echo_tracks(hit_info)
    n_frames = len(frames)
    n = int(round(n_frames / fps * sample_rate))
    t_frames = (np.arange(n_frames) + 0.5) / fps
    t = np.arange(n) / sample_rate
    voices = ["1E low", "1E high", "1F low", "1F high"]
    out = np.zeros(n)
    max_rays = max((e[2] for fr in frames for e in fr), default=1)
    for v_i, voice in enumerate(voices):
        f_hz = np.full(n_frames, np.nan)
        amp = np.zeros(n_frames)
        for k, fr in enumerate(frames):
            for name, g, cnt in fr:
                if name == voice:
                    f_hz[k] = chirp_rate_hz_s * g / C_KM_S
                    amp[k] = np.sqrt(cnt / max_rays)
        if not np.isfinite(f_hz).any():
            continue
        # hold pitch through silent frames so fades don't glide
        good = np.isfinite(f_hz)
        f_hz = np.interp(np.arange(n_frames), np.nonzero(good)[0], f_hz[good])
        f_t = np.interp(t, t_frames, f_hz)
        a_t = np.interp(t, t_frames, amp)
        # smooth amplitude edges (~40 ms) to avoid clicks
        w = max(1, int(0.04 * sample_rate))
        a_t = np.convolve(a_t, np.ones(w) / w, mode="same")
        fade = 0.75 + 0.25 * np.sin(2 * np.pi * (0.4 + 0.25 * v_i) * t + rng.uniform(0, 2 * np.pi))
        phase = 2 * np.pi * np.cumsum(f_t) / sample_rate
        tone = np.sin(phase) + 0.25 * np.sin(2 * phase)  # slight harmonic so it reads as a "whistle"
        out += a_t * fade * tone
    peak = np.max(np.abs(out)) or 1.0
    out = 0.6 * out / peak
    out += 10 ** (noise_db / 20) * rng.standard_normal(n)
    # 10 ms fade in/out
    r = int(0.01 * sample_rate)
    env = np.ones(n)
    env[:r] = np.linspace(0, 1, r)
    env[-r:] = np.linspace(1, 0, r)
    return (np.clip(out * env, -1, 1) * 32767).astype(np.int16)


def write_wav(path, samples: np.ndarray, sample_rate: int) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(samples.tobytes())


def make_sounding_video(iono, out_path: str, target_range_km: float = 1500.0, target_alt_km: float = 10.0,
                        target_window_km: float = 50.0, freqs_mhz=None, fps: int = 8,
                        chirp_rate_hz_s: float = 150e3, sample_rate: int = 22050,
                        width_in: float = 10.0, dpi: int = 120, crf: int = 22, wav_path: str | None = None,
                        spectrogram_path: str | None = None, progress=None, coast_km: float | None = None) -> str:
    """Render the swept ray fan (with target and range panel) to MP4 with the sounding audio.

    Optionally also writes the soundtrack as WAV and its spectrogram as PNG.
    """
    import matplotlib.pyplot as plt
    from matplotlib import rcParams
    from matplotlib.animation import FFMpegWriter, FuncAnimation

    from .plots import _build_sweep

    exe = ffmpeg_exe()
    rcParams["animation.ffmpeg_path"] = exe
    freqs = np.arange(3.0, 30.01, 0.2) if freqs_mhz is None else np.asarray(freqs_mhz, dtype=float)
    fig, update, freqs, hit_info = _build_sweep(iono, freqs, None, target_range_km=target_range_km,
                                                target_alt_km=target_alt_km, target_window_km=target_window_km,
                                                width_in=width_in, dpi=dpi, coast_km=coast_km)
    fig.text(0.01, 0.003, f"audio: dechirped oblique chirp sounder (receiver at target), "
             f"pitch = {chirp_rate_hz_s / 1e3:g} kHz/s × group delay", fontsize=7, color="#666666", va="bottom")
    tmpdir = tempfile.mkdtemp(prefix="ewtb_video_")
    silent = os.path.join(tmpdir, "silent.mp4")
    wav = wav_path or os.path.join(tmpdir, "sounding.wav")
    try:
        writer = FFMpegWriter(fps=fps, codec="libx264",
                              extra_args=["-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p"])

        def _update(i):
            if progress:
                progress(i, len(freqs))
            return update(i)

        FuncAnimation(fig, _update, frames=len(freqs), blit=False).save(silent, writer=writer, dpi=dpi)
        plt.close(fig)
        audio = synthesize_sounding_audio(hit_info, fps, sample_rate, chirp_rate_hz_s)
        write_wav(wav, audio, sample_rate)
        if spectrogram_path:
            sfig = plot_sounding_spectrogram(audio, sample_rate, chirp_rate_hz_s,
                                             sweep_mhz=(float(freqs.min()), float(freqs.max())))
            sfig.savefig(spectrogram_path, dpi=120)
            plt.close(sfig)
        cmd = [exe, "-y", "-loglevel", "error", "-i", silent, "-i", wav, "-c:v", "copy", "-c:a", "aac",
               "-b:a", "128k", "-shortest", out_path]
        subprocess.run(cmd, check=True)
    finally:
        for f in (silent,) + (() if wav_path else (wav,)):
            if os.path.exists(f):
                os.remove(f)
        if os.path.isdir(tmpdir) and not os.listdir(tmpdir):
            os.rmdir(tmpdir)
    return out_path


def plot_sounding_spectrogram(samples: np.ndarray, sample_rate: int, chirp_rate_hz_s: float = 150e3,
                              f_band_hz: tuple[float, float] | None = None, sweep_mhz: tuple[float, float] | None = None):
    """Spectrogram of the soundtrack with a second axis in group range: an ionogram you can hear."""
    import matplotlib.pyplot as plt

    from .plots import INK2, _style

    x = samples.astype(float) / 32768.0
    fig, ax = plt.subplots(figsize=(9, 3.6), constrained_layout=True)
    ax.specgram(x, NFFT=2048, Fs=sample_rate, noverlap=1536, cmap="magma", rasterized=True)
    if f_band_hz is None:
        f_band_hz = (400.0, 1200.0)
    ax.set_ylim(*f_band_hz)
    label = "Time (s)"
    if sweep_mhz:
        label += f"  ·  sweep {sweep_mhz[0]:g} → {sweep_mhz[1]:g} MHz"
    ax.set_xlabel(label)
    ax.set_ylabel("Beat tone (Hz)")
    sec = ax.secondary_yaxis("right", functions=(lambda f: f * C_KM_S / chirp_rate_hz_s,
                                                 lambda g: g * chirp_rate_hz_s / C_KM_S))
    sec.set_ylabel("Group range (km)")
    sec.tick_params(labelsize=8, colors=INK2)
    ax.set_title("Sounding audio: each whistle is a propagation mode, pitch = group delay", fontsize=10, loc="left")
    _style(ax)
    ax.grid(False)
    return fig
