import numpy as np
import pytest

from ew_toolbox.iq import (
    ChannelizerConfig,
    align,
    detect_pulses,
    detect_pulses_channelized,
    random_iq_scenario,
    run_pipeline,
    simulate_channel,
    synthesize,
)

FS = 20e6


def capture(pulses, n=40_000, snr_db=45.0, seed=0):
    """Noise plus rectangular pulses given as (start s, width s, carrier Hz, amplitude)."""
    rng = np.random.default_rng(seed)
    sigma = 10 ** (-snr_db / 20) / np.sqrt(2)
    x = sigma * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    t = np.arange(n) / FS
    for t0, pw, f, a in pulses:
        env = np.clip((t - t0) / 50e-9, 0, 1) * np.clip((t0 + pw - t) / 50e-9, 0, 1)
        x += a * env * np.exp(2j * np.pi * f * t)
    return x.astype(np.complex64)


def test_two_pulses_that_overlap_in_time_are_both_measured():
    truth = [(400e-6, 6e-6, 3.3e6, 0.5), (403e-6, 5e-6, -4.2e6, 0.3)]
    x = capture(truth)
    wide, _ = detect_pulses(x, FS)
    assert len(wide) == 1 and abs(wide.freq[0] - 3.3e6) > 200e3  # one merged pulse with a frequency of neither
    chan, info = detect_pulses_channelized(x, FS)
    assert len(chan) == 2 and info.n_raw > 2                     # leakage was seen and removed
    for t0, pw, f, a in truth:
        j = int(np.argmin(np.abs(chan.freq - f)))
        assert abs(chan.freq[j] - f) < 30e3
        assert abs(chan.toa[j] - t0) < 0.1e-6
        assert abs(chan.pw[j] - pw) / pw < 0.05
        assert abs(chan.amp[j] - 20 * np.log10(a)) < 0.5


@pytest.mark.parametrize("f", [3.3e6, -1.4e6, 8.2e6])
def test_one_strong_pulse_gives_one_detection(f):
    x = capture([(500e-6, 4e-6, f, 0.7)])
    chan, info = detect_pulses_channelized(x, FS)
    assert len(chan) == 1 and info.n_edge_spikes >= 2            # edge transients in other channels were dropped
    assert abs(chan.freq[0] - f) < 30e3 and abs(chan.pw[0] - 4e-6) < 0.2e-6


def test_dc_offset_does_not_create_pulses():
    x = capture([(500e-6, 4e-6, 3.3e6, 0.5)]) + np.complex64(0.05 + 0.02j)       # LO leakage at the centre
    chan, _ = detect_pulses_channelized(x, FS)
    assert len(chan) == 1 and abs(chan.freq[0] - 3.3e6) < 30e3


def test_short_pulse_on_a_channel_boundary_is_one_pulse():
    x = capture([(500e-6, 0.6e-6, -5.0e6, 0.5)])                 # channels are centred at -6.25 and -3.75 MHz
    chan, info = detect_pulses_channelized(x, FS)
    assert len(chan) == 1 and info.n_split >= 1
    assert abs(chan.freq[0] + 5.0e6) < 150e3
    assert abs(chan.amp[0] - 20 * np.log10(0.5)) < 2.0


@pytest.mark.parametrize("f", [-5.0e6, -5.1e6, -4.6e6])
def test_long_pulse_near_a_channel_boundary_keeps_its_amplitude(f):
    chan, info = detect_pulses_channelized(capture([(500e-6, 4e-6, f, 0.5)]), FS)   # both neighbours see it whole
    assert len(chan) == 1 and info.n_split == 1
    assert abs(chan.amp[0] - 20 * np.log10(0.5)) < 0.3 and abs(chan.freq[0] - f) < 30e3


def test_noise_alone_gives_nothing():
    chan, info = detect_pulses_channelized(capture([], n=400_000), FS)
    assert len(chan) == 0 and info.spacing_hz == 2.5e6 and info.fs_channel == 5e6


def test_channel_count_must_be_a_power_of_two():
    with pytest.raises(ValueError, match="power of two"):
        detect_pulses_channelized(capture([]), FS, channelizer=ChannelizerConfig(n_channels=6))


def test_dense_scene_detection_improves():
    sc = random_iq_scenario(8, fs=FS, seed=1)
    wave = synthesize(sc, FS)
    rx = simulate_channel(wave.iq, FS, wave.iq.size, snr_db=45.0, seed=1)
    reports = {}
    for name, det in (("wide", detect_pulses(rx, FS)[0]), ("chan", detect_pulses_channelized(rx, FS)[0])):
        reports[name] = align(det, wave.truth, wave.period_s, rx.size / FS)[1]
    assert reports["wide"].pd < 0.90                             # 15 % of the pulses overlap another
    assert reports["chan"].pd > 0.95 and reports["chan"].false_frac < 0.08
    assert reports["chan"].toa_err_ns_median < 30 and reports["chan"].pw_err_pct_median < 5
    r = run_pipeline(wave, rx, FS, "sdif", channels=8)
    assert r.score.recovery == 1.0 and r.alignment.pd == pytest.approx(reports["chan"].pd)


def test_figure():
    import matplotlib
    matplotlib.use("Agg")
    from ew_toolbox.iq.plots import find_overlap, plot_channelized

    wave = synthesize(random_iq_scenario(8, fs=FS, seed=1), FS)
    rx = simulate_channel(wave.iq, FS, wave.iq.size, snr_db=45.0, seed=1)
    window = find_overlap(wave.truth)
    assert window is not None and 3e-6 < window[1] - window[0] < 30e-6
    fig = plot_channelized(rx, FS, window, wave.truth, 0.0, {"8 emitters": (0.86, 0.98)})
    assert len(fig.axes) == 3
    matplotlib.pyplot.close(fig)
    quiet = synthesize(random_iq_scenario(1, fs=FS, seed=3), FS)
    assert find_overlap(quiet.truth) is None                     # one emitter never overlaps itself
