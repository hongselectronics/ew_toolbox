import numpy as np
import pytest

from ew_toolbox.search import (
    Lockout,
    SearchConfig,
    auto_nfft,
    demo_scene,
    detect,
    frame_runs,
    load_iq,
    match_truth,
    run_search,
)
from ew_toolbox.search.channel import (
    CTCSS_TONES,
    ctcss_scan,
    fm_discriminator,
    goertzel_power,
    kaiser_lowpass,
    os_channelize,
)
from ew_toolbox.search.events import Event, apply_lockouts, schedule_leases
from ew_toolbox.search.spectrum import (
    blackmanharris,
    calibrate_bias,
    db,
    ema_frames,
    enbw_bins,
    floor_estimate,
    pfa_ema,
    pfa_gamma,
    stft_psd,
    threshold_for_pfa,
    threshold_for_pfa_ema,
)
from ew_toolbox.search.timebase import SampleClock, dd_add

LOCKOUTS = [Lockout(-222e3, -218e3, "discard", "known CW beacon"), Lockout(-90e3, -10e3, "deprioritize", "data bursts")]


@pytest.fixture(scope="module")
def scene():
    return demo_scene()


@pytest.fixture(scope="module")
def result(scene):
    x, fs, _ = scene
    return run_search(x, fs, lockouts=[Lockout(lk.f1, lk.f2, lk.mode, lk.why) for lk in LOCKOUTS])


def test_window_and_psd_calibration():
    assert enbw_bins(np.ones(256)) == pytest.approx(1.0)
    assert enbw_bins(blackmanharris(4096)) == pytest.approx(2.0, abs=0.01)
    rng = np.random.default_rng(0)
    fs = 1e6
    nz = (rng.standard_normal(400_000) + 1j * rng.standard_normal(400_000)) / np.sqrt(2)      # unit power
    _, f, p = stft_psd(nz.astype(np.complex64), fs, 1024, 512, blackmanharris(1024))
    assert p.mean() * fs == pytest.approx(1.0, rel=0.02)                                      # density integrates to power
    assert f[0] == -fs / 2 and p.shape[1] == 1024


def test_false_alarm_theory_matches_simulation():
    assert threshold_for_pfa(1e-4, 1) == pytest.approx(10 * np.log10(-np.log(1e-4)), abs=1e-6)   # 9.64 dB
    for k in (4, 16):
        assert pfa_gamma(threshold_for_pfa(1e-3, k), k) == pytest.approx(1e-3, rel=1e-6)
    assert threshold_for_pfa(1e-4, 16) < threshold_for_pfa(1e-4, 4) < threshold_for_pfa(1e-4, 1)
    rng = np.random.default_rng(1)
    avg = (rng.standard_normal((4, 400_000)) ** 2 + rng.standard_normal((4, 400_000)) ** 2).mean(0) / 2
    assert (avg > 10 ** 0.5).mean() == pytest.approx(pfa_gamma(5.0, 4), rel=0.1)


def test_exponential_average_has_a_heavier_tail_than_the_gamma_law():
    rng = np.random.default_rng(4)
    acc, hits, n = np.zeros(100_000), {3.0: 0, 4.0: 0}, 0
    for k in range(260):                                         # independent frames, gain 0.2
        acc = 0.8 * acc + 0.2 * rng.exponential(size=acc.size)
        if k >= 60:
            n += acc.size
            for t in hits:
                hits[t] += int((acc > 10 ** (t / 10)).sum())
    for t, c in hits.items():
        assert c / n == pytest.approx(pfa_ema(t, 0.2), rel=0.08)
    assert pfa_ema(6.0, 0.2) == pytest.approx(6.5e-7, rel=0.02)
    assert pfa_ema(6.0, 0.2) > 20 * pfa_gamma(6.0, 9)            # K = (2 - alpha) / alpha has the same variance
    assert pfa_ema(9.6427, 0.999999, terms=3) == pytest.approx(1e-4, rel=0.01)   # no averaging: one exponential
    assert threshold_for_pfa_ema(1e-6, 0.2) == pytest.approx(5.91, abs=0.02)


def test_floor_estimate_ignores_signals(scene):
    x, fs, _ = scene
    n = 4096
    win = blackmanharris(n)
    seg = x[int(3.0 * fs): int(3.6 * fs)]                       # A, C and D are all on
    p_db = db(ema_frames(stft_psd(seg, fs, n, n // 2, win)[2], 0.2))[30:]
    bias = calibrate_bias(fs, n, n // 2, win, 0.2)
    floor = floor_estimate(p_db) + bias
    assert 0.5 < bias < 2.0
    assert np.abs(floor - db(1 / fs)).max() < 1.0               # true floor: unit noise power over fs
    climbed = floor_estimate(p_db, med_blocks=3) + bias         # median narrower than the QPSK signal
    assert climbed.max() > db(1 / fs) + 3.0


def test_frame_runs_closes_small_gaps():
    f = np.arange(40.0)
    m = np.zeros(40, bool)
    m[[5, 6, 7, 9, 10, 20, 30, 31, 32, 33]] = True
    assert frame_runs(m, f, gap_bins=3, min_bins=3) == [(5.0, 10.0), (30.0, 33.0)]
    assert frame_runs(m, f, gap_bins=1, min_bins=3) == [(5.0, 7.0), (30.0, 33.0)]
    assert frame_runs(np.zeros(40, bool), f) == []


def test_every_signal_is_detected_with_the_right_times(result, scene):
    _, _, truth = scene
    det = result.detection
    assert len(det.events) == 6                                  # no false events
    for s, e in match_truth(det.events, truth):
        assert e is not None, s.name
        assert abs(e.t1 - s.t1) < 0.06 and abs(e.t2 - s.t2) < 0.06
        assert abs(e.fc - s.fc_hz) < (1.5e3 if s.kind != "QPSK" else 3e3)
    qpsk = [e for s, e in match_truth(det.events, truth) if s.kind == "QPSK"]
    assert all(45e3 < e.bw < 70e3 for e in qpsk)                 # 50 kBd with 35 % excess bandwidth


def test_hang_time_keeps_a_fading_signal_in_one_piece(scene):
    x, fs, _ = scene
    seg = x[int(1.9 * fs): int(5.7 * fs)]
    def n_near(cfg):
        return sum(abs(e.fc - 330e3) < 10e3 for e in detect(seg, fs, cfg).events)
    assert n_near(SearchConfig()) == 1
    assert n_near(SearchConfig(min_down_s=0.0)) > 3


def test_lockouts_leases_and_demodulation(result):
    assert len(result.events) == 5 and all(abs(e.fc + 220e3) > 5e3 for e in result.events)    # beacon discarded
    assert [e.priority for e in result.events] == [1, 0, 1, 0, 0]
    log = "\n".join(result.log)
    assert "PREEMPT" in log and "DENIED" in log                  # two channels are not enough at t = 2 and 3 s
    tones = {round(result.events[i].fc / 1e3): c for i, c in result.ctcss.items() if c.tone_hz is not None}
    assert tones[150].tone_hz == 100.0 and tones[330].tone_hz == 131.8
    assert tones[150].lock_fraction > 0.9
    assert tones[150].reverse_burst_s == pytest.approx(4.6 - 0.18, abs=0.08)
    assert tones[330].reverse_burst_s == pytest.approx(5.5 - 0.18, abs=0.08)


def test_unmodulated_carrier_gets_no_tone(scene):
    x, fs, _ = scene
    res = run_search(x[: int(3 * fs)], fs, SearchConfig(n_channels=4))        # no lockouts: the beacon is leased
    beacon = [i for i, e in enumerate(res.events) if abs(e.fc + 220e3) < 3e3]
    assert len(beacon) == 1 and res.ctcss[beacon[0]].times.size > 4
    assert res.ctcss[beacon[0]].tone_hz is None and res.ctcss[beacon[0]].reverse_burst_s is None
    assert not any("DENIED" in s or "PREEMPT" in s for s in res.log)


def test_enough_channels_means_nothing_is_denied():
    ev = [Event(0.0, 2.0, 1e3, 2e3), Event(0.5, 1.5, 5e3, 6e3), Event(1.0, 3.0, 9e3, 10e3)]
    kept, log = apply_lockouts(ev, [Lockout(4e3, 7e3, "deprioritize")])
    assert [e.priority for e in kept] == [1, 0, 1] and not log
    assert not any("DENIED" in s or "PREEMPT" in s for s in schedule_leases(kept, 3))
    assert sorted(e.channel for e in kept) == [0, 1, 2]
    ev2 = [Event(0.0, 2.0, 1e3, 2e3, priority=0), Event(1.0, 3.0, 9e3, 10e3)]
    log = schedule_leases(ev2, 1)
    assert any("PREEMPT" in s for s in log) and ev2[0].lease == (0.0, 1.0) and ev2[1].channel == 0


def test_kaiser_filter_meets_its_specification():
    fs, f_pass, f_trans = 1e6, 6.25e3, 3e3
    h = kaiser_lowpass(fs, f_pass, f_trans, 70.0)
    assert len(h) % 2 == 1 and 1100 < len(h) < 1500
    f = np.fft.rfftfreq(1 << 16, 1 / fs)
    mag = db(np.abs(np.fft.rfft(h, 1 << 16)) ** 2)
    assert mag[f > f_pass + f_trans].max() < -68.0
    assert np.abs(mag[f < f_pass]).max() < 0.01


def test_overlap_save_channelizer_matches_mix_filter_decimate():
    rng = np.random.default_rng(3)
    fs, decim, n = 1e6, 32, 150_000
    t = np.arange(n)
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.1 + np.exp(2j * np.pi * 151.2e3 * t / fs)
    h = kaiser_lowpass(fs, 6.25e3, 3e3, 70.0)
    fc = 150e3 + 37.0                                            # deliberately not bin-aligned
    ch = os_channelize(x, fs, [fc], h, decim)[0]
    f_bin = round(fc / fs * 8192) * fs / 8192
    ref = np.convolve(x * np.exp(-2j * np.pi * f_bin * t / fs), h)[:n][::decim]
    ref = ref * np.exp(-2j * np.pi * (fc - f_bin) * t[::decim] / fs)
    m, k = len(h) // decim + 1, min(len(ch), len(ref))
    assert np.abs(ch[m:k] - ref[m:k]).max() / np.abs(ref[m:k]).max() < 1e-4
    tone = fm_discriminator(ch[m:k], fs / decim)
    assert np.median(tone) == pytest.approx(151.2e3 - fc, abs=20.0)


def test_goertzel_and_ctcss_scan():
    fs_a = 1250.0
    t = np.arange(int(3 * fs_a)) / fs_a
    rng = np.random.default_rng(2)
    audio = 500 * np.sin(2 * np.pi * 123.0 * t) + 200 * rng.standard_normal(t.size)
    seg = audio[:1250]
    direct = np.abs(np.exp(-2j * np.pi * np.outer(CTCSS_TONES, np.arange(1250)) / fs_a) @ seg) ** 2
    assert np.allclose(goertzel_power(seg, CTCSS_TONES, fs_a), direct, rtol=1e-6)
    c = ctcss_scan(audio, fs_a)
    assert c.tone_hz == 123.0 and c.lock_fraction == 1.0
    assert ctcss_scan(200 * rng.standard_normal(t.size), fs_a).tone_hz is None
    assert sum(ctcss_scan(rng.standard_normal(1600), fs_a).tone_hz is not None for _ in range(300)) == 0
    assert ctcss_scan(audio[:500], fs_a).times.size == 0         # shorter than one window


def test_other_sample_rates_levels_and_a_dc_spike():
    assert [auto_nfft(fs) for fs in (250e3, 1e6, 2.4e6, 8e6)] == [1024, 4096, 8192, 32768]
    x, fs, truth = demo_scene(7, 2e6, 3.0)
    assert [s.name for s in truth] == ["A", "B", "C", "D"] and max(s.t2 for s in truth) == 3.0
    x = (0.01 * x + 0.004 * (1 + 0.5j)).astype(np.complex64)    # a quiet capture with LO leakage at the centre
    res = run_search(x, fs, SearchConfig(n_channels=4), [Lockout(-2e3, 2e3), Lockout(-222e3, -218e3)])
    assert res.detection.rbw_hz == pytest.approx(488.6, abs=1.0)                # same resolution as at 1 MS/s
    assert sum(e.f1 <= 0 <= e.f2 for e in res.detection.events) == 1           # the DC spike is seen ...
    assert not any(e.f1 <= 0 <= e.f2 for e in res.events)                      # ... and locked out
    for s, e in match_truth(res.detection.events, truth):
        assert e is not None and abs(e.t1 - s.t1) < 0.06, s.name
    tones = {round(res.events[i].fc / 1e3): c.tone_hz for i, c in res.ctcss.items()}
    assert tones[150] == 100.0
    with pytest.raises(ValueError, match="need at least"):
        detect(x[:50_000], fs)


def test_figure_and_report(result, scene):
    import matplotlib
    matplotlib.use("Agg")
    from ew_toolbox.search import report_lines
    from ew_toolbox.search.plots import plot_search

    text = "\n".join(report_lines(result, scene[2]))
    assert "CTCSS 100.0 Hz" in text and "CTCSS 131.8 Hz" in text and "MISSED" not in text
    fig = plot_search(result, scene[2], LOCKOUTS)
    assert len(fig.axes) == 4
    matplotlib.pyplot.close(fig)
    from ew_toolbox.search.plots import plot_sensitivity

    fig = plot_sensitivity([4, 8, 12], {"3 bins": [0.0, 0.3, 1.0], "1 bin": [0.8, 1.0, 1.0]}, [4.0, 5.0, 6.0],
                           [9e-4, 4e-5, 7e-7], bins_tested=60_000_000)
    assert len(fig.axes) == 2 and len(fig.axes[1].lines) == 3    # gamma law, exact law, measured points
    matplotlib.pyplot.close(fig)


def test_animation_of_the_search(result, scene, tmp_path):
    from PIL import Image

    from ew_toolbox.search.plots import animate_search

    out = tmp_path / "search.gif"
    frames = animate_search(result, out, scene[2], frame_s=0.5, fps=4, dpi=50)
    assert frames == 12 + 6                                         # six seconds in half-second steps, then a hold
    with Image.open(out) as im:
        assert im.size[0] == 500 and abs(im.size[1] - 330) <= 1      # Matplotlib versions round the height either way
        early = np.asarray(im.convert("RGB")).astype(int)
        im.seek(im.n_frames - 1)
        late = np.asarray(im.convert("RGB")).astype(int)
    # at the start most of the spectrum panel is still blank; by the end it has filled in
    panel = (slice(60, 140), slice(60, 480))
    assert (early[panel].min(axis=2) > 250).mean() > 0.8 and (late[panel].min(axis=2) > 250).mean() < 0.2


def test_double_double_timestamps_do_not_drift():
    t0, fs, steps = 1_765_650_000.0, 1e9, 100_000
    naive, hi, lo = t0, t0, 0.0
    for _ in range(steps):
        naive += 1 / fs
        hi, lo = dd_add(hi, lo, 1 / fs)
    exact = steps / fs
    assert abs(((hi - t0) + lo) - exact) < 1e-15
    assert abs((naive - t0) - exact) > 1e-7                      # float64 cannot hold 1 ns steps at this scale
    assert SampleClock(t0, fs).offset(3 * int(fs) + 12345) == pytest.approx(3 + 12345e-9, abs=1e-15)


def test_load_iq_formats(tmp_path):
    rng = np.random.default_rng(0)
    x = (rng.uniform(-0.9, 0.9, 1000) + 1j * rng.uniform(-0.9, 0.9, 1000)).astype(np.complex64)
    x.tofile(tmp_path / "a.cf32")
    assert np.array_equal(load_iq(tmp_path / "a.cf32"), x)
    np.round(np.column_stack([x.real, x.imag]) * 32768).astype(np.int16).tofile(tmp_path / "a.sc16")
    assert np.allclose(load_iq(tmp_path / "a.sc16", "sc16"), x, atol=1e-4)
    np.round(np.column_stack([x.real, x.imag]) * 127.5 + 127.5).astype(np.uint8).tofile(tmp_path / "a.cu8")
    assert np.allclose(load_iq(tmp_path / "a.cu8", "cu8"), x, atol=0.01)
    assert load_iq(tmp_path / "a.cf32", seconds=0.0005, fs=1e6).size == 500
    for fmt in ("cf32", "sc16", "cu8"):
        part = load_iq(tmp_path / f"a.{fmt}", fmt, fs=1e6, seconds=0.0002, start_s=0.0003)
        assert part.size == 200 and np.allclose(part, x[300:500], atol=0.01)
