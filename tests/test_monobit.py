import numpy as np
import pytest

from ew_toolbox.deinterleave import Emitter, PDWs, Receiver, Scenario
from ew_toolbox.iq import random_iq_scenario, run_pipeline, simulate_channel, synthesize
from ew_toolbox.iq.align import overlapped, truth_hits
from ew_toolbox.iq.monobit import (
    PRESETS,
    MonobitConfig,
    capacity_test,
    detect_pulses_monobit,
    dynamic_range_db,
    frame_reports,
    frame_spectra,
    kernel_matrix,
    pick_peaks,
    quantize,
    tone_spurs,
    two_signal_test,
)
from ew_toolbox.iq.plots import monobit_example

FS = 20e6


# --- converter and kernel --------------------------------------------------------------------------------

def test_quantizer_levels():
    x = np.array([0.9 + 0.1j, -0.2 - 0.7j, 0.4 - 0.0j, -1.0 + 1.0j, 3.0 - 3.0j])
    assert np.array_equal(quantize(x, 0), x.astype(np.complex64))
    assert np.array_equal(quantize(x, 1), np.array([0.5 + 0.5j, -0.5 - 0.5j, 0.5 + 0.5j, -0.5 + 0.5j, 0.5 - 0.5j]))
    q = quantize(x, 2, full_scale=1.0)                      # thresholds at 0 and +-0.5; anything beyond full scale clips
    assert np.array_equal(q, np.array([1.5 + 0.5j, -0.5 - 1.5j, 0.5 + 0.5j, -1.5 + 1.5j, 1.5 - 1.5j]))
    assert np.unique(quantize(np.linspace(-1, 1, 1001) + 0j, 4, 1.0).real).size == 16
    assert quantize(x, 2).real.max() == 1.5                 # full scale defaults to the peak of the capture


def test_kernels():
    n = 64
    exact = kernel_matrix(n, "exact")
    k, m = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    assert np.allclose(exact, np.exp(-2j * np.pi * k * m / n), atol=1e-6)
    mono, tri = kernel_matrix(n, "monobit"), kernel_matrix(n, "tribit")
    assert set(np.unique(mono)) == {1, -1, 1j, -1j} and np.all(mono[0] == 1) and np.all(mono[:, 0] == 1)
    assert np.unique(tri).size == 8 and np.allclose(np.abs(tri) ** 2, np.where(np.abs(tri.real * tri.imag) > 0, 2, 1))
    # each approximation is the allowed value nearest in angle to the exact kernel
    assert np.abs(np.angle(mono * np.conj(exact))).max() <= np.pi / 4 + 1e-6
    assert np.abs(np.angle(tri * np.conj(exact))).max() <= np.pi / 8 + 1e-6
    with pytest.raises(ValueError):
        kernel_matrix(n, "quadbit")
    with pytest.raises(ValueError):
        MonobitConfig(kernel="quadbit")


def test_exact_unquantized_path_is_an_fft():
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(640) + 1j * rng.standard_normal(640)).astype(np.complex64)
    cfg = MonobitConfig(nfft=64, hop=16, adc_bits=0, kernel="exact")
    p, start = frame_spectra(x, cfg)
    assert p.shape == (37, 64) and start[1] == 16
    assert np.allclose(p[5], np.abs(np.fft.fft(x[80:144])) ** 2, rtol=1e-4)
    slow = frame_spectra(x, MonobitConfig(nfft=64, hop=16, adc_bits=0, kernel="monobit"))[0]
    assert np.allclose(slow[5], np.abs(kernel_matrix(64, "monobit") @ x[80:144]) ** 2, rtol=1e-4)
    assert frame_spectra(x[:10], cfg)[0].shape == (0, 64)


def test_spurs_sit_where_the_square_wave_series_puts_them():
    n, tone = 64, 3
    order, lev = tone_spurs(MonobitConfig(nfft=n, adc_bits=1, kernel="exact"), tone)        # hard limiter
    assert list(order[:3]) == [tone, (-3 * tone) % n, (5 * tone) % n]
    assert lev[1] == pytest.approx(20 * np.log10(1 / 3), abs=0.1) and lev[2] == pytest.approx(20 * np.log10(1 / 5), abs=0.15)
    order, lev = tone_spurs(MonobitConfig(nfft=n, adc_bits=0, kernel="monobit"), tone)      # four-point kernel
    # bin k answers to an input at -3k and at 5k: k = -1 and k = 39 for a tone in bin 3 (5 x 39 = 195 = 3 mod 64)
    assert list(order[:3]) == [tone, n - 1, 39]
    assert lev[1] == pytest.approx(-9.54, abs=0.1) and lev[2] == pytest.approx(-13.98, abs=0.15)
    _, lev = tone_spurs(MonobitConfig(nfft=n, adc_bits=0, kernel="exact"), tone)
    assert lev[1] < -100
    _, lev = tone_spurs(MonobitConfig(nfft=n, adc_bits=2, kernel="tribit"), tone)
    assert -19 < lev[1] < -15                                # the eight-point kernel pushes the spurs down


def test_pick_peaks_blanks_neighbours():
    p = np.zeros((2, 16), np.float32)
    p[0, [3, 4, 9, 15]] = [10, 9, 5, 4]
    p[1, [0, 8]] = [2, 7]
    bins, vals = pick_peaks(p, 3, guard_bins=1)
    assert list(bins[0]) == [3, 9, 15] and list(vals[0]) == [10, 5, 4]       # bin 4 is the first peak's neighbour
    assert list(bins[1][:2]) == [8, 0] and vals[1][2] == 0
    assert p[0, 3] == 10                                                      # the input is not modified


# --- how many signals at once ----------------------------------------------------------------------------

def test_instantaneous_dynamic_range_ranks_the_receivers():
    cfgs = {k: MonobitConfig.preset(k) for k in PRESETS}
    dr = {k: dynamic_range_db(c, 15.0, n_frames=600) for k, c in cfgs.items()}
    assert dr["limiter"] < 3.0 < 5.0 < dr["monobit"] < 8.0 < 9.0 < dr["tribit"] < 13.0
    assert dr["tribit"] < dr["2bit-fft"] + 0.5 < dr["fft-rect"] + 1.5 and dr["fft-rect"] < dr["fft"] - 3.0
    assert two_signal_test(cfgs["monobit"], [4.0], n_frames=600)[0] > 0.95
    assert two_signal_test(cfgs["limiter"], [4.0], n_frames=600)[0] < 0.7
    assert two_signal_test(cfgs["fft"], [16.0], n_frames=600)[0] > 0.97
    with pytest.raises(ValueError):
        MonobitConfig.preset("octobit")


def test_capacity_for_equal_signals():
    c = {k: capacity_test(MonobitConfig.preset(k), (2, 4, 8), n_frames=500) for k in ("fft", "monobit", "limiter")}
    assert c["fft"].min() > 0.98
    assert c["monobit"][0] > 0.99 and c["monobit"][1] > 0.95 and c["monobit"][2] < 0.9
    assert c["limiter"][0] > 0.95 and c["limiter"][1] < 0.93 and c["limiter"][2] < 0.4


# --- pulses ----------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def train():
    sc = Scenario([Emitter("x", "constant", [200e-6], 2.3e6, 12e-6, amp_db=-6.0, start_s=50e-6)],
                  Receiver(band_hz=(-8e6, 8e6)), 10e-3, 3)
    wave = synthesize(sc, FS)
    return wave, simulate_channel(wave.iq, FS, wave.iq.size, snr_db=35.0, seed=1)


@pytest.mark.parametrize("name", PRESETS)
def test_every_receiver_measures_a_clean_pulse_train(train, name):
    wave, rx = train
    pdws, info = detect_pulses_monobit(rx, FS, MonobitConfig.preset(name))
    assert len(pdws) == len(wave.truth) == 50
    assert info.bin_hz == FS / 64 and info.frame_s == pytest.approx(3.2e-6) and info.n_tracks >= 50
    loose = 2.0 if name == "limiter" else 1.0                # a limiter's bin fills less evenly
    assert abs(np.mean(pdws.toa - wave.truth.toa)) < 0.1e-6 and np.abs(pdws.toa - wave.truth.toa).max() < loose * 0.4e-6
    assert np.abs(pdws.pw / wave.truth.pw - 1).max() < loose * 0.05
    assert np.abs(pdws.freq - 2.3e6).max() < 20e3
    if name.startswith("fft"):                               # only an unquantized receiver measures amplitude
        assert np.median(pdws.amp) == pytest.approx(wave.truth.amp[0], abs=0.3)


def test_noise_alone_gives_no_pulses():
    rng = np.random.default_rng(5)
    noise = (rng.standard_normal(400_000) + 1j * rng.standard_normal(400_000)).astype(np.complex64) * 0.01
    for name in PRESETS:
        pdws, info = detect_pulses_monobit(noise, FS, MonobitConfig.preset(name))
        assert len(pdws) <= 1 and info.reports_per_frame[0] > 0.999 * info.n_frames
    assert len(detect_pulses_monobit(noise[:10], FS)[0]) == 0


def test_a_weaker_overlapping_pulse_is_hidden_until_the_strong_one_ends():
    iq, pulses = monobit_example(FS, weaker_db=8.0)
    (s0, e0, f0, _), (s1, e1, f1, _) = pulses
    full, _ = detect_pulses_monobit(iq, FS, MonobitConfig.preset("fft"))
    assert len(full) == 2
    assert np.allclose(full.toa, [s0, s1], atol=0.3e-6) and np.allclose(full.pw, [e0 - s0, e1 - s1], rtol=0.03)
    assert np.allclose(full.freq, [f0, f1], atol=30e3) and full.amp[0] - full.amp[1] == pytest.approx(8.0, abs=0.5)
    mono, _ = detect_pulses_monobit(iq, FS, MonobitConfig.preset("monobit"))
    weak = mono.subset(np.abs(mono.freq - f1) < 200e3)
    assert len(mono) == 2 and len(weak) == 1
    assert weak.toa[0] == pytest.approx(e0, abs=2e-6)            # it appears when the strong pulse ends, 15 us late
    # the eight-point kernel has the range to hold it, and so has the four-point one for a pulse only 3 dB down
    tri, _ = detect_pulses_monobit(iq, FS, MonobitConfig.preset("tribit"))
    iq3, _ = monobit_example(FS, weaker_db=3.0)
    mono3, _ = detect_pulses_monobit(iq3, FS, MonobitConfig.preset("monobit"))
    lim3, _ = detect_pulses_monobit(iq3, FS, MonobitConfig.preset("limiter"))
    for got in (tri, mono3):
        assert len(got) == 2 and np.allclose(got.toa, [s0, s1], atol=0.5e-6) and np.allclose(got.pw, [e0 - s0, e1 - s1], rtol=0.03)
    assert len(lim3) == 2 and lim3.toa[1] > s1 + 10e-6          # a hard limiter does not hold even that


def test_frame_reports_follow_the_frame_not_the_gain():
    iq, _ = monobit_example(FS)
    cfg = MonobitConfig.preset("limiter")
    a = frame_reports(frame_spectra(iq, cfg)[0], cfg)[2]
    b = frame_reports(frame_spectra(1000.0 * iq, cfg)[0], cfg)[2]
    assert np.array_equal(a, b) and a[:, 0].mean() > 0.5
    # a hard limiter's strongest bin can be no more than 10 log10(nfft) dB above its noise level
    power = frame_spectra(iq, cfg)[0]
    assert 10 * np.log10(power.max() / (0.5 * cfg.nfft)) <= 10 * np.log10(cfg.nfft) + 0.01


def test_overlap_mask_and_truth_matching():
    truth = PDWs([0.0, 5e-6, 30e-6, 31e-6, 60e-6], [1e6, 2e6, 1e6, 3e6, 1e6], [10e-6, 2e-6, 5e-6, 1e-6, 5e-6], np.zeros(5),
                 np.arange(5))
    assert list(overlapped(truth)) == [True, True, True, True, False]
    det = PDWs([0.2e-6 + 1e-3, 30.1e-6 + 1e-3, 31e-6 + 1e-3, 80e-6 + 1e-3], [1.05e6, 1e6, 3.5e6, 1e6], [1e-6] * 4, np.zeros(4))
    assert list(truth_hits(det, truth, period_s=2e-3, offset_s=1e-3)) == [True, False, True, False, False]
    assert not truth_hits(PDWs.empty(), truth, 2e-3, 0.0).any()


def test_pipeline_with_a_monobit_receiver():
    wave = synthesize(random_iq_scenario(4, fs=FS, seed=2, pw_range_s=(8e-6, 40e-6), pri_range_s=(300e-6, 3e-3)), FS)
    rx = simulate_channel(wave.iq, FS, wave.iq.size, snr_db=45.0, seed=2)
    full = run_pipeline(wave, rx, FS, monobit=MonobitConfig.preset("fft"))
    mono = run_pipeline(wave, rx, FS, monobit=MonobitConfig.preset("monobit"))
    assert full.alignment.pd > 0.98 and full.alignment.false_frac < 0.03 and full.alignment.toa_err_ns_median < 60
    assert mono.alignment.pd > 0.9 and mono.alignment.toa_err_ns_median < 400
    assert full.detection.n_pulses == len(full.pdws) and full.detection.peak_dbfs < 0


def test_monobit_demo_command(tmp_path, monkeypatch, capsys):
    from ew_toolbox import cli

    out = tmp_path / "monobit.png"
    monkeypatch.setattr("sys.argv", ["ew-toolbox", "iq-monobit-demo", "--seeds", "0", "--frames", "150", "--out", str(out)])
    cli.main()
    text = capsys.readouterr().out
    assert out.stat().st_size > 20_000 and "theory 9.54 and 13.98" in text and "monobit" in text
    assert " 9.51  13.90" in text
