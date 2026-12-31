import sys

import numpy as np
import pytest

from ew_toolbox.modclass import identify as I
from ew_toolbox.modclass import signals as S


def test_noise_added_to_the_asked_snr_in_occupied_band():
    rng = np.random.default_rng(0)
    x, fs, tr = S.psk("QPSK", rng=rng)
    y = S.add_noise(x, fs, 10.0, rng)
    f = I.features(y, fs)
    assert abs(f.snr_db - 10.0) < 1.0
    assert abs(f.bandwidth_hz - S.occupied_bandwidth(x, fs)) < 0.1 * f.bandwidth_hz


@pytest.mark.parametrize("cls", S.CLASSES)
def test_every_class_is_named_at_15_db(cls):
    for t in range(2):
        x, fs, truth = S.make(cls, 15.0, np.random.default_rng([7, t, S.CLASSES.index(cls)]))
        r = I.identify(x, fs)
        assert r.label == truth["class"], (cls, r.summary())
        assert r.confidence >= 0.5 and r.evidence


def test_noise_alone_is_noise():
    for t in range(6):
        rng = np.random.default_rng(t)
        x = rng.standard_normal(20000) + 1j * rng.standard_normal(20000)
        assert I.identify(x, 9600.0).label == "Noise"


def test_measurements_match_the_signal():
    rng = np.random.default_rng(3)
    x, fs, _ = S.cpfsk(4, baud=1200, spacing=1.0, rng=rng)
    r = I.identify(S.add_noise(x, fs, 20, rng), fs)
    assert r.features.levels == 4 and abs(r.features.level_spacing_hz - 1200) < 120
    assert abs(r.features.fsk_baud - 1200) < 20
    x, fs, _ = S.cw(wpm=25, seconds=6, rng=rng)
    r = I.identify(S.add_noise(x, fs, 20, rng), fs)
    assert r.label == "CW" and abs(1.2 / r.features.dit_s - 25) < 3
    for sb in ("USB", "LSB"):
        x, fs, _ = S.ssb(sb, rng=rng)
        r = I.identify(S.add_noise(x, fs, 15, rng), fs)
        assert r.params["sideband"] == sb
    x, fs, _ = S.ofdm(rng=rng)
    r = I.identify(S.add_noise(x, fs, 15, rng), fs)
    assert abs(1 / r.features.cp_symbol_s - 41.667) < 1
    x, fs, _ = S.chirp(10, 20000, rng=rng)
    r = I.identify(S.add_noise(x, fs, 15, rng), fs)
    assert abs(r.features.sweeps_per_s - 10) < 1


def test_variants_outside_the_test_suite():
    rng = np.random.default_rng(11)
    cases = [(S.psk("QPSK", rolloff=0.2, rng=rng), "QPSK"), (S.psk("8PSK", baud=2400, rng=rng), "8PSK"),
             (S.cpfsk(2, spacing=0.5, bt=0.5, rng=rng), "MSK"), (S.cpfsk(16, spacing=1.0, rng=rng), "MFSK"),
             (S.cpfsk(2, baud=45.45, spacing=170 / 45.45, rng=rng), "2FSK"),
             (S.ofdm(carriers=20, spacing_hz=100, guard=0.25, rng=rng), "Multicarrier"),
             (S.chirp(1, 5000, seconds=4, rng=rng), "Chirp")]
    for (x, fs, tr), want in cases:
        bw = tr.get("bandwidth99_hz") or S.occupied_bandwidth(x, fs)
        r = I.identify(S.add_noise(x, fs, 20, rng, bw), fs)
        assert r.label == want, (want, r.summary())


def test_low_snr_says_unknown_rather_than_guess():
    cv = I.curves(snrs=(0, 15), trials=4, classes=("8PSK", "QPSK", "FM"), seed=2)
    for c, row in cv.items():
        assert row[15][0] == 4, c
        assert row[0][1] <= 1, c          # at 0 dB a confident wrong class is rare: Unknown or Noise instead


def test_cut_moves_and_decimates_a_box():
    rng = np.random.default_rng(5)
    x, fs, _ = S.psk("BPSK", rng=rng)
    wide = np.repeat(x, 4) * np.exp(2j * np.pi * 9000 / (4 * fs) * np.arange(4 * len(x)))
    y, fs2 = I.cut(wide, 4 * fs, 9000, 2000)
    assert fs2 < 4 * fs
    assert I.identify(y, fs2).label == "BPSK"


def test_command_runs(tmp_path, monkeypatch, capsys):
    from ew_toolbox import cli
    out = tmp_path / "si.png"
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "signal-id", "--snr", "20", "--out", str(out)])
    cli.main()
    text = capsys.readouterr().out
    assert "of 15 named right" in text and out.exists()
