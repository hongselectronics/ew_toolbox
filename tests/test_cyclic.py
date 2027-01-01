import sys

import numpy as np
import pytest

from ew_toolbox.modclass import cyclo as C
from ew_toolbox.modclass import identify as I
from ew_toolbox.modclass import signals as S


def _sig(cls, snr=20, seed=3, channel=None):
    x, fs, truth = S.make(cls, snr, np.random.default_rng(seed), channel=channel)
    return x, fs, truth


def test_symbol_rate_from_the_non_conjugate_plane():
    x, fs, truth = _sig("QPSK")
    f = C.features(x, fs)
    assert abs(abs(f.rate_hz) - truth["baud"]) < 5 and f.rate_snr > 4


def test_conjugate_feature_sits_at_twice_the_carrier():
    x, fs, _ = _sig("BPSK")
    shift = 300.0
    y = x * np.exp(2j * np.pi * shift * np.arange(len(x)) / fs)
    f0, f1 = C.features(x, fs), C.features(y, fs)
    assert f1.conj_snr > 4 and abs((f1.conj_hz - f0.conj_hz) - 2 * shift) < 10


def test_white_noise_has_no_feature():
    rng = np.random.default_rng(1)
    z = rng.standard_normal(48000) + 1j * rng.standard_normal(48000)
    f = C.features(z, 9600.0)
    assert f.rate_snr < 2.5 and f.conj_snr < 2.5


@pytest.mark.parametrize("channel", [None, "poor"])
def test_circular_constellations_have_a_flat_conjugate_plane(channel):
    for cls in ("QPSK", "8PSK", "QAM"):
        assert C.features(*_sig(cls, channel=channel)[:2]).conj_snr < I.CYCLIC_MIN
    for cls in ("BPSK", "MSK", "2FSK", "AM"):
        assert C.features(*_sig(cls, channel=channel)[:2]).conj_snr > I.CYCLIC_MIN


def test_plane_puts_coherence_one_on_the_power_spectrum():
    x, fs, _ = _sig("QPSK")
    c = C.fam(x, fs)
    i0 = int(np.argmin(np.abs(c.alpha)))
    assert np.nanmax(c.plane[i0]) > 0.95


def test_cyclic_check_turns_faded_fsk_and_msk_away_from_psk():
    wrong_before = wrong_after = 0
    for cls in ("4FSK", "MSK"):
        for t in range(4):
            x, fs, _ = S.make(cls, 20, np.random.default_rng([7, t]), channel="poor")
            b, a = I.identify(x, fs, cyclic=False), I.identify(x, fs)
            wrong_before += b.label in ("8PSK", "OQPSK", "QPSK", "QAM")
            wrong_after += a.label in ("8PSK", "OQPSK", "QPSK", "QAM")
    assert wrong_before >= 4 and wrong_after == 0


def test_cyclic_check_leaves_clean_psk_alone():
    for cls in ("QPSK", "8PSK", "QAM", "OQPSK"):
        x, fs, _ = _sig(cls, snr=20)
        assert I.identify(x, fs).label == cls


def test_short_box_is_refused_or_shrunk():
    rng = np.random.default_rng(2)
    z = rng.standard_normal(300) + 1j * rng.standard_normal(300)
    c = C.fam(z, 8000.0)
    assert c.plane.shape[1] == 128
    with pytest.raises(ValueError):
        C.fam(z[:50], 8000.0)


def test_command(tmp_path, monkeypatch, capsys):
    from ew_toolbox import cli
    out = tmp_path / "c.png"
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "cyclic-spectrum", "--out", str(out)])
    cli.main()
    text = capsys.readouterr().out
    assert (tmp_path / "c_bpsk.png").exists() and (tmp_path / "c_qpsk.png").exists()
    assert "poor" in text and "conjugate" in text


def test_summary_and_identifier_use_one_threshold():
    assert C.FEATURE_MIN == I.CYCLIC_MIN
