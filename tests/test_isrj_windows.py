"""Interrupted-sampling jamming with shaped slices: window spectra, predicted and simulated false targets."""

import numpy as np
import pytest

from ew_toolbox.drfm import core as D
from ew_toolbox.drfm import demos


@pytest.mark.parametrize("kind", ["rect", "hann", "hamming", "blackman", "flattop"])
def test_window_spectrum_matches_fft(kind):
    w = D.sampling_window(kind, 512)
    W = np.abs(np.fft.fft(w, 512 * 16)) / 512
    x = np.arange(512 * 16) / 16
    assert np.abs(W[:400] - D.window_spectrum(kind, x[:400])).max() < 2e-3     # sampled edges: a small Dirichlet error
    assert D.window_spectrum(kind, 0.0) == pytest.approx(D.COSINE_WINDOWS[kind][0])


def test_rect_is_unchanged_and_flattop_spreads():
    ch = D.Chirp()
    assert [q["db"] for q in D.false_targets(ch, 5e-6, 1e-6, 3)] == \
        [q["db"] for q in D.false_targets(ch, 5e-6, 1e-6, 3, window="rect")]
    c = D.window_comparison(5e-6, 1e-6)
    assert c["rect"]["counts"][3.0] == 5 and c["flattop"]["counts"][3.0] >= 3 * c["rect"]["counts"][3.0]
    assert c["flattop"]["step_db"] < c["rect"]["step_db"] / 3
    assert c["rect"]["top_db"] - c["flattop"]["top_db"] == pytest.approx(-20 * np.log10(0.21557895), abs=0.01)


def test_simulated_false_targets_follow_the_prediction():
    ch = D.Chirp()
    p, fs, n = ch.samples(), ch.fs_hz, ch.n
    ref = np.abs(D.matched_filter(np.r_[np.zeros(n), p, np.zeros(n)], p)).max()
    for kind in ("rect", "flattop"):
        mf = np.abs(D.matched_filter(np.r_[np.zeros(n), D.isrj(p, fs, 5e-6, 1e-6, window=kind), np.zeros(n)], p))
        for q in D.false_targets(ch, 5e-6, 1e-6, 4, window=kind):
            if q["order"] < 0 or q["db"] < -40:              # the far side loses a little at the pulse's ends
                continue
            i = n + int(round(q["delay_s"] * fs))
            assert 20 * np.log10(mf[i - 2:i + 3].max() / ref) == pytest.approx(q["db"], abs=1.0)


def test_demo_and_command(tmp_path, monkeypatch, capsys):
    import sys

    import matplotlib
    matplotlib.use("Agg")
    lines, figs, data = demos.run_isrj_windows(plots=False)
    assert "3.8 times as many" in lines[-1]
    from ew_toolbox import cli
    out = tmp_path / "w.png"
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "isrj-windows", "--windows", "rect,flattop", "--out", str(out)])
    cli.main()
    assert out.exists() and "flattop against rect" in capsys.readouterr().out
