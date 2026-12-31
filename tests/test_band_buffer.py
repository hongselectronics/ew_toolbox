import sys

import numpy as np
import pytest

from ew_toolbox.search import retro as R


def test_ring_buffer_keeps_the_last_stretch_with_its_times():
    buf = R.BandBuffer(1000.0, seconds=2.0)
    x = np.arange(5000).astype(np.complex64)
    for i in range(0, 5000, 300):
        buf.push(x[i:i + 300])
    assert buf.now_s == pytest.approx(5.0) and buf.oldest_s == pytest.approx(3.0)
    w = buf.window(3.5, 4.0)
    assert np.array_equal(w.real, np.arange(3500, 4000))
    with pytest.raises(ValueError, match="gone"):
        buf.window(2.5, 3.2)
    with pytest.raises(ValueError, match="arrived"):
        buf.window(4.5, 5.5)
    buf.push(np.ones(100, np.complex64), lost=50)       # dropped samples keep later times right
    assert buf.now_s == pytest.approx(5.15) and buf.lost == 50
    assert np.all(buf.window(5.0, 5.05) == 0) and np.all(buf.window(5.05, 5.15) == 1)


def test_box_moves_a_signal_to_zero_and_decimates():
    fs = 48000.0
    t = np.arange(int(2 * fs)) / fs
    buf = R.BandBuffer(fs, 4.0)
    buf.push(np.exp(2j * np.pi * 10000 * t) + 0.01)
    y, fs2 = buf.box(0.5, 1.5, 9000, 11000)
    assert fs2 < fs / 4
    f = np.fft.fftfreq(len(y), 1 / fs2)[np.argmax(np.abs(np.fft.fft(y)))]
    assert abs(f) < 5


def test_auto_boxes_find_and_name_signals_after_they_end():
    plan = [("BPSK", 1, 4, -12000, 15), ("2FSK", 6, 12, 8000, 15), ("CW", 2, 14, -3000, 15)]
    x, bursts = R.demo_band(16.0, 48000.0, seed=3, plan=plan)
    buf = R.BandBuffer(48000.0, 16.0)
    step = 4800
    buf.feed(x[i:i + step] for i in range(0, len(x), step))
    boxes = R.auto_boxes(buf)
    for b in boxes:
        R.identify_box(buf, b, others=boxes)
    pairs = R.match(boxes, bursts)
    assert all(bx is not None for _, bx in pairs)
    assert sum(bx.label == b.cls for b, bx in pairs) >= 2
    # the BPSK burst ended at 4 s; at 16 s it is still in memory and still BPSK
    first = bursts[0]
    late = R.Box(first.t0, first.t1, first.f_hz - 1500, first.f_hz + 1500)
    assert R.identify_box(buf, late, pad=0.0).label == "BPSK"


def test_command_runs(tmp_path, monkeypatch, capsys):
    from ew_toolbox import cli
    out = tmp_path / "bb.png"
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "band-buffer", "--seconds", "20", "--fs", "96000",
                                      "--out", str(out)])
    cli.main()
    text = capsys.readouterr().out
    assert "Auto detect found" in text and "named right" in text and out.exists()
