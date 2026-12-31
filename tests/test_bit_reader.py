import sys

import numpy as np
import pytest

from ew_toolbox.modclass import bits as B

TEXT = "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG 0123456789 "


def test_ccir476_has_35_words_of_four_marks_in_ita2_order():
    assert len(B.CCIR476) == 35 and all(bin(k).count("1") == 4 for k in B.CCIR476)
    assert B.CCIR476[0x0F] == "<SIA>" and B.CCIR476[0x78] == "\r" and B.CCIR476[0x5C] == " "
    assert B.CCIR476[0x47] == "A" and B.CCIR476_FIG[0x47] == "-"


def test_ita2_round_trip():
    codes = B.ita2_encode("RYRY 123")
    assert B._shifted(codes, B.ITA2_LETTERS, B.ITA2_FIGURES, 0x1F, 0x1B) == "RYRY 123"
    assert B.ITA2_LETTERS[0x0A] == "R" and B.ITA2_LETTERS[0x15] == "Y"


def test_dsc_words_count_their_zeros():
    for s in (0, 5, 100, 127):
        w = B.dsc_word(s)
        assert len(w) == 10 and B.dsc_valid(w)
        w[0] ^= 1
        assert not B.dsc_valid(w)
    assert B.dsc_word(0)[7:] == [1, 1, 1]                 # seven zeros: 111


@pytest.mark.parametrize("kind,code", [("rtty", "ITA2 start-stop, 1.5 stop bits"), ("ascii", "ASCII start-stop, 8 bits"),
                                       ("sitor", "CCIR 476"), ("psk", "ASCII start-stop, 8 bits")])
def test_reads_text_blind(kind, code):
    x, fs, truth = B.make(kind, TEXT, repeats=2, snr_db=15, rng=3)
    r = B.read(x, fs)
    assert r.best is not None and r.best.code.startswith(code)
    assert "QUICK BROWN FOX" in r.best.text
    assert abs(r.baud - truth["baud"]) / truth["baud"] < 0.04


def test_reads_dsc_words():
    x, fs, truth = B.make("dsc", repeats=2, snr_db=15, rng=4)
    r = B.read(x, fs)
    assert r.best.code.startswith("DSC") and r.best.valid > 0.85


def test_inverted_fsk_is_found():
    x, fs, _ = B.make("sitor", TEXT, repeats=2, snr_db=20, rng=5)
    r = B.read(np.conj(x), fs)
    assert "inverted" in r.best.code and "QUICK BROWN FOX" in r.best.text


def test_noise_reads_as_nothing():
    rng = np.random.default_rng(6)
    fs = 8000.0
    t = np.arange(int(6 * fs)) / fs
    sym = rng.integers(0, 2, int(6 * 100) + 1)
    x = np.exp(1j * 2 * np.pi * np.cumsum((np.repeat(sym, 80)[: len(t)] - 0.5) * 170) / fs)   # random bits, 100 Bd
    r = B.read(x, fs, kind="fsk", baud=100.0)
    assert r.best is None or r.best.english < 0.3


def test_frame_lengths_find_a_repeated_word():
    rng = np.random.default_rng(7)
    word = rng.integers(0, 2, 37)
    bits = np.concatenate([np.concatenate([word, rng.integers(0, 2, 63)]) for _ in range(20)])
    assert B.frame_lengths(bits)[0][0] == 100


def test_strings():
    assert B.strings("\ufffd\ufffdHELLO WORLD\ufffdab\ufffdCQ CQ DE") == ["HELLO WORLD", "CQ CQ DE"]


def test_command(tmp_path, monkeypatch, capsys):
    from ew_toolbox import cli
    out = tmp_path / "b.png"
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "bit-reader", "--out", str(out)])
    cli.main()
    text = capsys.readouterr().out
    assert out.exists() and "CCIR 476" in text and "QUICK BROWN FOX" in text
