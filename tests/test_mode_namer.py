import sys

import numpy as np
import pytest

from ew_toolbox.modclass import identify as I
from ew_toolbox.modclass import modes as M

PROVED = ["cw", "rtty", "sitor-b", "sitor-a", "dsc", "packet-300", "psk31", "ft8", "ale-2g", "mil-110",
          "stanag-4285", "drm", "wefax", "time-signal", "vdsl2"]


def test_library_is_sourced_and_consistent():
    assert len(M.LIBRARY) == len(M.BY_KEY) == 19
    for m in M.LIBRARY:
        assert m.source and m.description and m.classes
        assert all(c in I.CLASSES for c in m.classes)
        assert not m.proof or m.proof in M.PROOFS


@pytest.mark.parametrize("key", PROVED)
def test_every_mode_with_a_proof_is_proved(key):
    x, fs, _ = M.make(key, 15, np.random.default_rng([11, len(key)]))
    r = M.name(x, fs)
    assert r.key == key and r.status == "proved", r.summary()


@pytest.mark.parametrize("key", ["hfdl", "am-broadcast", "ssb-voice", "chirp"])
def test_modes_without_a_proof_are_probable(key):
    x, fs, _ = M.make(key, 15, np.random.default_rng([12, len(key)]))
    r = M.name(x, fs)
    assert r.key == key and r.status == "probable"


def test_stanag_and_mil_110_told_apart_by_their_frames():
    for key, other in (("stanag-4285", "mil-110"), ("mil-110", "stanag-4285")):
        x, fs, _ = M.make(key, 10, np.random.default_rng(13))
        f = I.identify(x, fs).features
        assert M.PROOFS["frame"](x, fs, f, M.BY_KEY[key]).passed
        assert not M.PROOFS["frame"](x, fs, f, M.BY_KEY[other]).passed


def test_ft8_costas_at_low_snr():
    x, fs, _ = M.make("ft8", 3.0, np.random.default_rng(14))
    f = I.identify(x, fs).features
    assert M.proof_costas(x, fs, f, M.BY_KEY["ft8"]).passed


def test_mirrored_ft8_is_named_as_received_on_the_other_sideband():
    x, fs, _ = M.make("ft8", 15, np.random.default_rng(16))
    f = I.identify(x, fs).features
    assert not M.proof_costas(np.conj(x), fs, f, M.BY_KEY["ft8"]).passed      # the arrays run backwards
    r = M.name(np.conj(x), fs)
    assert r.key == "ft8" and r.status == "proved" and "inverted sideband" in r.name


def test_a_periodic_pattern_does_not_prove_rtty():
    fs = 4000.0
    t = np.arange(int(6 * fs)) / fs
    x = np.exp(2j * np.pi * np.cumsum(np.sign(np.sin(2 * np.pi * 12 * t)) * 400) / fs)    # a square wave in FSK
    f = I.identify(x, fs).features
    assert not M.proof_ita2(x, fs, f, M.BY_KEY["rtty"]).passed


def test_noise_and_unlisted_signals_are_unknown():
    rng = np.random.default_rng(15)
    x = rng.standard_normal(40000) + 1j * rng.standard_normal(40000)
    assert M.name(x, 8000.0).status == "unknown"
    from ew_toolbox.modclass import signals as S
    y, fs, _ = S.make("4FSK", 20, rng)                        # 4FSK at 1200 Bd: no such mode in the library
    assert M.name(y, fs).key is None


def test_curves_count():
    cv = M.curves(["psk31", "sitor-b"], snrs=(15,), trials=2)
    assert cv["psk31"][15][0] + cv["psk31"][15][1] == 2 and cv["sitor-b"][15][0] == 2


def test_command(tmp_path, monkeypatch, capsys):
    from ew_toolbox import cli
    out = tmp_path / "m.png"
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "mode-id", "--out", str(out)])
    cli.main()
    text = capsys.readouterr().out
    assert out.exists() and "19 named right" in text
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "mode-id", "--list"])
    cli.main()
    assert "STANAG 4285" in capsys.readouterr().out
