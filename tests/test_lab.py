"""The browser lab: its bundle and the Python it runs in Pyodide, run here in CPython."""
import base64
import importlib.util
import json
import wave
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "docs" / "lab"


@pytest.fixture(scope="module")
def glue(tmp_path_factory, monkey=None):
    import os
    os.environ["EW_LAB_DIR"] = str(tmp_path_factory.mktemp("lab"))
    spec = importlib.util.spec_from_file_location("lab_glue", LAB / "lab_glue.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bundle_holds_the_package_at_this_version():
    import re
    meta = json.loads((LAB / "bundle.json").read_text())
    version = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)
    assert meta["version"] == version, "docs/lab/ew_toolbox.zip is from another version: run python tools/build_lab.py"
    names = zipfile.ZipFile(LAB / "ew_toolbox.zip").namelist()
    assert len(names) == meta["files"]
    for need in ("ew_toolbox/__init__.py", "ew_toolbox/cli/__init__.py", "ew_toolbox/modclass/modes.py",
                 "ew_toolbox/modclass/bits.py", "ew_toolbox/recordings.py", "ew_toolbox/data/f2_maps.npz"):
        assert need in names
    assert not any("__pycache__" in n for n in names)


def test_make_and_name(glue):
    s = glue.make("sitor-b", 15)
    assert len(s["f"]) == len(s["db"]) > 100 and max(s["db"]) == 0
    r = glue.analyse("mode")
    assert r["ok"] and "SITOR-B" in r["text"] and "proved" in r["text"]
    r = glue.analyse("bits")
    assert r["ok"] and "CCIR 476" in r["text"] and r["images"]
    png = base64.b64decode(r["images"][0])
    assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_band_chosen_in_the_spectrum(glue):
    glue.make("rtty", 20)
    r = glue.analyse("identify", centre_hz=0, width_hz=1500)
    assert r["ok"] and "FSK" in r["text"]


def test_mono_audio_wav(glue, tmp_path):
    fs, f0 = 8000, 1500.0
    t = np.arange(3 * fs) / fs
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2, int(3 * 45.45) + 2)
    f = f0 + np.where(bits[(t * 45.45).astype(int)] == 1, 85.0, -85.0)
    x = 0.5 * np.cos(2 * np.pi * np.cumsum(f) / fs) + 0.01 * rng.standard_normal(len(t))
    p = tmp_path / "audio.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(fs)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    s = glue.load(str(p))
    f, db = np.array(s["f"]), np.array(s["db"])
    assert abs(f[np.argmax(db)] - f0) < 120 and "audio" in s["name"]           # the signal sits at +1500 Hz
    assert db[f < -500].max() < -20                                             # and not mirrored below zero


def test_iq_wav_of_other_widths(tmp_path):
    from ew_toolbox import recordings
    z = np.exp(2j * np.pi * 0.1 * np.arange(1000)) * 0.5
    for width, dt in ((4, "<i4"), (1, None)):
        p = tmp_path / f"iq{width}.wav"
        with wave.open(str(p), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(width)
            w.setframerate(48000)
            il = np.empty(2 * len(z))
            il[0::2], il[1::2] = z.real, z.imag
            raw = (il * 2 ** 31).astype(dt).tobytes() if dt else (il * 127 + 128).astype(np.uint8).tobytes()
            w.writeframes(raw)
        rec = recordings.read(p)
        assert rec.sample_rate == 48000 and np.allclose(rec.x[0], z, atol=0.02)


def test_command_and_snippet(glue):
    r = glue.command(["mode-id", "--list"])
    assert r["ok"] and "FT8" in r["text"]
    r = glue.command(["bit-reader", "--out", "b.png"])
    assert r["ok"] and r["images"] and r["images"][0]["name"] == "b.png"
    r = glue.command(["no-such-command"])
    assert not r["ok"]
    glue.make("ft8", 15)
    r = glue.run("import matplotlib.pyplot as plt\nprint(len(x), fs)\nplt.plot(abs(x[:100]))")
    assert r["ok"] and str(len(glue.STATE["x"])) in r["text"] and len(r["images"]) == 1
    r = glue.run("1/0")
    assert not r["ok"] and "ZeroDivisionError" in r["text"]


def test_reset_forgets_variables(glue):
    glue.run("a_variable = 41")
    assert glue.run("print(a_variable + 1)")["text"].strip() == "42"
    glue.reset()
    r = glue.run("print(a_variable)")
    assert not r["ok"] and "NameError" in r["text"]
    r = glue.run("import matplotlib.pyplot as plt\nplt.plot([1, 2])\nplt.show()")
    assert r["ok"] and "non-interactive" not in r["text"] and len(r["images"]) == 1
