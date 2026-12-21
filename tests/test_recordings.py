import subprocess
import sys

import numpy as np
import pytest

from ew_toolbox import recordings as R
from ew_toolbox.modclass import NAMES
from ew_toolbox.modclass import blind as B

TOL = {"cf32_le": 1e-6, "cf64_le": 1e-6, "ci16_le": 4e-5, "ci16_be": 4e-5, "ci32_le": 1e-8, "ci8": 6e-3, "cu8": 6e-3}


@pytest.fixture
def x():
    rng = np.random.default_rng(0)
    return ((rng.standard_normal((3, 500)) + 1j * rng.standard_normal((3, 500))) * 0.2).astype(np.complex64)


@pytest.mark.parametrize("datatype", sorted(TOL))
def test_sigmf_round_trip(tmp_path, x, datatype):
    R.write_sigmf(tmp_path / "rec", x, 2.4e6, 446e6, datatype, "test")
    rec = R.read(tmp_path / "rec.sigmf-meta")
    assert rec.channels == 3 and rec.sample_rate == 2.4e6 and rec.center_freq == 446e6
    assert np.max(np.abs(rec.x - x)) < TOL[datatype]
    part = R.read_sigmf(tmp_path / "rec.sigmf-data", samples=50, offset=100)
    assert np.allclose(part.x, rec.x[:, 100:150])


def test_raw_wav_and_extensions(tmp_path, x):
    (tmp_path / "a.cs16").write_bytes(R.encode(x, "ci16_le"))
    assert np.max(np.abs(R.read(tmp_path / "a.cs16", channels=3).x - x)) < 4e-5
    (tmp_path / "a.cfile").write_bytes(x[:1].T.astype(np.complex64).tobytes())
    assert np.allclose(R.read(tmp_path / "a.cfile").x, x[:1])
    R.write_wav(tmp_path / "a.wav", x[0], 48000)
    w = R.read(tmp_path / "a.wav")
    assert w.sample_rate == 48000 and np.max(np.abs(w.x[0] - x[0])) < 4e-5
    with pytest.raises(ValueError):
        R.read(tmp_path / "a.unknown")


def test_rtl_files_match_the_df_reader(tmp_path, x):
    from ew_toolbox.df import files

    paths = files.save_rtl_u8(x, tmp_path / "k")
    a = files.load_rtl_u8(paths)
    b = np.stack([R.read(p, fmt="cu8").x[0] for p in paths])
    assert np.allclose(a, b, atol=1e-6)


def test_noise_scale_through_resampling_and_matched_filter():
    rng = np.random.default_rng(1)
    for rate in (0.2, 0.3):
        n = (rng.standard_normal(60000) + 1j * rng.standard_normal(60000)) / np.sqrt(2)
        mf = np.convolve(B._resample(n, 8 * rate), B.rrc_taps(8), mode="same")
        assert np.mean(np.abs(mf[::8]) ** 2) == pytest.approx(8 * rate, rel=0.05)


@pytest.mark.parametrize("name", NAMES)
def test_blind_analysis_names_each_constellation(name):
    rng = np.random.default_rng(2)
    x = B._resample(B.waveform(name, 3000, 8, 0.35, 15.0, rng=rng), 4.4 / 8)
    x = x * np.exp(2j * np.pi * 0.012 * np.arange(len(x)))
    a = B.analyse(x)
    assert a.label == name
    assert 1 / a.symbol_rate == pytest.approx(4.4, rel=0.002)
    assert a.esn0_db == pytest.approx(15.0, abs=1.0)


def test_command_line_round_trip(tmp_path):
    run = lambda *a: subprocess.run([sys.executable, "-m", "ew_toolbox.cli", *a], cwd=tmp_path, capture_output=True,  # noqa: E731
                                    text=True, check=True, env={"MPLBACKEND": "Agg", **__import__("os").environ}).stdout
    run("iq-make", "--signal", "8PSK", "--out", "s")
    assert "8PSK" in run("modclass-file", "s.sigmf-meta").splitlines()[-2]
    run("iq-make", "--kind", "df", "--az-deg", "95", "140", "--out", "k")
    out = run("df-file", "--file", "k.sigmf-meta", "--sources", "2")
    assert "140.0" in out and "95.0" in out
