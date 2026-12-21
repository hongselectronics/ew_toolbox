import numpy as np
import pytest

from ew_toolbox import modclass as M

PUBLISHED = {"BPSK": (2.0, -2.0), "4PAM": (1.36, -1.36), "QPSK": (1.0, -1.0), "8PSK": (0.0, -1.0),
             "16QAM": (0.68, -0.68), "64QAM": (0.619, -0.619)}   # Swami and Sadler (2000), Table I


@pytest.mark.parametrize("name", M.NAMES)
def test_theory_matches_the_published_table(name):
    assert M.THEORY[name] == pytest.approx(PUBLISHED[name], abs=0.005)


@pytest.mark.parametrize("name", M.NAMES)
def test_long_noise_free_records_land_on_theory(name):
    c = M.cumulants(M.symbols(name, 200_000, rng=1))
    assert abs(c["c40"]) == pytest.approx(M.THEORY[name][0], abs=0.02)
    assert c["c42"] == pytest.approx(M.THEORY[name][1], abs=0.02)


def test_noise_correction_and_phase_invariance():
    rng = np.random.default_rng(2)
    x = M.symbols("QPSK", 100_000, snr_db=3.0, rng=rng)
    raw, fixed = M.cumulants(x), M.cumulants(x, 10 ** (-0.3))
    assert abs(raw["c40"]) < 0.5 and abs(fixed["c40"]) == pytest.approx(1.0, abs=0.05)
    a = M.cumulants(M.symbols("16QAM", 50_000, phase=0.0, rng=3))
    b = M.cumulants(M.symbols("16QAM", 50_000, phase=1.0, rng=3))
    assert abs(a["c40"]) == pytest.approx(abs(b["c40"]), rel=1e-9)


def test_classifier_at_high_snr_and_its_hard_pair():
    conf = M.confusion(20.0, 4096, trials=40, rng=4)
    assert np.all(np.diag(conf) == 1.0)
    low = M.confusion(5.0, 1024, trials=60, rng=5)
    assert np.all(np.diag(low)[:4] > 0.95)
    assert low[4, 5] > 0.05                                  # 16-QAM read as 64-QAM


def test_carrier_offset_is_found_and_removed():
    x = M.symbols("QPSK", 2048, 15.0, freq_offset=0.0123, rng=6)
    y, f = M.derotate(x)
    assert f == pytest.approx(0.0123, abs=2e-5)
    assert M.classify(x, 10 ** -1.5) == "8PSK"               # the offset smears C40 away
    assert M.classify(y, 10 ** -1.5) == "QPSK"
