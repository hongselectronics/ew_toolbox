"""LPI waveforms, their interception by Wigner-Ville and cyclic features, and the intercept budget."""

import numpy as np
import pytest

from ew_toolbox import lpi
from ew_toolbox.lpi import demos

FS = 100e6


def test_codes_are_the_textbook_ones():
    f = lpi.frank_phases(4).reshape(4, 4)
    assert f[1, 1] == pytest.approx(2 * np.pi / 4) and f[2, 3] == pytest.approx(2 * np.pi * 6 / 4)
    p4 = lpi.p4_phases(16)
    assert p4[0] == 0 and p4[1] == pytest.approx(np.pi / 16 - np.pi)
    # P4 is a sampled chirp: its phase steps grow linearly
    d = np.diff(np.unwrap(p4))
    assert np.allclose(np.diff(d), 2 * np.pi / 16)
    # both have low periodic autocorrelation sidelobes (perfect for Frank)
    c = np.exp(1j * lpi.frank_phases(8))
    acf = np.abs([np.vdot(c, np.roll(c, k)) for k in range(1, 64)])
    assert acf.max() < 1e-9


def test_wigner_ville_puts_a_tone_where_it_is():
    x = np.exp(2j * np.pi * 7e6 * np.arange(4096) / FS)
    t, f, p = lpi.pwvd(x, FS)
    assert np.allclose(lpi.ridge(f, p), 7e6, atol=FS / 512)


@pytest.mark.parametrize("snr", [10.0, 0.0, -5.0])
def test_fmcw_parameters_from_the_ridge(snr):
    e = lpi.estimate_fmcw(lpi.awgn(lpi.fmcw(FS, 20e6, 20e-6, 3), snr, 1), FS)
    assert e.bandwidth_hz == pytest.approx(20e6, rel=0.05)
    assert e.period_s == pytest.approx(20e-6, rel=0.05)
    assert e.rate_hz_s == pytest.approx(2e12, rel=0.05)


@pytest.mark.parametrize("name,phases", [("frank", lpi.frank_phases(8)), ("p4", lpi.p4_phases(100)), ("frank36", lpi.frank_phases(6))])
def test_chip_rate_and_length_from_cycle_lines(name, phases):
    for snr in (0.0, -5.0):
        e = lpi.estimate_code(lpi.awgn(lpi.phase_code(phases, FS, 0.2e-6, 24, 3e6), snr, 2), FS)
        assert e.chips == len(phases)
        assert e.chip_rate_hz == pytest.approx(5e6, rel=0.01)


def test_noise_alone_shows_no_code():
    for s in range(3):
        rng = np.random.default_rng(s)
        n = (rng.standard_normal(30000) + 1j * rng.standard_normal(30000)) / np.sqrt(2)
        assert lpi.estimate_code(n, FS).chips == 0


def test_intercept_budget():
    _, _, b = demos.run_budget(plots=False)
    assert b["wide_m"] < b["detect_m"] < b["narrow_m"]                       # LPI against a wideband receiver only
    assert lpi.intercept_factor(b["pulse_m"], b["pulse_detect_m"]) > 5
    assert b["pulse_detect_m"] == pytest.approx(b["detect_m"], rel=1e-6)       # same energy on target, same reach
    # detection range goes as P^(1/4), intercept as P^(1/2)
    p = np.array(b["power_w"])
    assert np.polyfit(np.log(p), np.log(b["fmcw_detect"]), 1)[0] == pytest.approx(0.25, abs=1e-6)
    assert np.polyfit(np.log(p), np.log(b["wide"]), 1)[0] == pytest.approx(0.5, abs=1e-6)
