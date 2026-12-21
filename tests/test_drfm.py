"""DRFM spurs against Pace's rule, and interrupted-sampling false targets against their prediction."""

import numpy as np
import pytest

from ew_toolbox import drfm
from ew_toolbox.drfm import demos


def test_phase_drfm_spurs_follow_one_over_k():
    tone = np.exp(2j * np.pi * 0.0137 * np.arange(8192))
    for bits in (2, 3, 4):
        f, s = drfm.spectrum_dbc(drfm.phase_quantise(tone, bits))
        spurs = drfm.phase_spurs_dbc(bits, 2)
        for k, level in list(spurs.items())[:3]:
            assert (k - 1) % 2 ** bits == 0
            i = int(np.argmin(np.abs(f - (((k * 0.0137 + 0.5) % 1) - 0.5))))
            assert s[max(i - 3, 0):i + 4].max() == pytest.approx(level, abs=1.0)
    assert drfm.phase_spurs_dbc(2)[-3] == pytest.approx(-20 * np.log10(3))
    q = drfm.phase_quantise(tone, 3)
    assert np.allclose(np.abs(q), 1.0)
    steps = np.angle(q) / (np.pi / 4)                                              # eight phases, 45 degrees apart
    assert np.allclose(steps, np.round(steps), atol=1e-9)


def test_amplitude_drfm_error_shrinks_six_db_a_bit():
    x = np.exp(2j * np.pi * 0.031 * np.arange(4096)) * 0.9
    err = [np.mean(np.abs(drfm.amplitude_quantise(x, b, 1.0) - x) ** 2) for b in (4, 5, 6)]
    for a, b in zip(err, err[1:]):
        assert 10 * np.log10(a / b) == pytest.approx(6.0, abs=1.0)


def test_matched_filter_peaks_at_the_echo():
    ch = drfm.Chirp()
    p = ch.samples()
    x = np.zeros(4 * ch.n, complex)
    x[777:777 + ch.n] = p
    y = np.abs(drfm.matched_filter(x, p))
    assert int(np.argmax(y)) == 777 and y.max() == pytest.approx(ch.n, rel=1e-9)


def test_isrj_slices_and_gate():
    ch = drfm.Chirp()
    p = ch.samples()
    out = drfm.isrj(p, ch.fs_hz, 5e-6, 1e-6)
    w, per = 40, 200
    assert np.allclose(out[w:2 * w], p[:w]) and np.allclose(out[:w], 0) and np.allclose(out[2 * w:per], 0)
    g = drfm.gate(1000, ch.fs_hz, 5e-6, 1e-6)
    assert g.mean() == pytest.approx(0.2, abs=0.002)
    with pytest.raises(ValueError):
        drfm.isrj(p, ch.fs_hz, 5e-6, 2.6e-6, repeats=1)


def test_false_targets_land_where_predicted():
    lines, _, d = demos.run_isrj(plots=False)
    for q in d["targets"]:
        if q["repeat"] != 1 or abs(q["delay_s"]) < 1e-8:
            continue
        assert d["at"](d["raw"], q["delay_s"]) == pytest.approx(q["db"] + 20.0, abs=1.5)
    spacing = np.diff(sorted(q["range_m"] for q in d["targets"]))
    assert np.allclose(spacing, 299_792_458.0 / (2 * drfm.Chirp().rate * 5e-6), rtol=1e-9)
    zero = next(q for q in d["targets"] if q["order"] == 0)
    assert zero["range_m"] == pytest.approx(150.0, rel=1e-3) and zero["db"] == pytest.approx(20 * np.log10(0.2))


def test_blanking_removes_the_jamming_and_costs_the_echo_its_gaps():
    _, _, d = demos.run_isrj(plots=False)
    strongest = 1e-6
    assert d["at"](d["raw"], strongest) > 4.0
    assert d["at"](d["blanked"], strongest) < -10.0
    assert d["at"](d["jam_only"], strongest) < -40.0
    assert d["at"](d["echo_only"], 0.0) == pytest.approx(20 * np.log10(d["keep"]), abs=0.5)
