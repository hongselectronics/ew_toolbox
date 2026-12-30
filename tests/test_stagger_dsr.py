"""Fine deinterleaving of staggered emitters by sparse representation of the autocovariance."""

import numpy as np
import pytest

from ew_toolbox.deinterleave import sparse as S


def test_uniform_split_keeps_mass_and_time():
    toa = np.array([0.0, 1.3e-6, 7.75e-6])
    s = S.to_uniform(toa, 1e-6)
    assert s.sum() == pytest.approx(3.0)
    assert np.sum(s * np.arange(len(s))) == pytest.approx(np.sum((toa - toa[0]) / 1e-6))


def test_kernel_and_dictionary():
    for psi in (0.0, 0.3, 0.77):
        k = S._kernel(psi, grid=512)
        assert k.sum() == pytest.approx(1.0, abs=1e-9)                      # all the mass of one peak
        assert np.sum(k * np.arange(-1, 3)) == pytest.approx(psi, abs=2e-3)    # at the right mean lag
    D = S.dictionary([200e-6, 333.3e-6], 1e-6, 2000)
    assert np.allclose(np.linalg.norm(D, axis=0), 1) and np.allclose(D.mean(axis=0), 0, atol=1e-3)
    assert np.argmax(D[:, 0]) in (198, 199, 200)


def test_sparse_fit_finds_two_combs():
    rng = np.random.default_rng(0)
    toa = np.r_[np.arange(0, 0.03, 250e-6), np.arange(37e-6, 0.03, 410e-6)]
    toa = np.sort(toa + rng.normal(0, 0.05e-6, len(toa)))
    res = S.deinterleave_dsr(toa)
    assert sorted(round(f * 1e6, 1) for f in res.frames_s) == [250.0, 410.0]
    assert (res.labels >= 0).all()


def test_three_staggered_emitters_with_misses_and_false_pulses():
    sc = S.staggered_scene(3, seed=1)
    res = S.deinterleave_dsr(sc.toa)
    sco = S.score_labels(sc.labels, res.labels)
    assert sco["recovered"] == 3 and sco["ari"] > 0.8
    for f, pat in zip(sc.frames_s, sc.patterns_s):
        j = int(np.argmin([abs(g - f) for g in res.frames_s]))
        assert res.frames_s[j] == pytest.approx(f, abs=0.05e-6)
        got = res.patterns_s[j]
        assert len(got) == len(pat)
        assert min(np.abs(np.roll(got, k) - np.array(pat)).max() for k in range(len(pat))) < 0.2e-6
    assert (res.labels[sc.labels < 0] < 0).mean() > 0.9            # false pulses mostly left out


def test_better_than_the_histogram_methods():
    c = S.compare(3, 0.1, 0.1, trials=2, seed=5)
    assert c["dsr"]["share"] >= 0.8 and c["dsr"]["share"] > c["sdif"]["share"] and \
        c["dsr"]["share"] > c["pri_transform"]["share"]


def test_command_on_a_pulse_file(tmp_path, monkeypatch, capsys):
    import sys

    from ew_toolbox import cli
    from ew_toolbox.deinterleave.pdw import PDWs
    sc = S.staggered_scene(2, seed=4, miss=0.0, spurious=0.0)
    n = len(sc.toa)
    PDWs(sc.toa, np.full(n, 9.4e9), np.full(n, 1e-6), np.zeros(n), sc.labels).to_csv(tmp_path / "p.csv")
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "stagger-dsr", "--input", str(tmp_path / "p.csv")])
    cli.main()
    out = capsys.readouterr().out
    assert "2 staggered emitters" in out
    import re
    got = sorted(float(v) for v in re.findall(r"frame\s+([0-9.]+) us", out))
    assert np.allclose(got, sorted(f * 1e6 for f in sc.frames_s), atol=0.02)
