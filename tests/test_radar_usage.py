"""Radar usage inference: features, fuzzy membership, grey relational grades, evidence fusion."""

import numpy as np
import pytest

from ew_toolbox.esm import usage as U


def test_membership_and_dempster():
    assert U._mu(5.0, 4.0, 6.0) == 1.0
    assert U._mu(8.0, 4.0, 6.0) == pytest.approx(np.exp(-4 / (2 * 9)))
    a = np.array([0.6, 0.3, 0.1])
    b = np.array([0.5, 0.4, 0.1])
    c = U._dempster(a, b)
    assert c.sum() == pytest.approx(1.0) and c[0] > max(a[0], b[0])        # agreeing evidence sharpens


def test_library_and_weights():
    lib = U.load()
    names = list(dict.fromkeys(s.usage for s in lib))
    assert len(names) == 9 and len(lib) >= 12
    w = U.weights(lib)
    assert w.sum() == pytest.approx(1.0) and (w > 0).all()


@pytest.mark.parametrize("k", range(6))
def test_demo_emitters_named_right(k):
    name, pd = U.demo_emitters()[k]
    inf = U.infer(pd, toa_noise_s=20e-9)
    assert inf.best == name and inf.unknown < 0.2


def test_features_of_the_pd_radar():
    name, pd = U.demo_emitters()[-1]
    f = U.features(pd, 20e-9)
    assert f.prf_mode == "dwell_switch" and f.rf_mode in ("dwell", "agile")
    assert f.prf_khz[0] == pytest.approx(8.15, rel=0.01) and f.prf_khz[1] == pytest.approx(17.95, rel=0.01)


def test_unlike_the_library():
    from ew_toolbox.deinterleave.scenario import Emitter, Receiver, Scenario
    pd = Scenario([Emitter("oth", "constant", [1 / 40], 12e6, 5e-3)], Receiver(band_hz=(1e6, 40e9),
                                                                              sensitivity_db=-200), 3.0, 0).generate()
    assert U.infer(pd).unknown > 0.5


def test_fusion_beats_a_plain_lookup_when_ranges_spill():
    a = U.accuracy(200, spill=0.2, seed=3)
    assert a["fusion"] > 0.8 and a["fusion"] > a["lookup"] + 0.1


def test_command(tmp_path, monkeypatch, capsys):
    import sys

    import matplotlib
    matplotlib.use("Agg")
    from ew_toolbox import cli
    name, pd = U.demo_emitters()[4]
    pd.to_csv(tmp_path / "seeker.csv")
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "radar-usage", "--input", str(tmp_path / "seeker.csv")])
    cli.main()
    assert "missile seeker (terminal)" in capsys.readouterr().out.splitlines()[-1]
