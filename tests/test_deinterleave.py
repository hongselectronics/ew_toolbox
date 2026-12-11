import math

import numpy as np
import pytest

from ew_toolbox.deinterleave import (
    DeinterleaveConfig,
    Emitter,
    PDWs,
    Receiver,
    Scenario,
    adjusted_rand_index,
    deinterleave,
    random_scenario,
    score,
)
from ew_toolbox.deinterleave.algorithms import pri_transform, sequence_search
from ew_toolbox.deinterleave.benchmark import read_csv, run_sweep, summarize, write_csv

QUIET = Receiver(toa_noise_s=20e-9, freq_noise_hz=0.5e6, amp_noise_db=0.5)


def _scene(emitters, rx=QUIET, duration=0.2, seed=1):
    sc = Scenario(emitters, rx, duration, seed)
    return sc, sc.generate()


# ---------------------------------------------------------------- generator

def test_constant_pri_spacing_is_exact_without_noise():
    rx = Receiver(toa_noise_s=0, freq_noise_hz=0, pw_noise_frac=0, amp_noise_db=0)
    _, p = _scene([Emitter("A", "constant", [250e-6], 9e9, 1e-6, start_s=0.0)], rx, 0.01)
    assert len(p) == 40
    assert np.allclose(np.diff(p.toa), 250e-6)


def test_stagger_repeats_frame():
    rx = Receiver(toa_noise_s=0, freq_noise_hz=0, pw_noise_frac=0, amp_noise_db=0)
    _, p = _scene([Emitter("S", "stagger", [100e-6, 150e-6, 200e-6], 9e9, 1e-6, start_s=0.0)], rx, 0.02)
    assert np.allclose(p.toa[3:] - p.toa[:-3], 450e-6)


def test_jitter_stays_inside_bounds():
    rx = Receiver(toa_noise_s=0, freq_noise_hz=0, pw_noise_frac=0, amp_noise_db=0)
    _, p = _scene([Emitter("J", "jitter", [1e-3], 9e9, 1e-6, jitter_frac=0.1, start_s=0.0)], rx, 0.5)
    d = np.diff(p.toa)
    assert d.min() >= 0.9e-3 - 1e-12 and d.max() <= 1.1e-3 + 1e-12
    assert d.std() > 0.03e-3  # actually jittered


def test_receiver_miss_and_spurious():
    em = [Emitter("A", "constant", [500e-6], 9e9, 1e-6)]
    _, clean = _scene(em)
    _, lossy = _scene(em, Receiver(miss_prob=0.3, spurious_rate_hz=2000))
    assert np.sum(lossy.label == 0) < 0.8 * np.sum(clean.label == 0)
    assert np.sum(lossy.label == -1) > 200


def test_generation_is_reproducible():
    a = random_scenario(4, seed=11).generate()
    b = random_scenario(4, seed=11).generate()
    assert np.array_equal(a.toa, b.toa) and np.array_equal(a.label, b.label)


def test_scenario_json_roundtrip(tmp_path):
    sc = random_scenario(3, seed=5, modes=("constant", "stagger", "dwell_switch"))
    path = tmp_path / "sc.json"
    sc.to_json(path)
    sc2 = Scenario.from_json(path)
    assert np.array_equal(sc.generate().toa, sc2.generate().toa)


def test_pdw_csv_roundtrip(tmp_path):
    p = random_scenario(2, seed=2).generate()
    path = tmp_path / "p.csv"
    p.to_csv(path)
    q = PDWs.from_csv(path)
    assert len(q) == len(p)
    assert np.allclose(q.toa, p.toa, rtol=0, atol=1e-12)
    assert np.array_equal(q.label, p.label)


def test_invalid_emitter_rejected():
    with pytest.raises(ValueError):
        Emitter("X", "chirp", [1e-3], 9e9, 1e-6)
    with pytest.raises(ValueError):
        Emitter("X", "sliding", [1e-3], 9e9, 1e-6)


# ---------------------------------------------------------------- metrics

def test_ari_perfect_and_permuted():
    t = np.array([0, 0, 1, 1, 2, 2])
    assert math.isclose(adjusted_rand_index(t, t), 1.0)
    assert math.isclose(adjusted_rand_index(t, np.array([5, 5, 3, 3, 9, 9])), 1.0)
    assert adjusted_rand_index(t, np.array([0, 1, 2, 0, 1, 2])) < 0.1


# ---------------------------------------------------------------- algorithms

def test_sequence_search_survives_missing_pulses():
    toa = np.arange(60) * 400e-6
    toa = np.delete(toa, [5, 6, 20, 41])
    trains = sequence_search(toa, 400e-6, DeinterleaveConfig(), 0.004)
    assert len(trains) == 1 and trains[0].size == toa.size


def test_pri_transform_suppresses_subharmonic():
    toa = np.arange(400) * 300e-6 + 17e-6
    cfg = DeinterleaveConfig(max_pri_s=1e-3)
    centers, mag, cnt, _ = pri_transform(toa, cfg)
    at = lambda x: mag[int(x / cfg.bin_s)]  # noqa: E731
    count = lambda x: cnt[int(x / cfg.bin_s)]  # noqa: E731
    assert count(600e-6) > 0.9 * count(300e-6)  # plain histogram sees the 2x peak...
    assert at(600e-6) < 0.05 * at(300e-6)  # ...the transform cancels it


@pytest.mark.parametrize("method", ["cdif", "sdif", "pri_transform"])
def test_two_constant_emitters_without_presort(method):
    sc, p = _scene([
        Emitter("A", "constant", [313e-6], 9.0e9, 1e-6),
        Emitter("B", "constant", [877e-6], 9.0e9, 1e-6),  # same RF: presort cannot help
    ])
    res = deinterleave(p, method)
    s = score(sc, p.label, res)
    assert s.recovery == 1.0 and s.pulse_accuracy > 0.98 and s.n_false == 0
    assert s.pri_rel_err < 1e-4


@pytest.mark.parametrize("method", ["cdif", "sdif"])
def test_stagger_frame_recovered(method):
    sc, p = _scene([Emitter("S", "stagger", [633e-6, 454e-6, 478e-6, 665e-6], 2.1e9, 2e-6)])
    res = deinterleave(p, method)
    s = score(sc, p.label, res)
    assert s.recovery == 1.0
    assert res.trains[0].kind == "stagger" and res.trains[0].n_positions == 4
    assert s.pri_rel_err < 1e-4  # reports the 2230 us frame period


@pytest.mark.parametrize("method", ["cdif", "sdif"])
def test_jittered_emitter_not_fragmented(method):
    sc, p = _scene([Emitter("J", "jitter", [829e-6], 11.7e9, 14e-6, jitter_frac=0.05)])
    res = deinterleave(p, method)
    s = score(sc, p.label, res)
    assert s.recovery == 1.0 and s.n_false == 0 and s.pulse_accuracy > 0.9


def test_presort_mixed_scene_with_impairments():
    sc = random_scenario(6, seed=7, receiver=Receiver(miss_prob=0.05, spurious_rate_hz=2000))
    p = sc.generate()
    s = score(sc, p.label, deinterleave(p, "sdif", DeinterleaveConfig(presort=True)))
    assert s.recovery >= 5 / 6 and s.pulse_accuracy > 0.85


def test_spurious_pulses_left_unassigned():
    sc, p = _scene([Emitter("A", "constant", [400e-6], 9e9, 1e-6)], Receiver(spurious_rate_hz=3000))
    res = deinterleave(p, "sdif", DeinterleaveConfig(presort=True))
    spur = p.label == -1
    assert np.mean(res.labels[spur] == -1) > 0.95


def test_empty_input():
    res = deinterleave(PDWs.empty(), "sdif")
    assert res.labels.size == 0 and res.n_emitters == 0


# ---------------------------------------------------------------- benchmark

def test_benchmark_runs_and_roundtrips(tmp_path):
    rows = run_sweep("miss_prob", trials=1, methods=("sdif",), values=[0.0, 0.2])
    assert len(rows) == 4  # 2 values x 1 trial x presort on/off
    write_csv(rows, tmp_path / "b.csv")
    back = read_csv(tmp_path / "b.csv")
    assert back[0]["sweep"] == "miss_prob" and isinstance(back[0]["presort"], bool)
    summ = summarize(back)
    assert set(summ) == {("sdif", False), ("sdif", True)}


def test_benchmark_is_deterministic():
    a = run_sweep("jitter", trials=1, methods=("sdif",), presort_options=(True,), values=[0.05])
    b = run_sweep("jitter", trials=1, methods=("sdif",), presort_options=(True,), values=[0.05])
    assert a[0]["seed"] == b[0]["seed"] and a[0]["ari"] == b[0]["ari"]


def test_stagger_partial_sums_not_mistaken_for_jitter():
    # Regression: 3-pulse partial sums of this stagger (811/854/895/905 us) once
    # passed as a jittered ~852 us train at the loose tolerance step.
    sc, p = _scene([Emitter("S", "stagger", [260.0e-6, 250.1e-6, 343.6e-6, 301.4e-6], 6e9, 1e-6)],
                   Receiver(miss_prob=0.05), duration=0.1, seed=4)
    res = deinterleave(p, "sdif", DeinterleaveConfig(presort=True))
    assert res.n_emitters == 1 and res.trains[0].n_positions == 4
    assert score(sc, p.label, res).pulse_accuracy > 0.95


def test_pri_transform_reports_fundamental_for_jitter():
    sc, p = _scene([Emitter("J", "jitter", [477.6e-6], 9e9, 1e-6, jitter_frac=0.02)], seed=3)
    res = deinterleave(p, "pri_transform")
    s = score(sc, p.label, res)
    assert s.recovery == 1.0 and res.trains[0].kind == "periodic"
    assert s.pri_rel_err < 0.01
