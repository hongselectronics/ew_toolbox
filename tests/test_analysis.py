import numpy as np
import pytest

from ew_toolbox.deinterleave.analysis import (
    analyze_emitter,
    analyze_scan,
    classify_pri,
    demo_scenario,
    emitter_report,
    report_lines,
)
from ew_toolbox.deinterleave.scenario import Emitter, Receiver, Scenario


def _train(em, n_pulses=400, miss=0.1, seed=1):
    return Scenario([em], Receiver(miss_prob=miss), duration_s=n_pulses * em.mean_pri, seed=seed).generate()


def test_constant_pri_is_fitted_to_parts_per_million_across_missed_pulses():
    r = classify_pri(_train(Emitter("e", "constant", [812.5e-6], 9e9, 1e-6), miss=0.15).toa)
    assert r.kind == "constant" and r.pri_s == pytest.approx(812.5e-6, rel=1e-6)
    assert r.fit_rms_s == pytest.approx(50e-9, rel=0.3)          # the receiver's TOA noise
    assert r.missed_frac == pytest.approx(0.15, abs=0.06)


def test_jitter_stagger_dwell_and_sliding_parameters():
    r = classify_pri(_train(Emitter("e", "jitter", [500e-6], 9e9, 1e-6, jitter_frac=0.08)).toa)
    assert r.kind == "jitter" and r.pri_s == pytest.approx(500e-6, rel=0.01) and r.jitter_frac == pytest.approx(0.08, abs=0.01)

    r = classify_pri(_train(Emitter("e", "stagger", [420e-6, 300e-6, 360e-6, 300e-6], 9e9, 1e-6)).toa)
    assert r.kind == "stagger" and r.pri_s == pytest.approx(1380e-6, rel=1e-4)
    assert r.values_s == pytest.approx([300e-6, 360e-6, 300e-6, 420e-6], rel=1e-3)   # cyclic, a repeated element kept

    r = classify_pri(_train(Emitter("e", "dwell_switch", [650e-6, 400e-6, 520e-6], 9e9, 1e-6, pulses_per_dwell=24)).toa)
    assert r.kind == "dwell_switch" and r.values_s == pytest.approx([400e-6, 520e-6, 650e-6], rel=1e-3)
    assert r.dwell_pulses == pytest.approx(24, abs=1)

    r = classify_pri(_train(Emitter("e", "sliding", [500e-6, 800e-6], 9e9, 1e-6, pulses_per_dwell=40)).toa)
    assert r.kind == "sliding" and r.values_s == pytest.approx([500e-6, 800e-6], rel=0.02)
    assert r.dwell_pulses == pytest.approx(40, abs=3)
    assert "sliding" in r.describe()


def _random_emitter(kind, rng):
    base = rng.uniform(150e-6, 2e-3)
    if kind == "constant":
        return Emitter("e", kind, [base], 9e9, 1e-6)
    if kind == "jitter":
        return Emitter("e", kind, [base], 9e9, 1e-6, jitter_frac=rng.uniform(0.02, 0.2))
    if kind == "stagger":
        k = int(rng.integers(2, 6))
        return Emitter("e", kind, list(base * (1 + rng.choice(np.arange(1, 12), k, replace=False) * 0.06)), 9e9, 1e-6)
    if kind == "dwell_switch":
        k = int(rng.integers(2, 5))
        return Emitter("e", kind, list(base * (1 + rng.choice(np.arange(1, 10), k, replace=False) * 0.11)), 9e9, 1e-6,
                       pulses_per_dwell=int(rng.integers(12, 48)))
    return Emitter("e", kind, [base, base * rng.uniform(1.2, 1.7)], 9e9, 1e-6, pulses_per_dwell=int(rng.integers(16, 64)))


def test_classifier_on_random_emitters_with_missed_pulses():
    rng = np.random.default_rng(0)
    right = total = 0
    for kind in ("constant", "jitter", "stagger", "dwell_switch", "sliding"):
        for _ in range(30):
            em = _random_emitter(kind, rng)
            p = _train(em, n_pulses=int(rng.choice([150, 400, 1000])), miss=float(rng.choice([0, 0.05, 0.1, 0.15])),
                       seed=int(rng.integers(1e9)))
            right += classify_pri(p.toa).kind == kind
            total += 1
    assert right >= 0.96 * total


def test_too_few_pulses_and_mixed_emitters_are_not_given_a_type():
    assert classify_pri(np.arange(10) * 1e-3).kind == "unknown"
    two = Scenario([Emitter("a", "constant", [700e-6], 9e9, 1e-6), Emitter("b", "constant", [930e-6], 9e9, 1e-6)],
                   Receiver(), duration_s=0.3, seed=3).generate()
    assert classify_pri(two.toa).kind == "unknown"


def test_scan_period_and_beamwidth():
    em = Emitter("s", "constant", [250e-6], 3e9, 1e-6, scan_period_s=0.1, beamwidth_deg=8.0)
    p = Scenario([em], Receiver(miss_prob=0.05), duration_s=0.45, seed=2).generate()
    s = analyze_scan(p.toa, p.amp)
    assert s.kind == "scanning" and s.n_illuminations >= 4
    assert s.period_s == pytest.approx(0.1, rel=0.02) and s.beamwidth_deg == pytest.approx(8.0, rel=0.2)
    steady = _train(Emitter("e", "constant", [500e-6], 9e9, 1e-6))
    assert analyze_scan(steady.toa, steady.amp).kind == "steady"


def test_emitter_report_names_every_emitter_in_the_demo_scene():
    sc = demo_scenario()
    p = sc.generate()
    reports = emitter_report(p)
    assert len(reports) == len(sc.emitters) == 7
    found = {}
    for r in reports:
        vals, cnt = np.unique(p.label[r.indices], return_counts=True)
        assert cnt.max() / r.n_pulses > 0.97
        found[int(vals[np.argmax(cnt)])] = r
    assert [found[k].pri.kind for k in range(7)] == ["constant", "jitter", "stagger", "dwell_switch", "sliding",
                                                      "constant", "constant"]
    assert found[0].scan.kind == "scanning" and found[1].scan.kind == "steady"
    assert found[5].source == found[6].source == "pri split"            # two emitters in one frequency/PW cell
    assert found[5].pri.pri_s == pytest.approx(700e-6, rel=1e-5) and found[6].pri.pri_s == pytest.approx(930e-6, rel=1e-5)
    assert len(report_lines(reports)) == 8
    one = analyze_emitter(p, np.nonzero(p.label == 2)[0])
    assert one.pri.values_s == pytest.approx([300e-6, 360e-6, 420e-6], rel=1e-3) and np.isnan(one.aoa_deg)
