import numpy as np
import pytest

from ew_toolbox.deinterleave import (
    PDWs,
    Scenario,
    adjusted_rand_index,
    random_scenario,
    score,
)
from ew_toolbox.deinterleave.scenario import Emitter, Receiver
from ew_toolbox.deinterleave.streaming import (
    AOAKalman,
    StreamConfig,
    StreamingDeinterleaver,
    compare_modes,
    declare_latency,
    demo_scenario,
    estimate_pri,
    moving_emitter_track,
    purity_completeness,
    split_by_pri,
    split_merged,
    stream_deinterleave,
    track_bearing,
    wrap_deg,
)


@pytest.fixture(scope="module")
def scene():
    sc = demo_scenario()
    return sc, sc.generate()


def _ari(p, labels):
    real = p.label >= 0
    return adjusted_rand_index(p.label[real], labels[real])


def test_pdws_without_bearings_are_unchanged(tmp_path):
    p = random_scenario(4, seed=1).generate()
    assert not p.has_aoa and np.isnan(p.aoa).all()
    p.to_csv(tmp_path / "a.csv")
    assert "aoa_deg" not in (tmp_path / "a.csv").read_text().splitlines()[0]
    q = PDWs.from_csv(tmp_path / "a.csv")
    assert not q.has_aoa and len(q) == len(p)


def test_bearings_round_trip_through_csv_and_json(scene, tmp_path):
    sc, p = scene
    assert p.has_aoa and np.all((p.aoa >= 0) & (p.aoa < 360))
    p.to_csv(tmp_path / "b.csv")
    q = PDWs.from_csv(tmp_path / "b.csv")
    assert np.allclose(q.aoa, p.aoa, atol=1e-3) and np.array_equal(q.label, p.label)
    sc.to_json(tmp_path / "s.json")
    p2 = Scenario.from_json(tmp_path / "s.json").generate()
    assert np.array_equal(p2.toa, p.toa) and np.array_equal(p2.aoa, p.aoa)


def test_on_window_and_bearing_noise(scene):
    _, p = scene
    e4 = p.toa[p.label == 3]
    assert e4.min() >= 0.8 and e4.max() < 1.4
    e1 = p.label == 0
    assert np.std(wrap_deg(p.aoa[e1] - 30.0)) == pytest.approx(3.0, rel=0.1)


def test_scalar_kalman_equals_the_four_state_matrix_filter():
    rng = np.random.default_rng(0)
    t = np.cumsum(rng.uniform(1e-4, 0.05, 200))
    z = (350 + 20 * t + 3 * rng.standard_normal(t.size)) % 360
    kf = AOAKalman(z[0], t[0], 3.0, 2e-3)
    r = np.radians(3.0) ** 2
    x = np.array([np.sin(np.radians(z[0])), np.cos(np.radians(z[0])), 0.0, 0.0])
    P = np.diag([r, r, 0.05, 0.05])
    H = np.hstack([np.eye(2), np.zeros((2, 2))])
    last = t[0]
    for tk, zk in zip(t[1:], z[1:]):
        dt = tk - last
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        Q = 2e-3 * np.array([[dt ** 3 / 3, 0, dt ** 2 / 2, 0], [0, dt ** 3 / 3, 0, dt ** 2 / 2],
                             [dt ** 2 / 2, 0, dt, 0], [0, dt ** 2 / 2, 0, dt]])
        x, P = F @ x, F @ P @ F.T + Q
        assert kf.aoa(tk)[0] == pytest.approx(np.degrees(np.arctan2(x[0], x[1])) % 360, abs=1e-9)
        zz = np.array([np.sin(np.radians(zk)), np.cos(np.radians(zk))])
        K = P @ H.T @ np.linalg.inv(H @ P @ H.T + r * np.eye(2))
        x, P = x + K @ (zz - H @ x), (np.eye(4) - K @ H) @ P
        kf.update(tk, zk)
        last = tk
    assert [kf.s, kf.c, kf.ds, kf.dc] == pytest.approx(list(x), abs=1e-9)
    assert kf.rate_dps == pytest.approx(20.0, abs=3.0)


def test_trackers_through_north_and_across_gaps():
    toa, meas, true = moving_emitter_track()
    err = {m: np.abs(wrap_deg(track_bearing(toa, meas, m) - true)) for m in ("naive", "circular", "kalman")}
    assert np.percentile(err["kalman"], 95) < 1.5 and np.percentile(err["circular"], 95) < 2.5
    assert np.percentile(err["naive"], 95) > 30.0                      # the raw-degree mean breaks at north
    burst = (toa % 0.5) < 0.03                                         # a scanning emitter: 30 ms every 0.5 s
    t, m, tr = toa[burst], meas[burst], true[burst]
    first = np.r_[False, np.diff(t) > 0.1]
    lag = {k: np.median(np.abs(wrap_deg(track_bearing(t, m, k) - tr))[first]) for k in ("circular", "kalman")}
    assert lag["circular"] > 5.0                                       # ~15 deg/s x 0.47 s behind
    assert lag["kalman"] < 0.5 * lag["circular"]


def test_demo_scene_is_recovered_with_the_pri_split(scene):
    sc, p = scene
    raw = stream_deinterleave(p)
    res = split_by_pri(p, raw)
    assert raw.n_emitters == 5 and res.n_emitters == 6                 # E5/E6 merge, then split by PRI
    assert _ari(p, res.labels) > 0.98
    purity, comp = purity_completeness(p.label, res, 6)
    assert min(v for _, v in purity.values()) > 0.97 and min(comp.values()) > 0.9
    s = score(sc, p.label, res.as_deinterleave_result())
    assert s.recovery == 1.0 and s.pri_rel_err < 1e-3
    lat = declare_latency(p.label, p, res, 6)
    assert max(lat.values()) < 0.06                                    # declared within tens of ms
    by_emitter = {purity[it.id][0]: it for it in res.intercepts}
    assert by_emitter[2].aoa_rate_dps == pytest.approx(15.0, abs=3.0)
    assert by_emitter[2].pri_spread == pytest.approx(0.045, abs=0.015)  # +/-5 % jitter
    assert by_emitter[3].t_first == pytest.approx(0.8, abs=0.01) and by_emitter[3].t_last == pytest.approx(1.4, abs=0.01)
    assert (res.labels[p.label < 0] >= 0).mean() < 0.05                # false alarms stay unassigned
    assert {e["kind"] for e in res.events} >= {"declare", "merge", "split"}


def test_gmm_split_and_the_ablation(scene):
    _, p = scene
    raw = stream_deinterleave(p)
    g = split_merged(p, raw)
    assert g.n_emitters == 6 and _ari(p, g.labels) > 0.97 > _ari(p, raw.labels)
    rows = {r["method"]: r for r in compare_modes(p)}
    assert rows["stream, naive bearing"]["ari"] < rows["stream, kalman bearing"]["ari"] - 0.1
    assert rows["stream, kalman bearing"]["ari_pri"] > 0.98
    assert rows["batch SDIF + presort (all pulses at once)"]["ari"] > 0.98


def test_push_interface_matches_the_batch_wrapper(scene):
    _, p = scene
    sd = StreamingDeinterleaver(StreamConfig())
    for t, f, w, a in zip(p.toa, p.freq, p.pw, p.aoa):
        sd.push(float(t), float(f), float(w), float(a))
    assert sorted(len(c.idx) for c in sd.clusters()) == sorted(it.n_pulses for it in stream_deinterleave(p).intercepts)


def test_without_bearings_pri_separates_what_frequency_cannot():
    em = [Emitter("A", "constant", [700e-6], 9.4e9, 1e-6), Emitter("B", "constant", [930e-6], 9.4e9, 1e-6),
          Emitter("C", "constant", [500e-6], 5.6e9, 2e-6)]
    p = Scenario(em, Receiver(spurious_rate_hz=200.0), duration_s=0.5, seed=4).generate()
    raw = stream_deinterleave(p)                                       # aoa_mode falls back to "none"
    assert raw.n_emitters == 2
    res = split_by_pri(p, raw)
    assert res.n_emitters == 3 and _ari(p, res.labels) > 0.97


def test_false_alarms_alone_declare_nothing():
    p = Scenario([], Receiver(spurious_rate_hz=500.0), duration_s=1.0, seed=2).generate()
    assert len(p) > 300 and stream_deinterleave(p).n_emitters == 0


def test_estimate_pri():
    rng = np.random.default_rng(1)
    toa = np.cumsum(np.full(400, 1e-3))
    pri, spread = estimate_pri(toa[rng.random(400) > 0.1])
    assert pri == pytest.approx(1e-3, rel=1e-6) and spread < 1e-3
    pri, spread = estimate_pri(np.cumsum(1e-3 * (1 + rng.uniform(-0.1, 0.1, 2000))))
    assert pri == pytest.approx(1e-3, rel=0.01) and spread == pytest.approx(0.09, abs=0.02)
    assert np.isnan(estimate_pri(toa[:5])[0])


def test_animation_shows_what_the_deinterleaver_holds(scene, tmp_path):
    from PIL import Image

    from ew_toolbox.deinterleave.plots import animate_stream

    sc, pdws = scene
    out = tmp_path / "stream.gif"
    frames = animate_stream(pdws, out, frame_s=0.25, emitter_names=[e.name for e in sc.emitters], fps=4, dpi=50)
    assert frames == 8 + 6                                          # 2 s in quarter-second steps, then a hold
    with Image.open(out) as im:
        assert im.size[0] == 500 and abs(im.size[1] - 230) <= 1      # Matplotlib versions round 4.6 in x 50 dpi either way
        first = np.asarray(im.convert("RGB")).astype(int)
        im.seek(im.n_frames - 1)
        last = np.asarray(im.convert("RGB")).astype(int)
    assert (np.abs(last - first).max(axis=2) > 40).mean() > 0.01     # the picture fills in
    # without bearings or truth it still draws, by frequency alone
    bare = sm_pdws_without_aoa(pdws)
    assert animate_stream(bare, tmp_path / "bare.gif", frame_s=0.5, fps=2, dpi=40) == 4 + 3


def sm_pdws_without_aoa(pdws):
    return PDWs(pdws.toa, pdws.freq, pdws.pw, pdws.amp)
