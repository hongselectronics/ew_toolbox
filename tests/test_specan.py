import json
import pathlib
import shutil
import subprocess

import numpy as np
import pytest

from ew_toolbox.specan import View, mission_scene
from ew_toolbox.specan.core import fspl_db, hash01, thermal_mw
from ew_toolbox.specan.scene import decode_loss

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def scene():
    return mission_scene(variants=["masked", "sead", "protected"])


def first_lock(scene, run, radar, target):
    return next(a for a, b, who in scene["variants"][run]["lock"][radar] if who == target)


def test_scene_is_plain_numbers_and_timelines_follow_the_run(scene):
    json.dumps(scene)                                                      # everything the page needs, as JSON
    v = scene["variants"]
    assert v["masked"]["on"]["JN"] == [] and v["sead"]["on"]["JN"]          # the jammer only in runs that switch it on
    assert v["protected"]["agile"] and v["protected"]["hop"] and not v["sead"]["agile"]
    assert v["protected"]["on"]["G"] == [[0.0, scene["duration"]]] and v["sead"]["on"]["G"] == []
    for run in v.values():                                                 # nothing radiates after its platform is lost
        for spec in scene["emitters"]:
            dead = run["dead"].get(spec["unit"])
            if dead is not None:
                assert all(b <= dead for a, b in run["on"][spec["id"]])
    j = next(r for r in scene["receivers"] if r["id"] == "J")
    assert "JN" not in scene["loss"]["masked"]["J"] and set(j["blank"]) <= {e["id"] for e in scene["emitters"]}


def test_received_power_is_erp_less_path_loss_in_the_main_beam(scene):
    t0 = first_lock(scene, "sead", "B2", "E1") + 2.0
    v = View(scene, "sead", "E1")
    em = next(e for e in v.emitters if e["id"] == "B2")
    d = float(v.distance_km("B2", "E1", t0))
    loss = np.interp(t0 / v.step, np.arange(len(v.loss["B2"])), v.loss["B2"])
    expect = 80.0 + 30.0 - fspl_db(d, 9.12e9) - loss                         # locked on the receiver: the main beam, 0 dB
    assert float(v.received_dbm(em, np.array([t0]))[0]) == pytest.approx(expect, abs=1e-9)
    assert float(v.gain_db(em, np.array([t0]))[0]) == 0.0


def test_a_scanning_radar_sweeps_its_beam_past_the_receiver(scene):
    v = View(scene, "masked", "E1")
    em = next(e for e in v.emitters if e["id"] == "A")
    t = 600.0 + np.linspace(0, 10.0, 4001)                                  # one turn of the antenna
    g = v.gain_db(em, t)
    assert g.max() > -0.1 and np.percentile(g, 50) < -24.0                   # on the receiver once a turn, sidelobes the rest
    assert (g > -3).mean() == pytest.approx(3.0 / 360.0, rel=0.25)           # for about a beamwidth's share of the turn


def test_noise_floor_is_kTB_plus_noise_figure():
    scene = mission_scene(variants=["masked"])
    v = View(scene, "masked", "S1")
    rng = np.random.default_rng(3)
    f, tr = v.sweep(200.0, 5.0e9, 6.0e9, 801, 1e6, detector="rms", rng=rng)  # a quiet band
    floor = 10 * np.log10(thermal_mw(1e6, v.rx["nf_db"]))
    assert floor == pytest.approx(-174 + 60 + 12)
    assert 10 * np.log10(np.mean(10 ** (tr / 10))) == pytest.approx(floor, abs=0.3)   # mean power, as an RMS detector reports
    f, tr = v.sweep(200.0, 5.0e9, 6.0e9, 801, 1e6, detector="peak", rng=rng)
    assert np.median(tr) > floor + 2                                         # a peak detector rides above the mean


def test_pulse_desensitization_and_line_spectrum(scene):
    t0 = first_lock(scene, "sead", "B2", "E1") + 2.0
    v = View(scene, "sead", "E1")
    em = next(e for e in v.emitters if e["id"] == "B2")
    tau, pri = em["track_pw_s"], em["track_pri_s"]
    fc = em["f_hz"]
    # pulse mode, RBW 300 kHz: the peak is 20 log10(1.5 tau RBW) under the pulse's power
    for k in range(50):                                                     # until a pulse falls in the bucket on the carrier
        f, t, S, N = v.sweep_sn(t0 + k * 0.0137, fc - 5e6, fc + 5e6, 801, 300e3)
        if S[400] > 0:
            break
    p = v.received_dbm(em, t)
    peak = 10 * np.log10(S[400]) - p[400]
    assert peak == pytest.approx(20 * np.log10(1.5 * tau * 300e3), abs=0.05)
    assert (S > 0).mean() < 0.9                                             # pulse lines: some buckets catch no pulse
    # line mode, RBW 300 Hz: lines PRF apart, 20 log10(tau / PRI) under it
    prf = 1 / pri
    f, t, S, N = v.sweep_sn(t0, fc - 4 * prf, fc + 4 * prf, 801, 300.0, detector="sample")
    p = v.received_dbm(em, t)
    on_line = np.abs((f - fc) / prf - np.round((f - fc) / prf)) < 1e-9
    assert on_line.sum() == 9
    centre = np.argmin(np.abs(f - fc))
    assert 10 * np.log10(S[centre]) - p[centre] == pytest.approx(20 * np.log10(tau / pri), abs=0.01)
    between = np.argmin(np.abs(f - fc - prf / 2))
    assert S[between] < S[centre] * 1e-6


def test_agility_scatters_the_pulses_and_hopping_moves_the_bursts(scene):
    k = np.arange(20000)
    u = hash01(k, 7)
    assert 0 <= u.min() and u.max() < 1 and abs(u.mean() - 0.5) < 0.01
    v = View(scene, "protected", "E1")
    em = next(e for e in v.emitters if e["id"] == "B2")
    carriers = v._carrier(em, k)
    assert carriers.min() < em["f_hz"] - 200e6 and carriers.max() > em["f_hz"] + 200e6
    al = next(e for e in v.emitters if e["id"] == "AL")
    chans = v._burst_freq(al, np.arange(500))
    assert len(np.unique(chans)) > 300 and chans.min() >= 396e6 and chans.max() < 414e6
    assert np.allclose(View(scene, "sead", "E1")._burst_freq(al, np.arange(5)), al["f_hz"])


def test_realtime_fft_sees_a_pulse_by_its_share_of_the_window(scene):
    t0 = first_lock(scene, "sead", "B2", "E1") + 2.0
    v = View(scene, "sead", "E1")
    em = next(e for e in v.emitters if e["id"] == "B2")
    tau, pri = em["track_pw_s"], em["track_pri_s"]
    phi = hash01(0, em["seed"]) * pri
    k = np.ceil((t0 - phi) / pri)
    start = phi + k * pri - 2e-6                                            # an FFT that holds one whole pulse
    f, S, N = v.rt_sn(start, em["f_hz"], 40e6)
    T = 1.5 / (2.5 * 40e6 / 801)
    p = float(v.received_dbm(em, np.array([start + T / 2]))[0])
    assert 10 * np.log10(S.max()) - p == pytest.approx(20 * np.log10(tau / T), abs=0.3)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_the_browser_model_matches_this_one(scene, tmp_path):
    path = tmp_path / "scene.json"
    path.write_text(json.dumps(scene))
    t_lock = first_lock(scene, "sead", "B2", "E1") + 2.0
    sweeps = [["protected", "E1", t_lock, 0.1e9, 10e9, 3e6, "peak"], ["sead", "E1", t_lock, 9.0e9, 9.25e9, 1e6, "peak"],
              ["sead", "E1", t_lock, 9.12e9 - 2e5, 9.12e9 + 2e5, 300.0, "rms"], ["protected", "C", 500.0, 390e6, 420e6, 30e3, "sample"],
              ["protected", "J", 800.0, 2.8e9, 3.3e9, 1e6, "peak"], ["masked", "S1", 900.0, 1.1e9, 1.7e9, 1e6, "peak"]]
    rts = [["sead", "E1", t_lock, 9.11e9, 40e6], ["protected", "C", 500.0, 405e6, 20e6], ["protected", "E1", t_lock, 9.11e9, 40e6]]
    core = (ROOT / "docs" / "specan" / "js" / "core.js").as_uri()
    js = f"""
import {{ View, hash01 }} from '{core}';
import fs from 'fs';
globalThis.atob = (b) => Buffer.from(b, 'base64').toString('binary');
const s = JSON.parse(fs.readFileSync({json.dumps(str(path))}));
const out = {{ sw: [], rt: [], hash: [0, 1, 2, 12345, 4294967295, -1].map((k) => hash01(k, 9)) }};
for (const [v, rx, t, f0, f1, rbw, det] of {json.dumps(sweeps)}) {{
  const r = new View(s, v, rx).sweepSN(t, f0, f1, 801, rbw, null, det); out.sw.push([Array.from(r.S), Array.from(r.N)]);
}}
for (const [v, rx, t, fc, span] of {json.dumps(rts)}) {{
  const view = new View(s, v, rx), runs = [];
  for (let k = 0; k < 25; k++) {{ const r = view.rtSN(t + k * 7.3e-6, fc, span); runs.push([Array.from(r.S), Array.from(r.N)]); }}
  out.rt.push(runs);
}}
console.log(JSON.stringify(out));
"""
    res = subprocess.run(["node", "--input-type=module", "-e", js], capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    got = json.loads(res.stdout)
    assert np.allclose(got["hash"], hash01(np.array([0, 1, 2, 12345, 4294967295, -1]), 9), atol=0, rtol=0)
    db = lambda x: 10 * np.log10(np.asarray(x) + 1e-30)                       # noqa: E731
    for (run, rx, t, f0, f1, rbw, det), (S, N) in zip(sweeps, got["sw"]):
        _, _, Sp, Np = View(scene, run, rx).sweep_sn(t, f0, f1, 801, rbw, None, det)
        assert np.max(np.abs(db(np.add(S, N)) - db(Sp + Np))) < 1e-6, (run, rx, f0)
        assert np.max(np.abs(db(S) - db(Sp))) < 1e-6
    for (run, rx, t, fc, span), runs in zip(rts, got["rt"]):
        view = View(scene, run, rx)
        for k, (S, N) in enumerate(runs):
            _, Sp, Np = view.rt_sn(t + k * 7.3e-6, fc, span)
            assert np.max(np.abs(db(np.add(S, N)) - db(Sp + Np))) < 1e-3, (run, rx, k)


def test_single_file_page_holds_everything(scene, tmp_path):
    from ew_toolbox.specan.page import single_file

    out = single_file(str(tmp_path / "specan.html"), scene)
    html = pathlib.Path(out).read_text(encoding="utf-8")
    assert 'id="scene-data"' in html and "data:font/woff2;base64," in html
    assert "\nimport " not in html and "export function" not in html and 'src="js/' not in html
    assert json.loads(html.split('id="scene-data">')[1].split("</script>")[0])["id"] == "specan"


def test_terrain_loss_vanishes_with_a_clear_path_and_grows_behind_a_hill():
    from ew_toolbox.ops import invented
    from ew_toolbox.specan.scene import terrain_loss_db

    sheet = invented()
    high = terrain_loss_db(sheet, np.array([[250.0, 50.0, 9000.0]]), np.array([[251.0, 80.0, 9000.0]]), 1e9)
    assert high[0] == 0.0
    e, n = sheet.high_ground(150, 170, 5.0)
    hidden = terrain_loss_db(sheet, np.array([[e - 30.0, n, 50.0], [e - 30.0, n, 50.0]]), np.array([[e + 30.0, n, 50.0], [e + 30.0, n, 40000.0]]), 1e9)
    assert hidden[0] > 6.0 and hidden[1] == 0.0
    assert np.allclose(decode_loss("AAoU"), [0.0, 5.0, 10.0])
