import numpy as np
import pytest

from ew_toolbox import isar as I


def test_rotation_matrices_are_orthonormal_and_roll_turns_about_x():
    R = I.rotation(np.array([0.1, -0.2]), np.array([0.05, 0.0]), np.array([0.3, 0.1]))
    for r in R:
        assert np.allclose(r @ r.T, np.eye(3), atol=1e-12) and np.linalg.det(r) == pytest.approx(1.0)
    roll = I.rotation(0.2, 0.0, 0.0)
    assert np.allclose(roll @ [1, 0, 0], [1, 0, 0])
    assert np.allclose(roll @ [0, 0, 1], [0, -np.sin(0.2), np.cos(0.2)])


def test_only_rotation_across_the_line_of_sight_counts():
    m = I.Motion(roll_deg=3.0, pitch_deg=0.0, yaw_deg=0.0)
    t = np.linspace(0, 5, 11)
    ahead = I.effective_rotation(m, I.look(0, 0), t)            # rolling about the line of sight: no Doppler
    beam = I.effective_rotation(m, I.look(90, 0), t)
    assert np.allclose(ahead, 0, atol=1e-15)
    assert np.allclose(np.linalg.norm(beam, axis=1), np.abs(m.rates(t)[0]))


def test_a_mast_top_has_the_doppler_of_its_rotation():
    m = I.Motion(roll_deg=1.0, roll_s=40.0, pitch_deg=0.0, yaw_deg=0.0, phases=(0.0, 0.0, 0.0))
    ship = I.Ship(points=np.array([[0.0, 0.0, 20.0]]), amplitudes=np.array([1.0]))
    radar = I.Radar()
    e = I.echoes(ship, m, radar, I.look(90, 0), duration_s=1.0, bins=32, snr_db=60)
    p, f = I.image(e, 0.0, 1.0, pad=8)
    peak = f[np.unravel_index(np.argmax(p), p.shape)[0]]
    w = np.mean(m.rates(np.arange(0, 1, 0.01))[0])
    expect = -(2 / radar.wavelength_m) * 20.0 * w               # (2 / lambda) u . (omega x p)
    assert peak == pytest.approx(expect, abs=0.2)


def test_steadiness_finds_a_sharp_window_and_contrast_does_not():
    ship, m, radar = I.Ship.frigate(), I.Motion(), I.Radar()
    u = I.look(60, 2)
    e = I.echoes(ship, m, radar, u, duration_s=20.0, bins=192, seed=1)
    sc = I.window_scores(e, 2.0, step_s=0.5)
    truth = np.array([I.truth_variation(m, u, s, 2.0)[0] for s in sc["starts"]])
    by_steady = truth[np.argmin(sc["steady"])]
    by_contrast = truth[np.argmax(sc["contrast"])]
    assert by_steady < 0.5 * np.median(truth)
    assert by_steady < by_contrast
    rank = lambda x: np.argsort(np.argsort(x))                  # noqa: E731
    assert np.corrcoef(rank(sc["steady"]), rank(truth))[0, 1] > 0.3


@pytest.mark.parametrize("rpm", [15.0, 40.0])
def test_rotating_antenna_rate_from_its_flashes(rpm):
    ship, m, radar = I.Ship.frigate(), I.Motion(), I.Radar()
    rotor = dict(at=(6.0, 0.0, 26.0), radius_m=1.8, rpm=rpm)
    e = I.echoes(ship, m, radar, I.look(60, 2), duration_s=16.0, bins=160, rotor=rotor, seed=2)
    assert I.rotation_rate(e) * 60 == pytest.approx(rpm, abs=0.6)


def test_demos_run_without_plots():
    lines, _, d = __import__("ew_toolbox.isar.demos", fromlist=["x"]).run_rotor(rpm=30.0, duration_s=12.0, plots=False)
    assert abs(d["rate_hz"] - 0.5) < 0.02 and lines


def test_web_scene_picks_a_steady_window():
    import base64

    from ew_toolbox.web.isarscene import isar_scene

    d = isar_scene(duration_s=20.0)
    s = d["summary"]
    assert d["id"] == "isar" and len(d["windows"]) == len(np.arange(0.0, 18.0 + 1e-9, d["step_s"]))
    assert d["picked"]["change"] < 0.5 * s["median_change"] and d["worst"]["change"] > s["median_change"]
    assert len(base64.b64decode(d["picked"]["image"])) == d["size"] ** 2
    assert d["look_from_bow_deg"] == 240.0
