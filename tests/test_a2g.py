import numpy as np
import pytest

from ew_toolbox import a2g as A


def test_line_of_sight_rises_with_elevation_and_falls_with_buildings():
    th, sub = A.los_curve("suburban")
    _, high = A.los_curve("high-rise urban")
    assert np.all(np.diff(sub) >= -1e-12) and sub[-1] == pytest.approx(1.0)
    assert np.all(high <= sub + 1e-12)
    assert A.los_probability_geometric(500.0, 0.0) == 1.0          # straight overhead: no buildings crossed


def test_urban_fit_is_close_to_the_published_pair():
    a, b = A.fit_sigmoid("urban")
    assert a == pytest.approx(A.PUBLISHED_URBAN_SIGMOID[0], abs=1.5)
    assert b == pytest.approx(A.PUBLISHED_URBAN_SIGMOID[1], abs=0.02)


def test_published_pair_gives_the_published_optimum():
    assert A.optimal_elevation_deg("urban", A.PUBLISHED_URBAN_SIGMOID) == pytest.approx(42.44, abs=0.05)


def test_optimal_altitude_is_the_peak_of_the_coverage_curve():
    ab = A.fit_sigmoid("dense urban")
    h0, r0 = A.optimal_altitude_m(110.0, 2e9, "dense urban", ab)
    hs = np.array([0.7, 0.9, 1.0, 1.1, 1.3]) * h0
    r = A.coverage_radius_m(hs, 110.0, 2e9, "dense urban", ab)
    assert np.argmax(r) == 2 and r[2] == pytest.approx(r0, rel=1e-3)
    assert np.degrees(np.arctan2(h0, r0)) == pytest.approx(A.optimal_elevation_deg("dense urban", ab), abs=0.01)


def test_sea_reflection_delay_matches_flat_earth_and_curvature_shortens_it():
    d = 20e3
    flat = 2 * 1000.0 * 10.0 / (A.core.C * d)
    assert A.specular_delay_s(d, 1000.0, 10.0, k_factor=1e6) == pytest.approx(flat, rel=0.005)
    assert A.specular_delay_s(d, 1000.0, 10.0) < 0.99 * flat
    assert np.isnan(A.specular_delay_s(200e3, 370.0, 7.65))      # past the horizon


def test_sea_loss_is_free_space_on_average_inside_the_horizon():
    d = np.linspace(20e3, 40e3, 4001)
    def mean_gain(pol):                                           # two rays: |1 + G e^jx|^2 averages to 1 + |G|^2
        loss = A.sea_loss_db(d, 1830.0, 7.65, 5.7e9, pol, wind_ms=0.0)
        return np.mean(10 ** (-(loss - A.fspl_db(d, 5.7e9)) / 10))

    assert 1.8 < mean_gain("H") < 2.05
    assert mean_gain("V") < 1.3                                    # vertical: near the sea's Brewster angle


def test_jamming_edge_matches_the_apollonius_circle_in_free_space():
    link = A.ControlLink(env=A.Environment("open", 0.0, 0.0, 1.0, 0.0, 0.0))
    centre, radius = A.free_space_denial_circle(link)
    for ang in (0.0, 1.0, 2.5):
        p = centre + radius * np.array([np.cos(ang), np.sin(ang)])
        js = A.js_db(link, p[0], p[1], 0.0, ab=(10.0, 0.5))
        assert js == pytest.approx(-link.required_db, abs=1e-6)


def test_climbing_widens_the_controlled_area_over_buildings():
    from ew_toolbox.a2g import demos

    _, _, d = demos.run_jam(altitudes_m=(60.0, 1500.0), n=61, plots=False)
    assert d["rows"][1]["area_km2"] > 3 * d["rows"][0]["area_km2"]
