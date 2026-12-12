import numpy as np
import pytest

from ew_toolbox.hf import (
    Ionosphere,
    ProfileTable,
    QPLayer,
    bragg_frequency_hz,
    ground_wave_field_dbuv,
    muf,
    muf_vs_range,
    oblique_ionogram,
    skip_distances,
    trace_fan,
    vertical_ionogram,
)
from ew_toolbox.hf import target_hits
from ew_toolbox.hf.surface import DRY_GROUND, SEA, current_from_shift, norton_attenuation

IONO = Ionosphere.simple()
FLAT = Ionosphere.simple(re_km=1e7)  # effectively flat Earth for the classic theorems


# ---------------------------------------------------------------- ionosphere

def test_qp_layer_peak_and_extent():
    layer = QPLayer("F2", 8.0, 300.0, 100.0)
    assert layer.fp2(np.array([300.0]))[0] == pytest.approx(64.0)
    assert layer.fp2(np.array([150.0, 199.0]))[0] == 0.0
    h = np.linspace(150, 500, 3501)
    assert h[np.argmax(layer.fp2(h))] == pytest.approx(300.0, abs=0.2)


def test_profile_table_matches_layers():
    tab = IONO.table()
    h = np.array([95.0, 110.0, 250.0, 300.0])
    assert np.allclose(tab.fp2_at(h), IONO.fp2(h), atol=1e-3)
    assert tab.fmax_mhz == pytest.approx(8.0, abs=1e-3)


# ---------------------------------------------------------------- ray tracing physics

@pytest.mark.parametrize("elev", [10.0, 20.0, 35.0])
def test_breit_tuve_theorem(elev):
    """Flat Earth, no field: group path equals the equivalent straight-line path D / cos(beta0)."""
    fan = trace_fan(FLAT, 10.0, [elev])
    assert fan.landed[0]
    assert fan.group_km[0] == pytest.approx(fan.ground_km[0] / np.cos(np.radians(elev)), rel=2e-3)


@pytest.mark.parametrize("elev", [10.0, 20.0, 35.0])
def test_martyns_theorem(elev):
    """Oblique triangle height equals the vertical virtual height at f*sin(beta0)."""
    fan = trace_fan(FLAT, 10.0, [elev])
    h_tri = fan.ground_km[0] / 2 * np.tan(np.radians(elev))
    h_v = vertical_ionogram(FLAT, [10.0 * np.sin(np.radians(elev))])[0]
    assert h_tri == pytest.approx(h_v, rel=3e-3)


def test_no_ionosphere_everything_escapes():
    fan = trace_fan(Ionosphere.simple(foF2=0.0, foE=0.0), 5.0, [5, 30, 60])
    assert not fan.landed.any()


def test_penetration_above_critical_at_vertical():
    fan = trace_fan(IONO, 9.0, [89.0])
    assert not fan.landed[0]
    fan = trace_fan(IONO, 7.0, [89.0])
    assert fan.landed[0] and fan.ground_km[0] < 30.0


def test_vector_frequencies_match_scalar_calls():
    f = np.array([10.0, 14.0, 18.0])
    e = np.array([12.0, 12.0, 12.0])
    vec = trace_fan(IONO, f, e)
    for i in range(3):
        one = trace_fan(IONO, float(f[i]), [e[i]])
        assert vec.ground_km[i] == pytest.approx(one.ground_km[0], rel=1e-9, nan_ok=True)


def test_recorded_paths_start_and_end_on_ground():
    fan = trace_fan(IONO, 12.0, [8.0, 20.0], record_paths=True)
    for (g, h), gr in zip(fan.paths, fan.ground_km):
        assert h[0] == pytest.approx(0.0, abs=1e-6) and h[-1] == pytest.approx(0.0, abs=1e-6)
        assert g[-1] == pytest.approx(gr, rel=1e-6)


# ---------------------------------------------------------------- derived quantities

def test_skip_distance_grows_with_frequency():
    sk = skip_distances(IONO, [6.0, 10.0, 14.0, 18.0])
    assert sk[0] == 0.0  # below foF2
    assert np.all(np.diff(sk[1:]) > 0)


F_GRID = np.arange(8.0, 26.0, 0.25)


def test_muf_grows_with_range_and_methods_agree():
    mv = muf_vs_range(IONO, [1000.0, 2000.0, 3000.0], freqs_mhz=F_GRID)
    assert np.all(np.diff(mv) > 0)
    assert muf(IONO, 2000.0, f_lo=18.0, f_hi=22.0) == pytest.approx(mv[1], abs=0.3)


def test_scale_invariance_with_fof2():
    """No field, single layer: the ray geometry depends only on f / foF2."""
    a = Ionosphere.simple(foF2=6.0, foE=0.0)
    b = Ionosphere.simple(foF2=10.0, foE=0.0)
    assert skip_distances(a, [9.0])[0] == pytest.approx(skip_distances(b, [15.0])[0], rel=1e-3)


def test_vertical_ionogram_shape():
    io = Ionosphere.simple(foF2=10, foE=3.2, foF1=4.5, hmF2=320)
    f = np.array([1.0, 2.0, 3.19, 3.25, 6.0, 9.9, 10.1])
    hv = vertical_ionogram(io, f)
    assert 85 < hv[0] < hv[1] < hv[2]  # rising toward the E cusp
    assert hv[3] > 200  # just above foE: reflected by the F region
    assert hv[5] > hv[4]  # rising toward the F2 cusp
    assert np.isnan(hv[6])  # above foF2: no vertical echo


def test_oblique_ionogram_nose_at_muf():
    tr = oblique_ionogram(IONO, 1500.0, np.arange(14.0, 18.0, 0.25))
    f_nose = tr.f_mhz[tr.mode == "F"].max()
    assert f_nose == pytest.approx(muf_vs_range(IONO, [1500.0], freqs_mhz=np.arange(14.0, 18.0, 0.25))[0], abs=0.3)
    assert {"low", "high"} <= set(tr.ray[tr.mode == "F"])


def test_tabulated_profile_gives_same_muf():
    h = np.arange(0.0, 600.0, 2.0)
    tab = ProfileTable.from_profile(h, IONO.plasma_freq_mhz(h))
    grid = np.arange(14.0, 18.0, 0.25)
    assert muf_vs_range(tab, [1500.0], grid)[0] == pytest.approx(muf_vs_range(IONO, [1500.0], grid)[0], abs=0.3)


def test_target_illumination_follows_muf():
    """A target at 1500 km is reachable below MUF(1500) and sits in the skip zone above it."""
    fine = np.arange(1.0, 70.0, 0.25)
    below = trace_fan(IONO, 14.0, fine, record_paths=True)
    above = trace_fan(IONO, 19.0, fine, record_paths=True)
    hits_b, cross_b, group_b = target_hits(below, 1500.0, 10.0, 50.0)
    hits_a, _, _ = target_hits(above, 1500.0, 10.0, 50.0)
    assert hits_b.any() and not hits_a.any()
    assert np.all(np.abs(cross_b[hits_b] - 1500.0) <= 50.0)
    # echo group range: longer than the ground range, shorter than the landing group path
    assert np.all(group_b[hits_b] > cross_b[hits_b]) and np.all(group_b[hits_b] < below.group_km[hits_b])


def test_echo_group_range_breit_tuve_flat_earth():
    """Flat Earth: group path to a point at altitude a = straight-line path to that point via the virtual apex."""
    fan = trace_fan(FLAT, 10.0, [20.0], record_paths=True)
    d_land = fan.ground_km[0]
    a = 5.0
    hits, cross, gt = target_hits(fan, d_land - a / np.tan(np.radians(20.0)), a, 5.0, re_km=FLAT.re_km)
    assert hits[0]
    expected = fan.group_km[0] - a / np.sin(np.radians(20.0))
    assert gt[0] == pytest.approx(expected, rel=2e-3)


def test_target_hits_needs_paths():
    with pytest.raises(ValueError):
        target_hits(trace_fan(IONO, 12.0, [10.0]), 1500.0)


# ---------------------------------------------------------------- surface wave and Bragg

def test_bragg_frequency_known_values():
    assert bragg_frequency_hz(13.4) == pytest.approx(0.3735, abs=1e-3)
    assert bragg_frequency_hz(4.0 * 13.4) == pytest.approx(2.0 * bragg_frequency_hz(13.4))  # scales as sqrt(f)


def test_current_from_shift_roundtrip():
    f = 13.4
    v = 0.4
    shift = 2 * v * f * 1e6 / 299_792_458.0
    assert current_from_shift(shift, f) == pytest.approx(v)


def test_ground_wave_sea_beats_land_and_decays():
    d = np.array([10.0, 50.0, 100.0])
    sea = ground_wave_field_dbuv(d, 10.0, **SEA)
    land = ground_wave_field_dbuv(d, 10.0, **DRY_GROUND)
    assert np.all(sea > land) and np.all(np.diff(sea) < 0)
    assert sea[-1] - land[-1] > 40
    assert norton_attenuation(0.0) == pytest.approx(1.0)


# ---------------------------------------------------------------- figures (smoke tests, small grids)

def test_figures_render(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    from ew_toolbox.hf import plots as P

    P.plot_ray_fan(IONO, 12.0, elevations_deg=[5, 15, 30, 50]).savefig(tmp_path / "fan.png")
    P.plot_profile(IONO).savefig(tmp_path / "prof.png")
    P.plot_vertical_ionogram(IONO).savefig(tmp_path / "vi.png")
    P.plot_oblique_ionogram(IONO, 1500.0, freqs_mhz=np.arange(10.0, 18.0, 1.0)).savefig(tmp_path / "oi.png")
    P.plot_coverage(IONO, freqs_mhz=np.arange(4.0, 20.0, 2.0)).savefig(tmp_path / "cov.png")
    P.plot_muf_curves({"a": IONO}, freqs_mhz=np.arange(8.0, 24.0, 2.0)).savefig(tmp_path / "muf.png")
    P.plot_ground_wave().savefig(tmp_path / "gw.png")
    P.plot_sea_echo().savefig(tmp_path / "sea.png")
    P.animate_frequency_sweep(IONO, str(tmp_path / "sweep.gif"), freqs_mhz=[6.0, 12.0], elevations_deg=[10, 30])
    P.animate_frequency_sweep(IONO, str(tmp_path / "sweep_t.gif"), freqs_mhz=[12.0, 20.0], elevations_deg=[10, 30],
                              target_range_km=1500.0)
    P.plot_ray_fan(IONO, 12.0, elevations_deg=[5, 15, 30], target_range_km=1500.0).savefig(tmp_path / "fan_t.png")
    assert all((tmp_path / n).stat().st_size > 1000 for n in
               ("fan.png", "prof.png", "vi.png", "oi.png", "cov.png", "muf.png", "gw.png", "sea.png", "sweep.gif",
                "sweep_t.gif", "fan_t.png"))
