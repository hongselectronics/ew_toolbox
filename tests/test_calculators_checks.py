"""The quick-look calculators against textbook values, their input checks, and the HF noise and HFSWR plots."""

import math

import pytest

from ew_toolbox import calculators as c


def test_textbook_values():
    assert c.free_space_path_loss_db(1e9, 1e3) == pytest.approx(92.45, abs=0.01)      # 20 log(4 pi R / lambda)
    assert c.effective_isotropic_radiated_power(100.0, 10.0) == pytest.approx(30.0)
    assert c.unambiguous_range_m(1e3) == pytest.approx(149_896.2, abs=0.1)
    assert c.pulse_repetition_interval(2e3) == pytest.approx(5e-4)
    assert c.duty_cycle(1e-6, 1e3) == pytest.approx(1e-3)
    assert c.coherent_false_target_spacing(1e-6) == pytest.approx(149.9, abs=0.1)
    assert c.radar_horizon_m(20.0) == pytest.approx(15_963, abs=2)                     # sqrt(2 R h)
    assert c.radar_horizon_m(20.0, 100.0) == pytest.approx(15_963 + 35_696, abs=3)
    assert c.hop_overlap_fraction(5e6, 50e6) == pytest.approx(0.1)
    assert c.hop_overlap_fraction(80e6, 50e6) == 1.0


def test_burn_through_is_where_js_meets_the_requirement():
    kw = dict(jammer_eirp_dbw=30.0, radar_eirp_dbw=80.0, target_rcs_m2=5.0, frequency_hz=10e9,
              jammer_to_radar_range_m=50e3)
    r = c.burn_through_range(required_js_db=0.0, **kw)
    js = c.jammer_to_signal_ratio_db(range_m=r, **kw)
    assert js == pytest.approx(0.0, abs=1e-6)
    assert c.jammer_to_signal_ratio_db(range_m=r / 2, **kw) == pytest.approx(-40 * math.log10(2), abs=1e-6)


@pytest.mark.parametrize("call", [
    lambda: c.free_space_path_loss_db(0, 1),
    lambda: c.free_space_path_loss_db(1e9, -1),
    lambda: c.effective_isotropic_radiated_power(0, 3),
    lambda: c.jammer_to_signal_ratio_db(30, 80, 0, 1e9, 1e3, 1e3),
    lambda: c.jammer_to_signal_ratio_db(30, 80, 1, 1e9, 0, 1e3),
    lambda: c.burn_through_range(30, 80, 0, 1e9, 1e3),
    lambda: c.burn_through_range(30, 80, 1, 1e9, 0),
    lambda: c.coherent_false_target_spacing(-1e-6),
    lambda: c.pulse_repetition_interval(0),
    lambda: c.duty_cycle(1e-3, 0),
    lambda: c.duty_cycle(2e-3, 1e3),
    lambda: c.unambiguous_range_m(-5),
    lambda: c.radar_horizon_m(-1),
    lambda: c.hop_overlap_fraction(0, 1),
])
def test_input_checks(call):
    with pytest.raises(ValueError):
        call()


def test_noise_and_hfswr_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ew_toolbox.hf import hfswr, noise

    fig = noise.plot_noise()
    assert len(fig.axes[0].lines) == 5                          # three hours, man-made, galactic
    fig, maps = hfswr.plot_swr_environment(max_range_km=150)
    assert len(fig.axes) >= 3 and len(maps) == 2              # ship-mode and air-mode maps, and the spectrum
    plt.close("all")
