import math

from ew_toolbox.calculators import (
    burn_through_range,
    coherent_false_target_spacing,
    duty_cycle,
    free_space_path_loss_db,
    hop_overlap_fraction,
    pulse_repetition_interval,
    radar_horizon_m,
    unambiguous_range_m,
)


def test_fspl_increases_with_range():
    a = free_space_path_loss_db(10e9, 1_000)
    b = free_space_path_loss_db(10e9, 2_000)
    assert b > a


def test_burnthrough_is_positive():
    bt = burn_through_range(55, 70, 3, 10e9, 80_000)
    assert bt > 0


def test_false_target_spacing():
    spacing = coherent_false_target_spacing(1e-6)
    assert math.isclose(spacing, 149.896229, rel_tol=1e-4)


def test_pri_and_duty_cycle():
    pri = pulse_repetition_interval(2_000)
    assert math.isclose(pri, 0.0005)
    assert math.isclose(duty_cycle(10e-6, 2_000), 0.02)


def test_unambiguous_range():
    assert math.isclose(unambiguous_range_m(1_000), 149896.229, rel_tol=1e-6)


def test_radar_horizon_increases_with_height():
    low = radar_horizon_m(5, 0)
    high = radar_horizon_m(20, 0)
    assert high > low


def test_hop_overlap_capped_to_one():
    assert math.isclose(hop_overlap_fraction(10, 100), 0.1)
    assert math.isclose(hop_overlap_fraction(200, 100), 1.0)
