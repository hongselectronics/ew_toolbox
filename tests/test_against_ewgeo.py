"""Cross-check against the independent ewgeo library. Skipped when ewgeo is not installed (it needs Python 3.12+)."""

import pytest

from ew_toolbox.geoloc import crosscheck

needs_ewgeo = pytest.mark.skipif(not crosscheck.available(), reason="ewgeo is not installed (pip install ewgeo)")


def test_module_loads_without_ewgeo():
    assert isinstance(crosscheck.available(), bool)
    assert len(crosscheck.POINTS_LLA) == 6 and len(crosscheck.EMITTERS_KM) == 5
    assert crosscheck.Check("x", 1, 0.5, "m", 1.0).ok and not crosscheck.Check("x", 1, 2.0, "m", 1.0).ok


@pytest.fixture(scope="module")
def checks():
    return {c.name: c for c in crosscheck.run_crosscheck()}


@needs_ewgeo
def test_every_comparison_is_within_its_limit(checks):
    assert len(checks) == 7
    for c in checks.values():
        assert c.ok, f"{c.name}: {c.difference:g} {c.unit} exceeds {c.tolerance:g}"


@needs_ewgeo
def test_agreement_is_much_tighter_than_the_limits(checks):
    assert checks["geodetic to ECEF"].difference < 2e-4                   # 0.1 mm: slightly different ellipsoid constants
    assert checks["TDOA range differences"].difference < 1e-9
    assert checks["FDOA (Doppler differences)"].difference < 1e-9          # also fixes the sign convention
    assert checks["TDOA error ellipse vs Cramer-Rao bound"].difference < 5e-4
    assert checks["TDOA + FDOA error ellipse vs Cramer-Rao bound"].difference < 5e-4


@needs_ewgeo
def test_report_names_the_library_version(checks):
    lines = crosscheck.report_lines(list(checks.values()))
    assert lines[0].startswith("Cross-check against ewgeo ") and len(lines) == 9
    assert all(line.rstrip().endswith("ok") for line in lines[2:])
