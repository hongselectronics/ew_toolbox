import numpy as np
import pytest

from ew_toolbox.sar import waves as W


def test_sea_has_the_pierson_moskowitz_height_and_its_field_matches():
    sea = W.Sea(n=256, dx=8.0, wind_ms=10.0, seed=1)
    assert sea.hs == pytest.approx(0.21 * 10.0 ** 2 / 9.81, rel=0.1)     # PM: Hs = 0.21 U^2 / g
    assert 4 * sea.elevation().std() == pytest.approx(sea.hs, rel=0.1)
    assert sea.radial_velocity().std() == pytest.approx(W.radial_velocity_spread(sea), rel=0.1)
    # the per-area wavenumber spectrum k^-4 exp(-0.74 (g / k U^2)^2) peaks at k = sqrt(0.37) g / U^2
    assert 2 * np.pi * 10.0 ** 2 / (np.sqrt(0.37) * 9.81) == pytest.approx(sea.peak_wavelength(), rel=0.08)


def test_each_component_obeys_deep_water_dispersion():
    sea = W.Sea(n=128, dx=8.0, wind_ms=10.0, direction_deg=20.0, seed=2)
    fa, fb = np.fft.fft2(sea.elevation(0.0)), np.fft.fft2(sea.elevation(0.7))
    i = np.unravel_index(np.argmax(sea.variance), sea.variance.shape)
    k = np.hypot(sea.kx[i], sea.ky[i])
    # the real field holds the component at k (phase -w t) and its conjugate at -k; the FFT bin at k sees the former
    assert np.angle(fb[i] / fa[i]) == pytest.approx(np.angle(np.exp(-1j * np.sqrt(9.81 * k) * 0.7)), abs=1e-6)


def test_no_motion_gives_the_tilt_image():
    sea = W.Sea(n=128, dx=8.0, seed=3)
    img = W.sar_image(sea, 0.0, tilt=2.0, resolution_m=0.0)
    assert np.allclose(img, np.clip(1 + 2.0 * sea.range_slope(), 0, None), atol=1e-9)


def test_caustics():
    assert W.caustic_separation(0.8) == 0.0
    assert W.caustic_separation(np.pi / 2) == pytest.approx(0.105, abs=0.002)
    _, img = W.single_wave_image(np.pi / 2, resolution_frac=0.1)
    assert W.peaks_per_wavelength(img) == 1
    _, img = W.single_wave_image(2.5, resolution_frac=0.1)
    assert W.peaks_per_wavelength(img) == 2
    _, img = W.single_wave_image(0.5, resolution_frac=0.0)
    x = np.linspace(0, 1, 400, endpoint=False) + 0.5 / 400
    assert img.mean() == pytest.approx(1.0, abs=1e-9) and len(x) == len(img)


@pytest.mark.parametrize("direction", [30.0, 150.0, 240.0, 300.0])
def test_cross_spectrum_tells_which_way_the_waves_go(direction):
    sea = W.Sea(n=256, dx=8.0, wind_ms=12.0, direction_deg=direction, seed=int(direction))
    c = W.look_cross_spectrum(sea, 30.0, 0.3, looks=1, seed=3, resolution_m=16.0)
    err = (W.direction_from_cross(sea, c) - direction + 180) % 360 - 180
    assert abs(err) < 30


def test_bunching_brings_out_azimuth_waves_then_scrambles_them():
    sea = W.Sea(n=256, dx=8.0, wind_ms=12.0, direction_deg=0.0, seed=2)
    v = [W.wave_visibility(sea, W.sar_image(sea, b, resolution_m=16.0, looks=4, rng=1)) for b in (0.0, 40.0, 115.0)]
    assert v[1] > 3 * v[0] and v[2] < 0.5 * v[1]
