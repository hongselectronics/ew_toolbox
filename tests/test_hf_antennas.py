"""HF antennas over real ground: checks against NEC-2, ITU-R BS.705 and closed forms."""

import numpy as np
import pytest

from ew_toolbox.hf.antennas import (
    C_M_PER_US,
    GROUNDS,
    KITS,
    Banded,
    Curtain,
    Directional,
    Ground,
    HorizontalDipole,
    LinearArray,
    Monopole,
    azimuth_beamwidth_deg,
    kit,
    summarize,
)

F = 15.0
LAM = C_M_PER_US / F
ELEV = np.array([2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0, 80.0])

# Gain in dBi from NEC-2 (through PyNEC 1.7.3.6) at 15 MHz, azimuth 0, at the elevations in ELEV.
# Monopole: 4.997 m, 21 segments, radius 10 mm, on a perfectly conducting ground; real grounds enter as a second
# medium for the far field (GD card), which is the model the module uses. Dipole: 0.48 wavelength, 21 segments,
# radius 5 mm, over the named ground by the reflection-coefficient method (GN 0).
# test_live_nec2 below reruns these when PyNEC is installed.
NEC2 = {
    ("monopole", "perfect"): [5.18, 5.14, 4.99, 4.74, 4.39, 3.39, 1.07, -2.51, -12.20],
    ("monopole", "sea"): [2.92, 4.18, 4.48, 4.39, 4.11, 3.18, 0.91, -2.65, -12.33],
    ("monopole", "wet"): [-9.90, -4.02, -0.78, 0.46, 0.94, 0.84, -0.86, -4.16, -13.70],
    ("monopole", "dry"): [-12.96, -6.52, -2.67, -1.05, -0.30, -0.07, -1.50, -4.66, -14.11],
    ("dipole 0.5", "perfect"): [-10.82, -2.97, 2.69, 5.62, 7.28, 8.39, 6.41, 0.62, -18.03],
    ("dipole 0.5", "sea"): [-10.79, -2.93, 2.72, 5.63, 7.28, 8.37, 6.32, 0.41, -19.66],
    ("dipole 0.5", "wet"): [-10.69, -2.90, 2.63, 5.42, 6.95, 7.77, 5.31, -0.95, -9.29],
    ("dipole 0.5", "dry"): [-10.93, -3.19, 2.27, 4.99, 6.46, 7.23, 4.88, -0.39, -5.48],
    ("dipole 0.25", "perfect"): [-17.75, -9.83, -3.92, -0.59, 1.65, 4.46, 6.52, 7.28, 7.47],
    ("dipole 0.25", "wet"): [-17.41, -9.56, -3.77, -0.56, 1.56, 4.13, 5.85, 6.33, 6.31],
    ("dipole 0.25", "dry"): [-17.40, -9.59, -3.88, -0.74, 1.31, 3.76, 5.37, 5.80, 5.76],
    ("dipole 1.0", "wet"): [-4.97, 2.53, 7.02, 7.89, 6.16, -14.20, 7.12, 4.31, -9.15],
    ("dipole 1.0", "dry"): [-5.11, 2.35, 6.78, 7.60, 5.90, -10.45, 6.43, 3.99, -5.25],
}
# Lines of quarter-wave monopoles half a wavelength apart over perfect ground, each driven by the same voltage,
# so NEC-2 includes the coupling between them that the module leaves out. First seven elevations of ELEV.
NEC2_ARRAYS = {
    4: [12.25, 12.21, 12.06, 11.81, 11.47, 10.47, 8.16],
    8: [15.40, 15.36, 15.21, 14.96, 14.62, 13.62, 11.31],
    16: [18.48, 18.44, 18.30, 18.05, 17.70, 16.70, 14.40],
}
# ITU-R Rec. BS.705-1, Annex 1 pattern examples: (dipoles across, rows, lowest row in wavelengths,
# frequency / design frequency, gain in dB, elevation of the maximum in degrees). Curtains with a screen reflector.
BS705 = [
    (2, 2, 0.5, 1.0, 16.0, 17), (4, 3, 0.5, 1.0, 20.1, 12), (4, 4, 0.5, 0.7, 18.6, 13), (4, 4, 0.5, 1.0, 21.2, 9),
    (4, 4, 0.5, 1.4, 23.2, 7), (4, 4, 1.0, 1.0, 22.0, 7),
]
AVERAGE = Ground(4.0, 0.01, "average ground")       # the ground BS.705 uses for its diagrams


def _antenna(name):
    if name == "monopole":
        return Monopole(LAM / 4)
    return HorizontalDipole(0.48 * LAM, float(name.split()[1]) * LAM)


@pytest.mark.parametrize("key", list(NEC2))
def test_against_nec2(key):
    name, ground = key
    ref = np.array(NEC2[key])
    mine = _antenna(name).gain_dbi(ELEV, 0.0, F, ground)
    use = ref > -12.0                                   # deep nulls are compared by where they are, not how deep
    assert np.max(np.abs(mine - ref)[use]) < 0.3
    assert np.all(mine[~use] < -8.0)


@pytest.mark.parametrize("n", [4, 8, 16])
def test_arrays_against_nec2(n):
    arr = LinearArray(Monopole(LAM / 4), n, LAM / 2)
    assert np.max(np.abs(arr.gain_dbi(ELEV[:7], 0.0, F, "perfect") - NEC2_ARRAYS[n])) < 0.1


@pytest.mark.parametrize("m,n,h,ratio,gain,elev", BS705)
def test_curtains_against_itu_bs705(m, n, h, ratio, gain, elev):
    f0 = 10.0
    s = summarize(Curtain(m, n, h, design_mhz=f0), f0 * ratio, AVERAGE)
    assert abs(s.peak_dbi - gain) < 0.3
    assert abs(s.takeoff_deg - elev) < 1.0


def test_dipole_against_itu_bs705():
    s = summarize(HorizontalDipole(15.0, 9.0), 10.0, AVERAGE)      # "H 1/1/0.3": 5.9 dB at 47 degrees
    assert abs(s.peak_dbi - 5.9) < 0.2 and abs(s.takeoff_deg - 47) < 1.5


def test_live_nec2():
    """Rerun a monopole and a dipole in NEC-2 if PyNEC is installed (it is not a dependency)."""
    nec = pytest.importorskip("PyNEC")

    def run(wire, feed_seg, ground, far=None):
        ctx = nec.nec_context()
        ctx.get_geometry().wire(1, 21, *wire, 1.0, 1.0)
        ctx.geometry_complete(1)
        if ground == "pec":
            ctx.gn_card(1, 0, 0, 0, 0, 0, 0, 0)
        else:
            ctx.gn_card(0, 0, ground[0], ground[1], 0, 0, 0, 0)
        ctx.fr_card(0, 1, F, 0)
        ctx.ex_card(0, 1, feed_seg, 0, 1.0, 0, 0, 0, 0, 0)
        if far:
            ctx.gd_card(far[0], far[1], 0.0, 0.0)
        out = []
        for e in ELEV:
            ctx.rp_card(3 if far else 0, 1, 1, 0, 5, 0, 0, 90.0 - e, 0.0, 0.0, 0.0, 0.0, 0.0)
            out.append(float(ctx.get_radiation_pattern(len(out)).get_gain()[0, 0]))
        return np.array(out)

    got = run((0, 0, 0, 0, 0, LAM / 4, 0.01), 1, "pec", far=(30.0, 0.02))
    assert np.max(np.abs(got - Monopole(LAM / 4).gain_dbi(ELEV, 0.0, F, "wet"))) < 0.3
    half = 0.24 * LAM
    got = run((0, -half, LAM / 2, 0, half, LAM / 2, 0.005), 11, (15.0, 0.001))
    mine = HorizontalDipole(2 * half, LAM / 2).gain_dbi(ELEV, 0.0, F, "dry")
    assert np.max(np.abs(got - mine)[got > -12]) < 0.3


def test_reflection_coefficients():
    e = np.radians([0.5, 5.0, 30.0, 89.0])
    rv, rh = GROUNDS["perfect"].reflection(e, F)
    assert np.allclose(rv, 1) and np.allclose(rh, -1)
    for name in ("sea", "wet", "dry"):
        rv, rh = GROUNDS[name].reflection(e, F)
        assert np.all(np.abs(rv) <= 1 + 1e-9) and np.all(np.abs(rh) <= 1 + 1e-9)
        assert abs(rh[0] + 1) < 0.05                      # horizontal: -1 at grazing, whatever the ground
        assert rv[0].real < 0 < rv[-1].real               # vertical: flips sign through the pseudo-Brewster angle
    # for a poor conductor the pseudo-Brewster angle is atan(1 / sqrt(eps_r))
    assert abs(GROUNDS["dry"].brewster_deg(F) - np.degrees(np.arctan(1 / np.sqrt(15.0)))) < 0.2
    assert GROUNDS["sea"].brewster_deg(F) < 1.5 < 8.0 < GROUNDS["wet"].brewster_deg(F) < GROUNDS["dry"].brewster_deg(F)


def test_monopole_closed_forms():
    assert abs(Monopole(LAM / 4).gain_dbi(0.01, 0.0, F, "perfect") - 5.15) < 0.03       # quarter-wave: 5.15 dBi
    assert abs(Monopole(LAM / 50).gain_dbi(0.01, 0.0, F, "perfect") - 10 * np.log10(3.0)) < 0.02   # short: 3


@pytest.mark.parametrize("name", list(KITS))
def test_gain_integrates_to_one_over_perfect_ground(name):
    ant = kit(name)
    n_az = 2880 if name.startswith("rx") else 720
    s, w = np.polynomial.legendre.leggauss(160)
    s, w = 0.5 * (s + 1), 0.5 * w
    az = np.linspace(-180.0, 180.0, n_az, endpoint=False)
    gv, gh = ant.gain(np.degrees(np.arcsin(s))[:, None], az[None, :], F, "perfect")
    total = np.sum(w[:, None] * (gv + gh)) * 2 * np.pi / n_az
    assert abs(total / (4 * np.pi) - 1) < 0.01


def test_ground_loss_and_directivity():
    m = Monopole(LAM / 4)
    assert m.ground_loss_db(F, "perfect") == 0.0
    assert -1.0 < m.ground_loss_db(F, "sea") < 0.0
    assert m.ground_loss_db(F, "dry") < m.ground_loss_db(F, "wet") < -3.0
    e = np.linspace(1, 89, 45)
    # directivity divides the ground loss back out
    ratio = 10 * np.log10(m.directivity(e, 0.0, F, "dry")) - m.gain_dbi(e, 0.0, F, "dry")
    assert np.allclose(ratio, -m.ground_loss_db(F, "dry"), atol=1e-6)
    d = HorizontalDipole(LAM / 2, LAM / 2)
    assert d.ground_loss_db(F, "dry") > -1.5                # horizontal polarization loses little to the ground


def test_low_angle_gain_needs_the_sea_or_height():
    m = Monopole(LAM / 4)
    at5 = {g: float(m.gain_dbi(5.0, 0.0, F, g)) for g in ("perfect", "sea", "wet", "dry")}
    assert at5["perfect"] > at5["sea"] > at5["wet"] + 6 > at5["dry"] + 6
    # a horizontal dipole's take-off angle is set by its height: sin(elev) = wavelength / (4 h)
    for h in (0.5, 1.0):
        s = summarize(HorizontalDipole(LAM / 2, h * LAM), F, "perfect")
        assert abs(s.takeoff_deg - np.degrees(np.arcsin(1 / (4 * h)))) < 1.0


def test_linear_array_beam():
    n, d = 18, 10.0
    arr = LinearArray(Monopole(LAM / 4), n, d)
    assert abs(azimuth_beamwidth_deg(arr, F, "perfect", 0.5) - np.degrees(0.886 * LAM / (n * d))) < 0.1
    ham = LinearArray(Monopole(LAM / 4), n, d, taper="hamming")
    assert 1.35 < azimuth_beamwidth_deg(ham, F, "perfect", 0.5) / azimuth_beamwidth_deg(arr, F, "perfect", 0.5) < 1.6
    az = np.linspace(-90, 90, 3601)
    steered = LinearArray(Monopole(LAM / 4), n, d, steer_deg=20.0)
    assert abs(az[np.argmax(steered.gain_dbi(10.0, az, F, "perfect"))] - 20.0) < 0.3
    assert azimuth_beamwidth_deg(Monopole(LAM / 4), F) == 360.0
    pair = LinearArray(Monopole(LAM / 4), 8, LAM / 2, rows=2, row_spacing_m=LAM / 4)
    assert float(pair.gain_dbi(10.0, 0.0, F, "wet") - pair.gain_dbi(10.0, 180.0, F, "wet")) > 20.0
    single = LinearArray(Monopole(LAM / 4), 8, LAM / 2)
    assert 2.0 < float(pair.gain_dbi(10.0, 0.0, F, "wet") - single.gain_dbi(10.0, 0.0, F, "wet")) < 4.0


def test_directional_element():
    lp = Directional("v")
    assert 7.0 < lp.free_space_dbi() < 8.5                  # a log-periodic's usual gain
    s = summarize(lp, F, "sea")
    assert s.takeoff_deg < 10.0 and s.peak_dbi > lp.free_space_dbi() + 2.0
    assert summarize(Directional("h", height_wl=0.5), F, "wet").takeoff_deg > 15.0


def test_band_limits():
    c = Curtain(4, 4, 1.0, design_mhz=10.0)
    assert c.band_mhz() == (7.0, 14.0)
    assert Monopole(5.0).band_mhz() == (0.0, np.inf)
    pair = kit("curtain-pair", 15.0)
    assert isinstance(pair, Banded) and pair.band_mhz() == pytest.approx((6.3, 25.2))
    low, high = pair.antennas
    assert float(pair.gain_dbi(8.0, 0.0, 9.0, "wet")) == pytest.approx(float(low.gain_dbi(8.0, 0.0, 9.0, "wet")))
    assert float(pair.gain_dbi(8.0, 0.0, 20.0, "wet")) == pytest.approx(float(high.gain_dbi(8.0, 0.0, 20.0, "wet")))
    with pytest.raises(ValueError):
        kit("no such antenna")


def test_published_example_geometry():
    """The experimental radar described in Kolosov et al., Table 9.1, at 15 MHz: a transmit line of 18
    log-periodic elements (6 degrees, 20 dB) and a 2.5 km receive line of 256 monopole pairs (0.5 degrees, 27 dB
    in the table, about 30 dB in the text). The ground there is not given, so the published gains should fall
    between this model's values for poor and for perfect ground."""
    tx = LinearArray(Directional("v"), 18, 10.0)
    assert abs(azimuth_beamwidth_deg(tx, F, "wet") - 6.0) < 0.5
    assert summarize(tx, F, "dry").peak_dbi < 20.0 < summarize(tx, F, "perfect").peak_dbi
    widths, gains = [], []
    for taper in ("uniform", "hamming"):
        rx = LinearArray(Monopole(5.5), 256, 10.0, rows=2, row_spacing_m=4.7, taper=taper)
        widths.append(azimuth_beamwidth_deg(rx, F, "wet"))
        gains += [summarize(rx, F, g).peak_dbi for g in ("dry", "wet")]
    assert widths[0] < 0.5 < widths[1]
    assert 26.5 < min(gains) < 30.0 and 27.0 < max(gains) < 30.5
