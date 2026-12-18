"""Satellite link budgets and a transparent ("bent-pipe") transponder with a jammer on its uplink.

The link equation in decibels:

    C/N0 = EIRP - L + G/T + 228.6   (dB-Hz)

with ``L`` the free-space loss ``20 log10(4 pi d / lambda)`` plus whatever the atmosphere adds,
``G/T`` the receiving system's figure of merit (dB/K) and 228.6 minus Boltzmann's constant in
dBW/K/Hz. A transparent transponder amplifies whatever arrives in its band and sends it back
down, so the end-to-end carrier-to-noise ratio is the uplink and downlink ratios combined as
``1 / (1/up + 1/down)``.

A jammer on the uplink hurts such a link in two ways, and :class:`BentPipe` computes both:

1. **Retransmitted jamming.** The transponder relays the jammer along with the carrier, so the
   ground terminal receives it as extra noise: ``C/J0 = (C/J) x max(B_jammer, B_signal)``.
2. **Power robbing.** The transponder's amplifier has only so much output power, and each signal
   gets a share in proportion to its input power. A jammer that drives the amplifier into
   saturation takes most of the output, and the carrier's downlink weakens by the same amount.

Against a strong downlink (a big ground terminal) the first effect ends the link; against a small
terminal that was already short of downlink power the second can come first.

The amplifier is a travelling-wave tube in Saleh's normalised form, ``P_out / P_sat = 4 p / (1 + p)^2``
with ``p`` the input power over the input power at saturation, or an ideal linear one that clips.
Left out: the extra suppression of a weak signal by a strong one in a saturated amplifier (up to
6 dB against a constant-envelope jammer) and intermodulation products.

References: G. Maral and M. Bousquet, *Satellite Communications Systems*, ch. 5; T. Pratt and
C. Bostian, *Satellite Communications*, ch. 4; A. A. M. Saleh, "Frequency-independent and
frequency-dependent nonlinear models of TWT amplifiers," IEEE Trans. Commun. 29(11), 1981;
B. Sklar, *Digital Communications*, 2nd ed., ch. 5 and 12.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

C = 299_792_458.0
BOLTZMANN_DBW = -228.5991        # 10 log10(1.380649e-23)

_erfc = np.frompyfunc(math.erfc, 1, 1)


def fspl_db(d_m, f_hz):
    """Free-space loss between isotropic antennas."""
    return 20 * np.log10(4 * np.pi * np.asarray(d_m, dtype=float) * f_hz / C)


def dish_gain_dbi(diameter_m: float, f_hz: float, efficiency: float = 0.6) -> float:
    return float(10 * np.log10(efficiency * (np.pi * diameter_m * f_hz / C) ** 2))


def dish_beamwidth_deg(diameter_m: float, f_hz: float) -> float:
    """Half-power beamwidth, 70 wavelengths over the diameter."""
    return float(70.0 * C / f_hz / diameter_m)


def pointing_loss_db(off_axis_deg, beamwidth_deg: float):
    """Loss of a parabolic main beam off its axis: 12 (angle / beamwidth)^2 dB."""
    return 12.0 * (np.asarray(off_axis_deg, dtype=float) / beamwidth_deg) ** 2


def g_over_t_dbk(gain_dbi: float, noise_temp_k: float) -> float:
    return float(gain_dbi - 10 * np.log10(noise_temp_k))


def cn0_dbhz(eirp_dbw, loss_db, g_over_t):
    """Carrier to noise density: EIRP less the path loss, plus G/T, less Boltzmann's constant."""
    return np.asarray(eirp_dbw, dtype=float) - loss_db + g_over_t - BOLTZMANN_DBW


def combine_db(*ratios_db):
    """Ratios that add as noise: 1 / (1/a + 1/b + ...), all in dB."""
    total = sum(10 ** (-np.asarray(r, dtype=float) / 10) for r in ratios_db)
    return -10 * np.log10(total)


def qpsk_ber(ebn0_db):
    """Bit error rate of uncoded BPSK or QPSK on a Gaussian channel: Q(sqrt(2 Eb/N0))."""
    x = np.sqrt(10 ** (np.asarray(ebn0_db, dtype=float) / 10))
    return 0.5 * np.asarray(_erfc(x), dtype=float)


def tolerable_js_db(spread_hz: float, bit_rate_hz: float, required_ebn0_db: float, loss_db: float = 0.0) -> float:
    """Jammer-to-signal ratio a spread-spectrum link survives: processing gain less the Eb/J0 it needs.

    ``J/S = 10 log10(W / R) - (Eb/J0)_required - L`` for a jammer spread over the whole band ``W``.
    """
    return float(10 * np.log10(spread_hz / bit_rate_hz) - required_ebn0_db - loss_db)


def amplifier_output(p_in, kind: str = "twta"):
    """Output power over saturated output, for input power ``p_in`` over the input power at saturation."""
    p = np.asarray(p_in, dtype=float)
    if kind == "linear":
        return np.minimum(p, 1.0)
    if kind == "twta":
        return 4 * p / (1 + p) ** 2
    raise ValueError("amplifier kind must be 'twta' or 'linear'")


@dataclass
class Jammer:
    eirp_dbw: float
    bandwidth_hz: float                  # noise bandwidth, centred on the carrier
    slant_m: float = 38.5e6
    discrimination_db: float = 0.0       # how far the satellite's receive antenna is down towards the jammer
    loss_db: float = 0.0                 # atmosphere on the jammer's path


@dataclass
class LinkResult:
    cn0_up_dbhz: float
    cn0_down_dbhz: float
    cj0_dbhz: float                      # inf without a jammer
    cn0_total_dbhz: float
    ebn0_db: float
    margin_db: float
    ber: float
    input_backoff_db: float              # total drive below saturation (positive = backed off)
    output_backoff_db: float
    carrier_share_db: float              # the carrier's output power below the saturated output
    robbing_db: float                    # how much of that the jammer took
    js_db: float                         # jammer over carrier at the satellite (-inf without a jammer)

    @property
    def closes(self) -> bool:
        return self.margin_db >= 0.0


@dataclass
class BentPipe:
    """A carrier through a transparent transponder, optionally with a noise jammer on the uplink.

    The satellite is described by its receive G/T, the flux density that saturates the transponder
    (``sfd_dbw_m2``), its saturated EIRP and the transponder's bandwidth. ``other_traffic_db`` is the
    input power of the transponder's other carriers relative to saturation (None for a carrier
    that has the transponder to itself).
    """

    f_up_hz: float = 14.25e9
    f_down_hz: float = 11.95e9
    sat_g_over_t_dbk: float = 3.0
    sfd_dbw_m2: float = -88.0
    sat_eirp_dbw: float = 50.0
    bandwidth_hz: float = 36e6
    amplifier: str = "twta"
    other_traffic_db: float | None = -6.0

    def flux_dbw_m2(self, eirp_dbw: float, slant_m: float, loss_db: float = 0.0) -> float:
        return float(eirp_dbw - 10 * np.log10(4 * np.pi * slant_m ** 2) - loss_db)

    def run(self, eirp_dbw: float, bit_rate_hz: float, es_g_over_t_dbk: float, signal_bw_hz: float | None = None,
            slant_up_m: float = 38.5e6, slant_down_m: float = 38.5e6, loss_up_db: float = 0.0, loss_down_db: float = 0.0,
            required_ebn0_db: float = 4.5, jammer: Jammer | None = None) -> LinkResult:
        """The link's carrier-to-noise ratios, bit error rate and margin."""
        bw = signal_bw_hz or 1.2 * bit_rate_hz
        up = float(cn0_dbhz(eirp_dbw, fspl_db(slant_up_m, self.f_up_hz) + loss_up_db, self.sat_g_over_t_dbk))
        p_c = 10 ** ((self.flux_dbw_m2(eirp_dbw, slant_up_m, loss_up_db) - self.sfd_dbw_m2) / 10)
        p_n = p_c / 10 ** ((up - 10 * np.log10(self.bandwidth_hz)) / 10)          # thermal noise in the transponder
        p_o = 0.0 if self.other_traffic_db is None else 10 ** (self.other_traffic_db / 10)
        p_j = 0.0
        if jammer is not None:
            p_j = 10 ** ((self.flux_dbw_m2(jammer.eirp_dbw, jammer.slant_m, jammer.loss_db) - jammer.discrimination_db
                          - self.sfd_dbw_m2) / 10)
        quiet = p_c + p_n + p_o
        total = quiet + p_j
        gain = float(amplifier_output(total, self.amplifier)) / total             # output per unit input
        gain_quiet = float(amplifier_output(quiet, self.amplifier)) / quiet
        share = 10 * np.log10(p_c * gain)
        down = float(cn0_dbhz(self.sat_eirp_dbw + share, fspl_db(slant_down_m, self.f_down_hz) + loss_down_db,
                              es_g_over_t_dbk))
        cj0 = float("inf") if p_j == 0 else float(10 * np.log10(p_c / p_j * max(jammer.bandwidth_hz, bw)))
        tot = float(combine_db(up, down, cj0)) if p_j else float(combine_db(up, down))
        ebn0 = tot - 10 * np.log10(bit_rate_hz)
        return LinkResult(up, down, cj0, tot, float(ebn0), float(ebn0 - required_ebn0_db), float(qpsk_ber(ebn0)),
                          float(-10 * np.log10(total)), float(-10 * np.log10(amplifier_output(total, self.amplifier))),
                          float(share), float(10 * np.log10(gain_quiet / gain)),
                          float("-inf") if p_j == 0 else float(10 * np.log10(p_j / p_c)))

    def jammer_eirp_to_break_dbw(self, jammer_bw_hz: float, lo_dbw: float = 20.0, hi_dbw: float = 120.0, **link) -> float:
        """Smallest jammer EIRP (dBW) that takes the link's margin to zero, by bisection; nan if it never closes."""
        base = {k: v for k, v in link.items() if k != "jammer"}
        template = link.get("jammer") or Jammer(0.0, jammer_bw_hz)

        def margin(e):
            j = Jammer(e, jammer_bw_hz, template.slant_m, template.discrimination_db, template.loss_db)
            return self.run(jammer=j, **base).margin_db
        if self.run(**base).margin_db < 0:
            return float("nan")
        if margin(hi_dbw) > 0:
            return float("inf")
        for _ in range(60):
            mid = (lo_dbw + hi_dbw) / 2
            lo_dbw, hi_dbw = (mid, hi_dbw) if margin(mid) > 0 else (lo_dbw, mid)
        return float(hi_dbw)
