# -*- coding: utf-8 -*-
"""EW calculators: J/S, burn-through, radar horizon, pulse arithmetic.

Spyder: run one cell at a time with Ctrl+Enter (Shift+Enter runs it and moves on). Figures appear
in the Plots pane; the results stay in the Variable Explorer.
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox import calculators as calc

# %% Jammer-to-signal ratio for a self-screening jammer
# A 1 kW, 10 dBi jammer on a 5 m^2 target, against a 1 MW, 35 dBi radar at 10 GHz, 50 km away.
jammer_eirp_dbw = calc.effective_isotropic_radiated_power(1e3, 10.0)
radar_eirp_dbw = calc.effective_isotropic_radiated_power(1e6, 35.0)
js_db = calc.jammer_to_signal_ratio_db(jammer_eirp_dbw, radar_eirp_dbw, 5.0, 10e9, 50e3, 50e3)
print(f"J/S at 50 km: {js_db:.1f} dB")

# %% Burn-through with the jammer standing off at 50 km while the target closes
# The radar range at which J/S falls to the given value: inside it, the echo wins.
for need in (0.0, 10.0):
    r = calc.burn_through_range(jammer_eirp_dbw, radar_eirp_dbw, 5.0, 10e9, 50e3, required_js_db=need)
    print(f"target range where J/S = {need:g} dB: {r / 1e3:.1f} km")

# %% J/S against range (self-screening: the jammer rides on the target)
ranges_km = np.linspace(1, 150, 300)
js = [calc.jammer_to_signal_ratio_db(jammer_eirp_dbw, radar_eirp_dbw, 5.0, 10e9, r * 1e3, r * 1e3) for r in ranges_km]
fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
ax.plot(ranges_km, js)
ax.axhline(0, color="0.5", lw=0.8)
ax.set_xlabel("range (km)")
ax.set_ylabel("J/S (dB)")
ax.set_title("Self-screening jammer: J/S falls 20 dB per decade as the target closes")
ax.grid(alpha=0.3)

# %% Radar horizon and pulse arithmetic
print(f"radar at 30 m, target at 10 m: horizon {calc.radar_horizon_m(30.0, 10.0) / 1e3:.1f} km (4/3 Earth)")
prf = 1000.0
print(f"PRF {prf:g} Hz: PRI {calc.pulse_repetition_interval(prf) * 1e6:.0f} us, "
      f"unambiguous range {calc.unambiguous_range_m(prf) / 1e3:.0f} km, "
      f"duty cycle with 1 us pulses {calc.duty_cycle(1e-6, prf) * 100:.2f} %")
