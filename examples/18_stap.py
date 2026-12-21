# -*- coding: utf-8 -*-
"""Space-time adaptive processing for an airborne GMTI radar: clutter ridge, SINR loss, a range-Doppler map.

Spyder: Ctrl+Enter runs the cell under the cursor. Change the PRF (beta), add a jammer or make the ground move.
"""

# %% Imports
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox import stap
from ew_toolbox.stap import demos

# %% The radar, and how many dimensions its clutter fills
r = stap.Radar()                                      # 8 channels, 10 pulses, beta 1
print(f"beta {r.beta:.2f}; Brennan's rule {stap.brennan_rank(r):.0f}; computed {stap.clutter_rank(r, 0.0)}")

# %% SINR loss of the optimum and of three-bin post-Doppler STAP, with a jammer at 40 degrees
rj = replace(r, jammers_deg=(40.0,), jnr_db=30.0)
dop = stap.dopplers(rj)
fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
for name, fn in (("optimum", None), ("post-Doppler, 3 bins", stap.post_doppler_weights(rj, 3))):
    loss = 10 * np.log10(stap.sinr_loss(rj, fn, dop=dop))
    ax.plot(dop, loss, label=f"{name}: MDV {stap.mdv(rj, loss, dop):.1f} m/s")
ax.set_ylim(-50, 2)
ax.set_xlabel("Doppler (Hz)")
ax.set_ylabel("SINR loss (dB)")
ax.legend()

# %% A mover at 8 m/s among clutter, found by post-Doppler STAP
x = stap.cube(r, 120, targets=[(40, 0.0, 8.0, 0.0)], rng=1)
power, d = stap.range_doppler(r, x, "post-doppler")
cell, j = np.unravel_index(np.argmax(10 * np.log10(power[:, np.abs(d) > 10])), power[:, np.abs(d) > 10].shape)
print(f"strongest cell away from the clutter notch: range cell {cell}, {d[np.abs(d) > 10][j]:.1f} Hz")

# %% The worked scenes from docs/stap.md
for run in (demos.run_clutter, demos.run_loss, demos.run_map):
    lines, figs, data = run()
    print("\n".join(lines))
