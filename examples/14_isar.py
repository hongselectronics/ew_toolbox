# -*- coding: utf-8 -*-
"""ISAR of a rolling, pitching ship: choose the imaging window, then read a rotating antenna's rate.

Spyder: Ctrl+Enter runs the cell under the cursor. Change the sea (Motion), the look angle or the window.
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox import isar
from ew_toolbox.isar import demos

# %% A frigate rolling 5 deg over 10 s, seen 60 deg off the bow
ship, motion, radar = isar.Ship.frigate(), isar.Motion(roll_deg=5.0, roll_s=10.0), isar.Radar()
u = isar.look(60, 2)
e = isar.echoes(ship, motion, radar, u, duration_s=30.0)

# %% Score every 2 s window, and compare with the true change in rotation
sc = isar.window_scores(e, window_s=2.0)
truth = np.array([isar.truth_variation(motion, u, s, 2.0)[0] for s in sc["starts"]])
best = sc["starts"][np.argmin(sc["steady"])]
print(f"steadiest window starts {best:.2f} s; its true change {truth[np.argmin(sc['steady'])]:.3f}, "
      f"median {np.median(truth):.3f}")

# %% The image over that window
power, f = isar.image(e, best, 2.0)
fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
ax.pcolormesh(e.ranges_m, f, 10 * np.log10(power / power.max() + 1e-12), vmin=-35, vmax=0, cmap="magma", shading="auto")
ax.set_xlabel("range (m)")
ax.set_ylabel("Doppler (Hz)")

# %% A search antenna turning at 24 rpm on the mast, and its rate read from its flashes
rotor = dict(at=(6.0, 0.0, 26.0), radius_m=1.8, rpm=24.0)
e2 = isar.echoes(ship, motion, radar, u, duration_s=20.0, bins=192, rotor=rotor)
print(f"flashes at {np.round(isar.flashes(e2)[0], 2)} s; rate {isar.rotation_rate(e2) * 60:.2f} rpm")

# %% The worked scenes from docs/isar.md
for run in (demos.run_windows, demos.run_rotor):
    lines, figs, data = run()
    print("\n".join(lines))
