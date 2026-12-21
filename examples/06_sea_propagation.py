# -*- coding: utf-8 -*-
"""Propagation over the sea: two rays on a rough curved sea, ducts, the parabolic equation, fading.

Spyder: Ctrl+Enter runs the cell under the cursor.
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox import sea
from ew_toolbox.sea import demos

# %% One link: 5.8 GHz from a 25 m mast to a 4 m deck, 7.7 m/s wind
path = sea.SeaPath(5.8e9, 25.0, 4.0, pol="H", wind_ms=7.7)
d = np.linspace(200.0, 40e3, 2000)
loss = sea.path_loss_db(path, d)
free = 20 * np.log10(4 * np.pi * d * 5.8e9 / 299_792_458.0)
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
ax.plot(d / 1e3, free, color="0.5", lw=1, label="free space")
ax.plot(d / 1e3, loss, label="two rays over the sea, then diffraction")
ax.invert_yaxis()
ax.set_xlabel("range (km)")
ax.set_ylabel("path loss (dB)")
ax.legend()
ax.grid(alpha=0.3)
print(f"radio horizon {sea.horizon_m(25.0, 4.0) / 1e3:.1f} km")

# %% The same link in a 15 m evaporation duct
ducted = sea.SeaPath(5.8e9, 25.0, 4.0, pol="H", wind_ms=7.7, duct_m=15.0)
ax.plot(d / 1e3, sea.path_loss_db(ducted, d), label="with a 15 m evaporation duct")
ax.legend()
fig

# %% The worked scenes from docs/sea.md: each returns (lines, figures, data)
for run in (demos.run_link, demos.run_coverage, demos.run_fading):
    lines, figs, data = run()
    print("\n".join(lines))
