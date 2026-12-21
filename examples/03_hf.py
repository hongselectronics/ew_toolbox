# -*- coding: utf-8 -*-
"""HF propagation: an ionosphere, a ray fan, skip distance, MUF and ionograms.

Spyder: Ctrl+Enter runs the cell under the cursor; each plot opens in the Plots pane.
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox.hf import Ionosphere, muf, skip_distance, vertical_ionogram
from ew_toolbox.hf import plots as hfp

# %% A daytime ionosphere: quasi-parabolic E and F2 layers
day = Ionosphere.simple(foF2=9.0, foE=3.5)
print(f"peak plasma frequency (foF2) {day.fmax_mhz:.1f} MHz")
hfp.plot_profile(day)

# %% Rays at 14 MHz over a curved Earth
hfp.plot_ray_fan(day, 14.0, title="14 MHz, daytime")

# %% Skip distance and the MUF for a 2000 km path
for f in (10.0, 14.0, 18.0, 22.0):
    print(f"{f:4.0f} MHz: skip distance {skip_distance(day, f):6.0f} km")
print(f"MUF for 2000 km: {muf(day, 2000.0):.1f} MHz")

# %% Vertical ionogram: virtual height against frequency
freqs = np.arange(1.0, 9.5, 0.05)
h_virtual = vertical_ionogram(day, freqs)
fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
ax.plot(freqs, h_virtual)
ax.set_xlabel("frequency (MHz)")
ax.set_ylabel("virtual height (km)")
ax.set_title("Vertical ionogram: the E and F2 cusps")
ax.grid(alpha=0.3)

# %% Oblique ionogram for a 1500 km path
hfp.plot_oblique_ionogram(day, 1500.0)
