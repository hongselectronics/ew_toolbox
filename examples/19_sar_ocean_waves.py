# -*- coding: utf-8 -*-
"""Ocean waves in SAR images: velocity bunching, the azimuth cutoff, and wave direction from two looks.

Spyder: Ctrl+Enter runs the cell under the cursor. Change the wind, the wave direction or R/V (aircraft ~30 s,
satellite ~115 s).
"""

# %% Imports
import matplotlib.pyplot as plt

from ew_toolbox.sar import demos
from ew_toolbox.sar import waves as W

# %% A 12 m/s wind sea travelling 30 degrees off azimuth
sea = W.Sea(n=256, dx=8.0, wind_ms=12.0, direction_deg=30.0, seed=2)
print(f"Hs {sea.hs:.1f} m, peak wavelength {sea.peak_wavelength():.0f} m, "
      f"radial orbital speed {W.radial_velocity_spread(sea):.2f} m/s rms")

# %% Its SAR image from an aircraft and from a satellite
fig, ax = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
ax[0].imshow(sea.elevation().T, origin="lower", cmap="RdBu_r")
ax[0].set_title("sea surface")
for a, beta in zip(ax[1:], (30.0, 115.0)):
    img = W.sar_image(sea, beta, resolution_m=16.0, looks=4, rng=1)
    a.imshow(img.T, origin="lower", cmap="gray")
    a.set_title(f"R/V {beta:.0f} s: cutoff scale {W.cutoff_xi(sea, beta):.0f} m")

# %% Which way are the waves going? Two looks 0.3 s apart
cross = W.look_cross_spectrum(sea, 30.0, 0.3, looks=1, seed=3, resolution_m=16.0)
print(f"direction from the look cross spectrum: {W.direction_from_cross(sea, cross):.0f} deg (true 30)")

# %% The worked scenes from docs/sar.md
for run in (demos.run_waves_bunching, demos.run_waves_cutoff, demos.run_waves_direction):
    lines, figs, data = run()
    print("\n".join(lines))
