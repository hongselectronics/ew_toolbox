# -*- coding: utf-8 -*-
"""Synthetic aperture radar: focus a point by backprojection, then ships at sea.

Spyder: Ctrl+Enter runs the cell under the cursor. The ships-at-sea cells take 10 to 30 s each.
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox import sar
from ew_toolbox.sar import demos, maritime

# %% How much aperture for 5 m along the track, from orbit at C band
lam, slant = 0.0555, 768e3
aperture = sar.aperture_for(lam, slant, 5.0)
print(f"aperture for 5 m: {aperture / 1e3:.1f} km; range resolution at 50 MHz: {sar.range_resolution(50e6):.1f} m")

# %% Echoes of one reflector, and the image formed from them
x = np.linspace(-aperture / 2, aperture / 2, 224)
track = np.c_[x, np.zeros_like(x), np.full_like(x, 600e3)]
echoes = sar.echoes([[0, 480e3, 0]], [1.0], track, lam, bandwidth_hz=50e6)
grid = np.arange(-100, 100, 2.0)
image = sar.backproject(echoes, grid, 480e3 + grid)
fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
ax.imshow(20 * np.log10(np.abs(image) / np.abs(image).max() + 1e-6), extent=[grid[0], grid[-1], grid[0], grid[-1]],
          origin="lower", cmap="gray", vmin=-40, vmax=0)
ax.set_xlabel("along track (m)")
ax.set_ylabel("ground range (m)")
ax.set_title("One reflector, focused")

# %% Along-track interferometry: a moving ship put back on its wake
lines, figs, ati = demos.run_ati()
print("\n".join(lines))

# %% Azimuth ghosts, told from the ship by their drift between looks
lines, figs, ghosts = demos.run_ghosts()
print("\n".join(lines))

# %% A smeared ship refocused by searching for the sharpest image
lines, figs, refocus = demos.run_refocus()
print("\n".join(lines))

# %% Working with the pieces: the pass geometry
p = maritime.Pass()
print(f"slant range {p.slant_m / 1e3:.0f} km, PRF {p.prf_hz:.0f} Hz, ghosts {p.ghost_offset_m() / 1e3:.2f} km away, "
      f"ATI blind speed with a 5 m baseline {p.blind_speed_ms(5.0):.0f} m/s")
