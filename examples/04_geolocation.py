# -*- coding: utf-8 -*-
"""Emitter geolocation: TDOA and AOA fixes on a WGS-84 Earth, error ellipses, GDOP.

Spyder: Ctrl+Enter runs the cell under the cursor. ``fix`` has ``lla``, ``summary()`` and ``ellipse()``.
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox.geoloc import aoa_scene, locate, monte_carlo_coverage, tdoa_scene
from ew_toolbox.geoloc import plots as gp

rng = np.random.default_rng(0)

# %% TDOA: four ground receivers, 30 ns timing error each
sc = tdoa_scene(emitter_km=(9, 9), sigma_ns=30)
z = sc.problem.measure(sc.x_true, rng)
fix = locate(sc.problem, z, sc.frame)
major, minor, orient = fix.summary()
print(f"fix at {fix.lla[0]:.5f}, {fix.lla[1]:.5f}; 95 % ellipse {major:.0f} x {minor:.0f} m, major axis {orient:.0f} deg")
print(f"miss: {np.hypot(*fix.offset_en(sc.x_true)):.0f} m")
gp.plot_tdoa(sc, z, fix)

# %% Does the 95 % ellipse hold 95 % of the time?
inside, errors = monte_carlo_coverage(sc.problem, sc.x_true, sc.frame, trials=200, rng=rng)
print(f"truth inside the ellipse in {100 * inside:.0f} % of 200 trials")

# %% Geometry: how big the ellipse is for an emitter anywhere on the map
gp.plot_gdop(sc)

# %% AOA: three direction-finding sites with 2 degree bearings
sa = aoa_scene(emitter_km=(15, 12), sigma_deg=2.0)
za = sa.problem.measure(sa.x_true, rng)
fa = locate(sa.problem, za, sa.frame)
print(f"AOA fix {np.hypot(*fa.offset_en(sa.x_true)):.0f} m from the emitter; ellipse {fa.summary()[0]:.0f} x {fa.summary()[1]:.0f} m")
fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
gp.plot_aoa(sa, za, fa, ax=ax)
