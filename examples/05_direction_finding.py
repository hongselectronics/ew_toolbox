# -*- coding: utf-8 -*-
"""Direction finding: a KrakenSDR-style circle, MUSIC against the bound, Watson-Watt, a fix from a car.

Spyder: Ctrl+Enter runs the cell under the cursor. Change ``f`` or the sources and run a cell again.
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox import df
from ew_toolbox.df import demos

f = 446e6

# %% A five-element circle, neighbours half a wavelength apart
array = df.uca(5, df.uca_radius_for(f))
print(array.name, f"- aperture {array.aperture_m():.2f} m, worst lookalike bearing {array.worst_ambiguity(f):.2f}")

# %% Two transmitters 20 degrees apart: three spectra
x = df.snapshots(array, f, [df.Source(95, 10), df.Source(115, 4)], 1024)
az = np.radians(np.arange(0, 360, 0.25))
r = df.covariance(x)
print("arrivals counted by MDL:", df.count_sources(r, x.shape[1]))
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
for name, s in (("Bartlett", df.bartlett(r, array, f, az)), ("Capon", df.capon(r, array, f, az)),
                ("MUSIC", df.music(r, array, f, az, 2))):
    ax.plot(np.degrees(az), 10 * np.log10(s / s.max()), label=name)
ax.set_xlim(40, 170)
ax.set_ylim(-35, 2)
ax.set_xlabel("bearing (deg from north)")
ax.set_ylabel("dB re peak")
ax.legend()
ax.grid(alpha=0.3)

# %% Bearings, and how good they can be
bearings, _, _ = df.bearing(x, array, f, "music", sources=2)
print("MUSIC bearings:", np.round(np.degrees(bearings), 2))
print(f"Cramer-Rao bound for one source at 10 dB and 1024 samples: {np.degrees(df.crb_rad(array, f, np.radians(95), 10, 1024)):.3f} deg")

# %% Uncalibrated channels, and a calibration on a beacon at a known bearing
gains = df.random_gains(5, 1.0, 40.0, seed=3)
beacon = df.snapshots(array, f, [df.Source(0.0, 20.0)], 2048, gains=gains, seed=1)
target = df.snapshots(array, f, [df.Source(240.0, 10.0)], 1024, gains=gains, seed=2)
cal = df.calibrate(beacon, array, f, 0.0)
print("uncalibrated:", np.degrees(df.bearing(target, array, f)[0]),
      "calibrated:", np.degrees(df.bearing(df.apply_calibration(target, cal), array, f)[0]))

# %% Watson-Watt on an Adcock, and its octantal error
lam = df.C / f
adcock = df.adcock(0.15 * lam)
y = df.snapshots(adcock, f, [df.Source(22.5, 30)], 4096)
print(f"Watson-Watt at 22.5 deg: {np.degrees(df.watson_watt(y)):.2f} deg "
      f"(octantal error {np.degrees(df.octantal_error_rad(np.radians(22.5), 0.15)):.2f} deg)")

# %% The worked scenes from docs/df.md: each returns (lines, figures, data)
for run in (demos.run_accuracy, demos.run_multipath, demos.run_fix):
    lines, figs, data = run()
    print("\n".join(lines))
