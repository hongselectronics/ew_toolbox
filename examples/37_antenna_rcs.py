# -*- coding: utf-8 -*-
"""Radar cross section of antennas: one antenna and its load, a phased array's echo, checkerboard cancellation.

Spyder: Ctrl+Enter runs the cell under the cursor; each plot opens in the Plots pane. Run the cells in order.
"""

# %% One patch at 10 GHz: what the load on its port does to the echo
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox.array import rcs as R

lam = R.C / 10e9
sa = R.antenna_mode_rcs(7.0, lam)                      # antenna mode alone, fully reflecting load
print(f"antenna mode G^2 lambda^2 / (4 pi): {R.dbsm(sa):.1f} dBsm")
for name, z in (("matched", 50.0), ("short", 0.0), ("open", np.inf)):
    print(f"{name:8s} {R.dbsm(R.load_rcs(R.reflection(z), 0.6 * sa, 150.0, 7.0, lam)):.1f} dBsm")

# %% A 32 by 32 array steered to 30 degrees: the plate, the reflection term and the phased term
th = np.linspace(-89.9, 89.9, 3597)
r = R.array_rcs(th, scan_deg=30.0)
for key in ("structural", "reflection", "phased", "total"):
    plt.plot(th, R.dbsm(r[key]), lw=0.9, label=key)
plt.ylim(-40, 32)
plt.xlabel("radar angle from the normal, deg")
plt.ylabel("dBsm")
plt.legend()
plt.show()

# %% Where the echo's Bragg lobes are, for any spacing and scan
for d in (0.5, 0.6, 0.8):
    print(f"d = {d} wl, beam at 30 deg: phased-term peaks at {[round(a, 1) for a in R.bragg_angles(d, 30.0)]} deg")

# %% Checkerboards: the phase window, and two AMCs against one AMC and metal
print(f"10 dB needs 180 +- {R.phase_window_deg(10.0):.1f} deg")
f = np.linspace(3e9, 20e9, 1701)
print("AMC pair 10 dB band:", [round(x / 1e9, 2) for x in R.checkerboard_band(f, 7e9, 13e9, 0.5)["widest"]], "GHz")

# %% How far away a generic X-band radar detects 1 square metre, and the array face-on and tilted
print(f"1 m^2: {R.radar_range_m(1.0) / 1e3:.1f} km")
for name, kw in (("face-on", {}), ("tilted 20 deg", {"tilt_deg": 20.0})):
    sigma = R.array_rcs(np.array([0.0]), **kw)["total"][0]
    print(f"{name:14s} {R.dbsm(sigma):6.1f} dBsm -> {R.radar_range_m(sigma) / 1e3:6.1f} km")

# %% All four figures
for run in (R.run_load, R.run_array, R.run_checkerboard, R.run_range):
    lines, figs, _ = run()
    print("\n".join(lines), "\n")
plt.show()
