# -*- coding: utf-8 -*-
"""Phased arrays: tapers, grating lobes, squint, errors, phase-shifter bits, and adaptive nulls on jammers.

Spyder: Ctrl+Enter runs the cell under the cursor. Move the jammers, change their power, or the snapshots.
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox import array as A
from ew_toolbox.array import demos

# %% A 32-element line and its pattern with three tapers
pos = A.positions_linear(32)
th = np.radians(np.linspace(-90, 90, 3601))
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
for name, w in (("uniform", np.ones(32)), ("Taylor 30 dB", A.taylor(32, 30)), ("Chebyshev 30 dB", A.chebyshev(32, 30))):
    ax.plot(np.degrees(th), A.db(A.pattern(w, pos, th)), lw=1, label=f"{name}: {A.peak_sidelobe_db(w, pos):.1f} dB")
ax.set_ylim(-60, 2)
ax.set_xlabel("angle off broadside (deg)")
ax.legend(fontsize=8)

# %% Two jammers in the sidelobes, and the adaptive weights that null them
n = 16
pos = A.positions_linear(n)
v = A.steering(pos, 0.0)
jammers = [(np.radians(-33), 40.0), (np.radians(21), 35.0)]
R = A.covariance(pos, jammers)
w = A.mvdr(R, v)
print(f"SINR conventional {10 * np.log10(A.sinr(v / n, v, R)):.1f} dB, adaptive {10 * np.log10(A.sinr(w, v, R)):.1f} dB")

# %% The same from 32 snapshots (sample-matrix inversion)
x = A.snapshots(pos, jammers, 2 * n, seed=1)
w_smi = A.mvdr(x @ x.conj().T / (2 * n), v)
print(f"from {2 * n} snapshots: {10 * np.log10(A.sinr(w_smi, v, R) / A.sinr(w, v, R)):.1f} dB of the optimum "
      f"(Reed-Mallett-Brennan expects {10 * np.log10(A.rmb_loss(n, 2 * n)):.1f} dB on average)")

# %% The worked scenes from docs/array.md
for run in (demos.run_patterns, demos.run_errors, demos.run_adaptive):
    lines, figs, data = run()
    print("\n".join(lines))
