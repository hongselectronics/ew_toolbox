# -*- coding: utf-8 -*-
"""Ships in sea clutter: K-distributed sea, CFAR false alarms, a generalized-gamma fit, and the double threshold.

Spyder: Ctrl+Enter runs the cell under the cursor. Make the sea spikier (smaller shape) or the ship weaker.
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox import cfar
from ew_toolbox.cfar import demos

# %% A spiky sea, and a cell-averaging CFAR run along it
rng = np.random.default_rng(1)
x = cfar.k_clutter(shape=0.5, size=20_000, rng=rng)
hits, thr = cfar.ca_cfar(x, guard=2, train=16, pfa=1e-4)
fig, ax = plt.subplots(figsize=(9, 3.5), layout="constrained")
ax.semilogy(x[:2000], lw=0.5, label="clutter power")
ax.semilogy(thr[:2000], lw=1, label="CA-CFAR threshold")
ax.axhline(cfar.k_threshold(1e-4, 0.5), color="k", ls="--", lw=0.8, label="K-law threshold")
ax.legend(fontsize=8)
print(f"CA-CFAR false alarms {hits.mean():.1e} for a design of 1e-4")

# %% Fit a generalized gamma to amplitudes and read its threshold
g = cfar.ggd_fit(np.sqrt(x))
print(g, "threshold for 1e-4:", round(g.threshold(1e-4), 2))

# %% A weak ship along 64 pulses of one range cell, among 200 clutter-only cells
L, K = 64, 200
amps = cfar.GGD(2.0, 1.0, 1.0).sample((L, K), rng) * np.exp(2j * np.pi * rng.uniform(size=(L, K)))
amps[:, 100] += 1.6                                  # about 4 dB per pulse over the clutter
hits, det = cfar.edt_detect(np.abs(amps), pfa=1e-4, pfa1=0.2)
print("range cells declared:", np.where(hits)[0])

# %% The worked scenes from docs/cfar.md
for run in (demos.run_clutter, demos.run_edt):
    lines, figs, data = run()
    print("\n".join(lines))
