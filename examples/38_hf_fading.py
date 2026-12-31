# -*- coding: utf-8 -*-
"""HF fading channels: the Watterson model of ITU-R F.1487, and what it does to the signal identifier.

Spyder: Ctrl+Enter runs the cell under the cursor; each plot opens in the Plots pane. Run the cells in order.
"""

# %% The presets: two paths, a delay apart, each fading with a Gaussian Doppler spectrum
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox.hf import fading as F

for name in ("good", "moderate", "poor", "flutter", "mid-disturbed"):
    d, s = F.CHANNELS[name]
    print(f"{name:14s} delay {d * 1e3:4.1f} ms, spread {s:5.1f} Hz: notches every {1 / d:5.0f} Hz")

# %% One path's tap: Rayleigh in amplitude, with the spectrum's width set by the spread
g = F.tap(int(120 * 200), 200.0, 1.0, rng=1)
plt.plot(np.arange(len(g)) / 200, 20 * np.log10(np.abs(g)))
plt.ylim(-30, 10)
plt.xlabel("time, s")
plt.ylabel("|tap|, dB")
plt.show()

# %% A signal through the poor channel (2 ms, 1 Hz)
from ew_toolbox.modclass import identify as I
from ew_toolbox.modclass import signals as S

x, fs, truth = S.make("QPSK", 20, np.random.default_rng(2), channel="poor")
print(I.identify(x, fs).summary())

# %% The channel's response over time: notches 500 Hz apart, moving
t, f, H = F.response(8000.0, "poor", seconds=20.0, rng=3)
plt.imshow(H.T, origin="lower", aspect="auto", extent=[t[0], t[-1], f[0], f[-1]], vmin=-25, vmax=5)
plt.xlabel("time, s")
plt.ylabel("Hz")
plt.show()

# %% The figure, and a short recognition table (a few minutes; pass curves=False to skip it)
lines, figs, _ = F.run(trials=4)
print("\n".join(lines))
plt.show()
