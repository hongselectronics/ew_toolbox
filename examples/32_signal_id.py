# -*- coding: utf-8 -*-
"""Name a signal's modulation among fifteen classes, with its measurements and the evidence, or say Unknown.

Spyder: Ctrl+Enter runs the cell under the cursor; each plot opens in the Plots pane. Run the cells in order.
"""

# %% One test signal of each class at 10 dB in its occupied bandwidth
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox.modclass import identify as I
from ew_toolbox.modclass import signals as S

rng = np.random.default_rng(1)
for cls in S.CLASSES:
    x, fs, truth = S.make(cls, 10.0, rng)
    r = I.identify(x, fs)
    print(f"{cls:12s} -> {r.summary()}")

# %% One signal's evidence: band, lines in powers of the signal, frequency levels, spectrogram
x, fs, truth = S.make("4FSK", 10.0, rng)
r = I.identify(x, fs)
print(r.summary())
I.figure_evidence(x, fs, r, truth["class"])
plt.show()

# %% Your own box: Gaussian-shaped 4FSK (as DMR and P25 use) and RTTY, by hand
x, fs, _ = S.cpfsk(4, baud=4800, spacing=0.75, bt=0.5, rng=rng)
print("4FSK, BT 0.5:", I.identify(S.add_noise(x, fs, 20, rng), fs).summary())
x, fs, _ = S.cpfsk(2, baud=45.45, spacing=170 / 45.45, seconds=6, rng=rng)
print("RTTY:", I.identify(S.add_noise(x, fs, 15, rng), fs).summary())

# %% Recognition curves for a few classes (a minute or so; the docs have all fifteen)
cv = I.curves(snrs=(0, 3, 5, 7, 10, 15), trials=10, classes=("BPSK", "8PSK", "2FSK", "CW", "AM"))
I.figure_curves(cv, 10)
plt.show()
