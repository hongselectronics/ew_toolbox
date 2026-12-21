# -*- coding: utf-8 -*-
"""Naming an intercepted signal's constellation from its fourth-order cumulants.

Spyder: Ctrl+Enter runs the cell under the cursor. Change the SNR, the record length or the carrier offset.
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox import modclass
from ew_toolbox.modclass import demos

# %% A 16-QAM burst at 10 dB with an unknown carrier phase
x = modclass.symbols("16QAM", 1024, snr_db=10.0, rng=1)
c = modclass.cumulants(x, noise_power=0.1)
print(f"|C40| {abs(c['c40']):.3f}, C42 {c['c42']:.3f} -> {modclass.classify(x, 0.1)}")
fig, ax = plt.subplots(figsize=(4.5, 4.5), layout="constrained")
ax.plot(x.real, x.imag, ".", ms=2)
ax.set_aspect("equal")

# %% The same with a residual carrier offset, before and after removing it
xo = modclass.symbols("QPSK", 2048, snr_db=15.0, freq_offset=0.0123, rng=2)
y, f = modclass.derotate(xo)
print(f"offset found {f:.5f} cycles a symbol; as is: {modclass.classify(xo, 10 ** -1.5)}, "
      f"corrected: {modclass.classify(y, 10 ** -1.5)}")

# %% A confusion matrix at 5 dB
conf = modclass.confusion(5.0, 1024, trials=100, rng=3)
print(np.round(conf * 100).astype(int))

# %% The worked scene from docs/modclass.md
lines, figs, data = demos.run_classify()
print("\n".join(lines))
