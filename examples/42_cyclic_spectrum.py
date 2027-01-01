# -*- coding: utf-8 -*-
"""The cyclic spectrum: spectral coherence by the FFT accumulation method, and the check it lets the identifier make.

Spyder: Ctrl+Enter runs the cell under the cursor; each plot opens in the Plots pane. Run the cells in order.
"""

# %% BPSK: features at the symbol rate (non-conjugate), and at twice the carrier and a symbol rate either side
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox.modclass import cyclo as C
from ew_toolbox.modclass import identify as I
from ew_toolbox.modclass import signals as S

x, fs, truth = S.make("BPSK", 20, np.random.default_rng(3))
print(truth)
print(C.features(x, fs).summary())
C.figure(x, fs, "BPSK, 1200 Bd", alpha_max_hz=3000, f_max_hz=1500)

# %% QPSK: the symbol rate, and a flat conjugate plane (its constellation is circular)
x, fs, _ = S.make("QPSK", 20, np.random.default_rng(3))
print(C.features(x, fs).summary())
C.figure(x, fs, "QPSK, 1200 Bd", alpha_max_hz=3000, f_max_hz=1500)

# %% Through the poor HF channel: the features survive where the power-of-the-signal lines smear
for cls in ("BPSK", "QPSK", "MSK", "2FSK", "4FSK"):
    x, fs, _ = S.make(cls, 20, np.random.default_rng(4), channel="poor")
    f = C.features(x, fs)
    print(f"{cls:5s} conjugate {f.conj_snr:.1f}x, sides {f.conj_sides:.1f}x")

# %% The identifier's cyclic check: a faded 4FSK no longer comes out as 8PSK
x, fs, _ = S.make("4FSK", 20, np.random.default_rng([7, 0]), channel="poor")
print("without:", I.identify(x, fs, cyclic=False).summary())
print("with:   ", I.identify(x, fs).summary())

# %% The whole demo, as the command prints it
lines, figs, _ = C.run(plots=False)
print("\n".join(lines))
plt.show()
