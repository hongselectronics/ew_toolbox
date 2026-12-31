# -*- coding: utf-8 -*-
"""Naming the HF mode from public standards: proved, probable or unknown.

Spyder: Ctrl+Enter runs the cell under the cursor; each plot opens in the Plots pane. Run the cells in order.
"""

# %% The library: 19 modes, each with its source and its proof test
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox.modclass import modes as M

for m in M.LIBRARY:
    print(f"{m.name:36s} {m.proof or '(no test)':14s} {m.source}")

# %% A NAVTEX-style SITOR-B broadcast, named and proved by its character code
x, fs, _ = M.make("sitor-b", 15, np.random.default_rng(1))
print(M.name(x, fs).summary())

# %% STANAG 4285 and MIL-STD-188-110 look alike; their frames tell them apart
for key in ("stanag-4285", "mil-110"):
    x, fs, _ = M.make(key, 10, np.random.default_rng(2))
    print(M.name(x, fs).summary().splitlines()[:2])

# %% FT8 at 3 dB in its 50 Hz: the Costas arrays
x, fs, _ = M.make("ft8", 3, np.random.default_rng(3))
print(M.name(x, fs).summary().splitlines()[:2])

# %% Through a fading channel: the namer would rather say unknown than guess
x, fs, _ = M.make("sitor-b", 20, np.random.default_rng(4), channel="poor")
print(M.name(x, fs).summary())

# %% Every mode once, and the figure
lines, figs, _ = M.run()
print("\n".join(lines[:1]))
plt.show()
