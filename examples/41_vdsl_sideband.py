# -*- coding: utf-8 -*-
"""VDSL2 leaking from telephone lines, and signals received on the other sideband.

Spyder: Ctrl+Enter runs the cell under the cursor; each plot opens in the Plots pane. Run the cells in order.
"""

# %% VDSL2 leakage in a 500 kHz box at 7.1 MHz: found by its DMT symbols' cyclic extension
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox.modclass import modes as M
from ew_toolbox.modclass import vdsl as V

x, fs, truth = V.make(7.1e6, rng=1)
r = V.check(x, fs, 7.1e6)
print(r["detail"])
for band, (on, off) in r["bands"].items():
    print(f"  {band}: {on} tones on, {off} off")
print("  notched:", [f"{lo / 1e6:g}-{hi / 1e6:g} MHz" for lo, hi in r["notched_bands"]])

# %% The same check on white noise: no cyclic extension
rng = np.random.default_rng(2)
z = rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x))
print(V.check(z, fs)["detail"])

# %% Each tone on or off, and the 40 m notch
V.figure(x, fs, r)

# %% FT8 received on the other sideband: its Costas arrays run backwards
y, fsy, _ = M.make("ft8", 15, np.random.default_rng(3))
s = V.sideband(np.conj(y), fsy)
print(s["verdict"])
print(M.name(np.conj(y), fsy).summary().splitlines()[0])

# %% SITOR-B mirrored: its tones swap, and its code reads either way
y, fsy, _ = M.make("sitor-b", 15, np.random.default_rng(4))
print(V.sideband(np.conj(y), fsy)["verdict"])
plt.show()
