# -*- coding: utf-8 -*-
"""LPI radar interception: FMCW and polyphase codes in noise, and who sees whom first.

Spyder: Ctrl+Enter runs the cell under the cursor. Try lower SNRs, or fewer repeats of the code.
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox import lpi
from ew_toolbox.lpi import demos

fs = 100e6

# %% An FMCW sweep at 0 dB, and its pseudo-Wigner-Ville distribution
x = lpi.awgn(lpi.fmcw(fs, 20e6, 20e-6, periods=3), snr_db=0.0)
t, f, p = lpi.pwvd(x[:6000], fs, window=255, step=8)
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
ax.pcolormesh(t * 1e6, f / 1e6, 10 * np.log10(p / p.max() + 1e-6), vmin=-25, vmax=0, cmap="magma", shading="auto")
ax.set_ylim(-20, 20)
ax.set_xlabel("time (us)")
ax.set_ylabel("frequency (MHz)")
print(lpi.estimate_fmcw(x, fs))

# %% A P4 code: chip rate and length from the cycle lines
x = lpi.awgn(lpi.phase_code(lpi.p4_phases(100), fs, chip_s=0.2e-6, repeats=24, f0_hz=3e6), snr_db=-5.0)
print(lpi.estimate_code(x, fs))

# %% The worked scenes from docs/lpi.md
lines, figs, data = demos.run_intercept(snr_db=0.0)
print("\n".join(lines))
lines, _, budget = demos.run_budget()
print("\n".join(lines))
