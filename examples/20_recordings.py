# -*- coding: utf-8 -*-
"""Your own recordings: SigMF and raw IQ files, bearings from a multichannel capture, a modulation named blind.

Spyder: Ctrl+Enter runs the cell under the cursor. Replace the test files with your own captures: set PATH to a
.sigmf-meta, .cfile, .cs16, .cs8, .cu8 or IQ .wav file.
"""

# %% Imports
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox import df, recordings
from ew_toolbox.modclass import blind

HERE = Path.cwd()                                  # Spyder runs a script in its own folder by default

# %% Write two test recordings as SigMF (stand-ins for real captures)
x = blind._resample(blind.waveform("16QAM", 4000, 8, 0.35, esn0_db=15.0, rng=1), 5.3 / 8)
x = 0.25 * x * np.exp(2j * np.pi * 0.01 * np.arange(len(x)))
recordings.write_sigmf(HERE / "test_burst", x, 1e6, 446e6, "ci16_le", "16QAM test burst")

f = 446e6
arr = df.uca(5, df.uca_radius_for(f))
cap = 0.05 * df.snapshots(arr, f, [df.Source(95, 15), df.Source(140, 15)], 4000, seed=1)
recordings.write_sigmf(HERE / "test_kraken", cap, 1e6, f, "ci16_le", "five-channel DF test")

# %% Read one back and describe it
rec = recordings.read(HERE / "test_burst.sigmf-meta")
print(rec.describe())

# %% Name its modulation knowing only the sample rate
a = blind.analyse(rec.x[0])
print(f"symbol rate {a.symbol_rate * rec.sample_rate / 1e3:.2f} kBd, Es/N0 {a.esn0_db:.1f} dB -> {a.label}")
fig, ax = plt.subplots(figsize=(4.5, 4.5), layout="constrained")
s = a.symbols / np.sqrt(np.mean(np.abs(a.symbols) ** 2))
ax.plot(s.real, s.imag, ".", ms=2, alpha=0.5)
ax.set_aspect("equal")
ax.set_title(f"recovered symbols: {a.label}")

# %% Bearings from the five-channel capture
kr = recordings.read(HERE / "test_kraken.sigmf-meta")
bearings, _, _ = df.bearing(kr.x, arr, kr.center_freq, "music", sources=2)
print("MUSIC bearings:", np.round(np.sort(np.degrees(bearings)), 1))
