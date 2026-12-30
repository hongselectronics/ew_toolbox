# -*- coding: utf-8 -*-
"""Detect a linear-FM pulse with the fractional Fourier transform, see the peak loss between output samples, and
how keeping the transform's oversampled output wins most of it back.

Spyder: Ctrl+Enter runs the cell under the cursor; each plot opens in the Plots pane. Run the cells in order.
"""

# %% A chirp in noise and its FrFT at the matched order
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox.lpi import frft as F

N, FS = 1024, 1024e6                     # 1 us of a 1024 MHz receiver
rate = 40e12                             # 40 MHz per microsecond
rng = np.random.default_rng(0)
x = F.lfm(N, FS, rate, 150e6, amp=10 ** (-6 / 20))
x += (rng.standard_normal(N) + 1j * rng.standard_normal(N)) / np.sqrt(2)
a0 = F.matched_order(rate, N, FS)
plt.plot(np.abs(F.frft(x, a0, oversample=True)))
plt.title(f"order {a0:.4f}: the chirp is one spike")
plt.show()

# %% Peak loss against centre frequency
fc = np.linspace(100e6, 104e6, 800)
plt.plot(fc / 1e6, F.peak_loss(fc, 50e12, N, FS), label="N output samples")
plt.plot(fc / 1e6, F.peak_loss(fc, 50e12, N, FS, oversample=True), label="2N output samples")
plt.xlabel("centre frequency (MHz)")
plt.ylabel("peak / ideal")
plt.legend()
plt.show()

# %% Detection at the worst centre frequency, both ways
rates = tuple(r * 1e12 for r in range(-64, 65, 8))
worst = F.worst_centre(64e12, N, FS, oversample=False, near_hz=257e6)
for ov in (False, True):
    det = F.Detector(N, FS, rates, ov, pfa=1e-4)
    print("2N" if ov else "N ", F.pd_curve(det, [-16, -14, -12], trials=60, rate_hz_s=64e12, fc_hz=worst))
