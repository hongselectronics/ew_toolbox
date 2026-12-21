# -*- coding: utf-8 -*-
"""DRFM spurs and interrupted-sampling repeater jamming against a linear-FM radar.

Spyder: Ctrl+Enter runs the cell under the cursor. Change the repeater's period and slice and run again.
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox import drfm
from ew_toolbox.drfm import demos

# %% Spurs of a phase DRFM: the k-th harmonic 20 log10|k| down
for bits in (2, 3, 4):
    worst = list(drfm.phase_spurs_dbc(bits).items())[0]
    print(f"{bits} bits: worst spur at harmonic {worst[0]:+d}, {worst[1]:.1f} dBc")
lines, figs, spurs = demos.run_spurs()
print("\n".join(lines))

# %% A radar's chirp and what an interrupted-sampling repeater sends back
chirp = drfm.Chirp(bandwidth_hz=10e6, width_s=50e-6, fs_hz=40e6)
pulse = chirp.samples()
jam = drfm.isrj(pulse, chirp.fs_hz, period_s=5e-6, width_s=1e-6)
t_us = np.arange(chirp.n) / chirp.fs_hz * 1e6
fig, ax = plt.subplots(figsize=(9, 3), layout="constrained")
ax.plot(t_us, pulse.real, lw=0.6, label="radar pulse")
ax.plot(t_us, jam.real, lw=0.8, label="repeater: each 1 us slice sent back 1 us later")
ax.set_xlim(0, 15)
ax.set_xlabel("time (us)")
ax.legend(fontsize=8)

# %% The radar's matched filter turns it into a row of false targets
for t in drfm.false_targets(chirp, 5e-6, 1e-6):
    print(f"order {t['order']:+d}: {t['range_m']:+6.0f} m, {t['db']:6.1f} dB re a full repeat")

# %% The worked scene: jamming 20 dB over the echo, then the slices blanked
lines, figs, isrj = demos.run_isrj(js_db=20.0)
print("\n".join(lines))
