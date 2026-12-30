# -*- coding: utf-8 -*-
"""Interrupted-sampling repeater jamming with shaped slices: a flat-top slice spreads the false targets wider and
more evenly than a square one, at a cost in strength.

Spyder: Ctrl+Enter runs the cell under the cursor; each plot opens in the Plots pane. Run the cells in order.
"""

# %% The comparison
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox.drfm import core as D
from ew_toolbox.drfm import demos

lines, figs, data = demos.run_isrj_windows(period_us=5.0, width_us=1.0, js_db=20.0)
print("\n".join(lines))
plt.show()

# %% Your own slice: try a longer one, or a different window
ch = D.Chirp()
for kind in ("rect", "flattop"):
    fts = D.false_targets(ch, 5e-6, 2e-6, orders=10, window=kind)
    print(kind, [f"{q['range_m']:+.0f} m {q['db']:+.1f} dB" for q in fts if q["db"] > -40][:8])

# %% The jammer's output itself
p = ch.samples()
jam = D.isrj(p, ch.fs_hz, 5e-6, 1e-6, window="flattop")
plt.plot(np.arange(len(jam)) / ch.fs_hz * 1e6, np.abs(jam))
plt.xlabel("time (us)")
plt.title("flat-top slices, each sent back one slice later")
plt.show()
