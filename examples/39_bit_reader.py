# -*- coding: utf-8 -*-
"""Reading bits from an unknown signal: symbol rate, bits, frame length and the character code, found blind.

Spyder: Ctrl+Enter runs the cell under the cursor; each plot opens in the Plots pane. Run the cells in order.
"""

# %% A SITOR signal nobody has named: read it with only the box given
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox.modclass import bits as B

x, fs, truth = B.make("sitor", "CQ CQ DE TEST STATION ", repeats=4, snr_db=15, rng=1)
r = B.read(x, fs)
print(r.summary())

# %% Every code it tried, best first
for d in r.decodes[:6]:
    print(f"{d.valid:5.0%} valid, English {d.english:4.0%}  {d.code}")

# %% The same signal on the other sideband: the tones swap and the reader says so
print(B.read(np.conj(x), fs).summary().splitlines()[2])

# %% RTTY: the rate line shows 90.9 Bd, the run lengths halve it to 45.45
x, fs, _ = B.make("rtty", repeats=2, snr_db=15, rng=2)
print(B.read(x, fs).summary())

# %% Text strings from a mixed stream
print(B.strings("\ufffd\ufffdHELLO WORLD\ufffdab\ufffdCQ CQ DE"))

# %% The five test signals and the figure
lines, figs, _ = B.run()
print("\n".join(lines))
plt.show()
