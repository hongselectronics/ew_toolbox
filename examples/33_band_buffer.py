# -*- coding: utf-8 -*-
"""Keep the last minute of the whole band, box every signal on its waterfall, and name each, even after it ended.

Spyder: Ctrl+Enter runs the cell under the cursor; each plot opens in the Plots pane. Run the cells in order.
"""

# %% A simulated minute of 96 kHz of band, fed into the buffer block by block as a receiver would deliver it
import matplotlib.pyplot as plt

from ew_toolbox.search import retro as R

x, bursts = R.demo_band(60.0, 96000.0, seed=1)
buf = R.BandBuffer(96000.0, seconds=60.0)
step = 9600
buf.feed(x[i:i + step] for i in range(0, len(x), step))
print(f"holding {buf.oldest_s:.1f} to {buf.now_s:.1f} s, {buf.data.nbytes / 1e6:.0f} MB")

# %% Find every signal and name it
boxes = R.auto_boxes(buf)
for b in boxes:
    R.identify_box(buf, b, others=boxes)
    print(f"{b.t0:5.1f}-{b.t1:5.1f} s  {b.f_lo / 1e3:+6.1f} to {b.f_hi / 1e3:+6.1f} kHz  {b.label} {b.confidence:.0%}")

# %% A box drawn now round a burst that ended long ago
late = R.Box(6.0, 9.0, -31000, -28000)
print(R.identify_box(buf, late, pad=0.0).summary())

# %% The minute's waterfall with every box
R.figure(buf, boxes, late, buf.now_s)
plt.show()
