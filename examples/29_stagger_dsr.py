# -*- coding: utf-8 -*-
"""Separate staggered emitters that share frequency and pulse width by their frames, from times of arrival alone.

Spyder: Ctrl+Enter runs the cell under the cursor; each plot opens in the Plots pane. Run the cells in order.
"""

# %% Three staggered emitters, interleaved, with misses and false pulses
import matplotlib.pyplot as plt

from ew_toolbox.deinterleave import sparse as S

scene = S.staggered_scene(n_emitters=3, miss=0.1, spurious=0.1, seed=1)
for f, p in zip(scene.frames_s, scene.patterns_s):
    print(f"true frame {f * 1e6:7.2f} us, cycle", [round(v * 1e6, 2) for v in p])

# %% Separate them
res = S.deinterleave_dsr(scene.toa, S.DSRConfig(frame_min_s=100e-6, frame_max_s=1e-3))
for f, p in zip(res.frames_s, res.patterns_s):
    print(f"found frame {f * 1e6:7.2f} us, cycle", [round(v * 1e6, 2) for v in p])
print(S.score_labels(scene.labels, res.labels))

# %% The picture: autocovariance fit, coefficients, each emitter folded on its frame
S.figure(scene, res)
plt.show()

# %% Against the histogram methods (a few scenes; slower)
print(S.compare(n_emitters=3, miss=0.1, spurious=0.1, trials=3))
