# -*- coding: utf-8 -*-
"""Pulse deinterleaving: build an interleaved pulse stream, sort it, score the result.

Spyder: Ctrl+Enter runs the cell under the cursor. ``pdws`` and ``result`` are worth opening in the
Variable Explorer.
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox.deinterleave import DeinterleaveConfig, Emitter, Receiver, Scenario, deinterleave, score

# %% Three emitters: constant, staggered and jittered PRI
sc = Scenario(
    emitters=[
        Emitter("A", "constant", [313e-6], 9.0e9, 1e-6),
        Emitter("B", "stagger", [410e-6, 470e-6, 530e-6], 5.6e9, 1e-6),
        Emitter("C", "jitter", [829e-6], 11.7e9, 14e-6, jitter_frac=0.05),
    ],
    receiver=Receiver(miss_prob=0.05, spurious_rate_hz=1000),
    duration_s=0.2, seed=1,
)
pdws = sc.generate()
print(f"{len(pdws.toa)} pulses, {np.sum(pdws.label < 0)} of them spurious")

# %% Sort with SDIF and score against the truth
result = deinterleave(pdws, "sdif", DeinterleaveConfig(presort=True))
print(score(sc, pdws.label, result))

# %% Time of arrival against frequency, coloured by the sorted label
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
ax.scatter(pdws.toa * 1e3, pdws.freq / 1e9, c=result.labels, s=4, cmap="tab10")
ax.set_xlabel("time of arrival (ms)")
ax.set_ylabel("frequency (GHz)")
ax.set_title("Pulses coloured by the deinterleaver's label (-1: not assigned)")

# %% Try the other methods on the same pulses
from ew_toolbox.deinterleave import METHODS  # noqa: E402

for method in METHODS:
    print(method, score(sc, pdws.label, deinterleave(pdws, method, DeinterleaveConfig(presort=True))))
