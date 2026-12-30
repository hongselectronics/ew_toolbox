# -*- coding: utf-8 -*-
"""What is a radar for? Infer its usage from its pulses: fuzzy membership, grey relational grades, evidence fusion.

Spyder: Ctrl+Enter runs the cell under the cursor; each plot opens in the Plots pane. Run the cells in order.
"""

# %% Six generic emitters and what the pulses say about each
import matplotlib.pyplot as plt

from ew_toolbox.esm import usage as U

results = []
for name, pdws in U.demo_emitters():
    inf = U.infer(pdws, toa_noise_s=20e-9)
    print(name)
    print("\n".join(inf.features.lines()))
    print("\n".join(inf.lines(3)))
    results.append((inf.best, name, inf))
U.figure(results)
plt.show()

# %% Your own emitter: features by hand (no pulses needed)
f = U.Features(rf_ghz=(9.38, 9.42), rf_mean_ghz=9.40, prf_khz=(1.0, 1.0), prf_typical_khz=[1.0],
               pw_us=(0.5, 0.5), pw_typical_us=[0.5], rf_mode="fixed", prf_mode="constant", pw_mode="fixed",
               scan="mechanical")
print("\n".join(U.infer(None, feats=f).lines(4)))

# %% How often it is right on emitters drawn from the library, against a plain lookup
print(U.accuracy(trials=300, spill=0.15))
