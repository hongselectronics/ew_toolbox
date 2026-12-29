# -*- coding: utf-8 -*-
"""An airborne pulse-Doppler radar from its own side: blind zones of a PRF set, the folded ground clutter,
detection over the ground, one simulated dwell with ambiguity resolution, and the pulse train as ESM hears it.

Spyder: Ctrl+Enter runs the cell under the cursor; each plot opens in the Plots pane. Run the cells in order.
Change the radar in the first cell and run the rest again.
"""

# %% The radar and its PRFs
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox.deinterleave.analysis import classify_pri
from ew_toolbox.pdradar import core as P
from ew_toolbox.pdradar import sim as S

radar, prfs, m = P.preset("medium")          # or "low", "high"
radar = radar.but(speed_ms=250, alt_m=6000, look_az_deg=0, look_el_deg=-4)
for p in prfs:
    print(f"{p / 1e3:6.2f} kHz  {P.prf_class(radar, p):6s}  range folds every {float(P.unambiguous_range(p)) / 1e3:5.1f} km,"
          f" speed every {float(P.blind_speed(radar, p)):6.1f} m/s")

# %% Blind zones: how many PRFs see each range and closing speed
R = np.linspace(2e3, 150e3, 300)
V = np.linspace(-400, 1000, 281)
vis = P.visibility(radar, prfs, R, V)
plt.imshow(vis.T, origin="lower", aspect="auto", extent=[R[0] / 1e3, R[-1] / 1e3, V[0], V[-1]], cmap="cividis")
plt.colorbar(label="PRFs that see it")
plt.xlabel("range (km)")
plt.ylabel("closing speed (m/s)")
plt.title(f"seen by {m} or more: {100 * (vis >= m).mean():.1f} %")
plt.show()

# %% Ground clutter folded into the first PRF
fm = P.clutter_map(radar, prfs[0])
plt.imshow(10 * np.log10(np.maximum(fm.cnr, 1e-3)), origin="lower", aspect="auto", cmap="magma", vmin=-10,
           extent=[0, fm.prf / 1e3, 0, fm.cnr.shape[0] * fm.gate_m / 1e3])
plt.colorbar(label="clutter-to-noise (dB)")
plt.xlabel("Doppler (kHz, folded)")
plt.ylabel("range (km, folded)")
plt.show()

# %% Detection over the ground, 5 m2, 3 of 8
det = P.detection(radar, prfs, R, V, rcs_m2=5.0, m=m)
plt.imshow(det.pd.T, origin="lower", aspect="auto", extent=[R[0] / 1e3, R[-1] / 1e3, V[0], V[-1]], vmin=0, vmax=1)
plt.colorbar(label="probability of detection")
plt.xlabel("range (km)")
plt.ylabel("closing speed (m/s)")
plt.show()

# %% One dwell: detect in each PRF, resolve across them
targets = [S.Target(35e3, 600, 5), S.Target(22e3, 120, 3), S.Target(48e3, -150, 10)]
res = S.run(radar, prfs, targets, m, seed=0)
print("\n".join(res.lines()))

# %% The pulse train, as an ESM receiver would classify it
pdws = S.pulse_train(radar, prfs, dwells=2)
print(classify_pri(pdws.toa, toa_noise_s=10e-9).describe())
