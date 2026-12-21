# -*- coding: utf-8 -*-
"""Air-to-ground and UAV links: line of sight over buildings, the best altitude, the sea, and a jammed control link.

Spyder: Ctrl+Enter runs the cell under the cursor. Try another area, budget, frequency or jammer power.
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox import a2g
from ew_toolbox.a2g import demos

# %% Line of sight over an urban area, and the sigmoid fitted to it
th, p = a2g.los_curve("urban")
a, b = a2g.fit_sigmoid("urban")
fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
ax.plot(th, p, lw=2, alpha=0.4, label="P.1410 geometry")
ax.plot(th, a2g.sigmoid(th, a, b), label=f"sigmoid a={a:.2f}, b={b:.3f}")
ax.set_xlabel("elevation (deg)")
ax.legend()

# %% The altitude that covers the most ground for a 110 dB budget at 2 GHz
for env in a2g.ENVIRONMENTS:
    h, r = a2g.optimal_altitude_m(110.0, 2e9, env)
    print(f"{env:16s} best altitude {h:6.0f} m covers {r / 1e3:.2f} km")

# %% An aircraft at 1.83 km to a coastal station 7.65 m up, over the sea at 5.7 GHz
d = np.linspace(45e3, 95e3, 1001)
loss = a2g.sea_loss_db(d, 1830.0, 7.65, 5.7e9, "V", wind_ms=2.1)
print(f"median loss {np.median(loss):.1f} dB; free space {np.median(a2g.fspl_db(d, 5.7e9)):.1f} dB")

# %% J/S at a UAV over suburban ground: control station at home, jammer 15 km east
link = a2g.ControlLink(env="suburban")
for h in (60.0, 300.0, 1500.0):
    print(f"UAV 3 km out at {h:5.0f} m: J/S {a2g.js_db(link, 3e3, 0.0, h):+.1f} dB (link needs below {-link.required_db:.0f})")

# %% The worked scenes from docs/a2g.md
for run in (demos.run_uav, demos.run_sea, demos.run_jam):
    lines, figs, data = run()
    print("\n".join(lines))
