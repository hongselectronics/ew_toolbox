# -*- coding: utf-8 -*-
"""Satellite links: a link budget with rain, an uplink jammer, and finding the jammer through two satellites.

Spyder: Ctrl+Enter runs the cell under the cursor.
"""

# %% Imports
import numpy as np

from ew_toolbox import satcom
from ew_toolbox.satcom import demos

# %% Building blocks: dish gain and beamwidth, free-space loss to GEO
for dish in (0.6, 1.2, 2.4):
    print(f"{dish:3.1f} m dish at 14 GHz: {satcom.dish_gain_dbi(dish, 14e9):.1f} dBi, "
          f"beamwidth {satcom.dish_beamwidth_deg(dish, 14e9):.2f} deg")
print(f"free-space loss over 38 000 km at 14 GHz: {satcom.fspl_db(38_000e3, 14e9):.1f} dB")

# %% Rain: attenuation exceeded for a given share of the year (ITU-R P.618-13)
# 12 GHz at 30 deg elevation, latitude 40 deg, a rain rate of 40 mm/h exceeded 0.01 % of the year.
for p in (1.0, 0.1, 0.01):
    a = float(satcom.rain_attenuation_db(12.0, 30.0, 40.0, 40.0, p))
    print(f"exceeded {p:g} % of the year: {a:.1f} dB")

# %% The full link and a jammer on the uplink
lines, figs, link = demos.run_link()
print("\n".join(lines))

# %% Finding the jammer from the TDOA and FDOA between two satellites
lines, figs, found = demos.run_locate()
print("\n".join(lines))
print("fix ellipse (m, m, deg):", np.round(found["fix"].summary(), 0))
