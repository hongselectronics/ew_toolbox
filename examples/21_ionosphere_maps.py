# -*- coding: utf-8 -*-
"""The ionosphere anywhere on Earth from IRI's F2 maps, and what it does to a satellite link.

foF2, hmF2 and MUF(3000) from the CCIR/URSI numerical maps (as IRI-2016 computes them), with IGRF-14 for the
magnetic dip; a profile to ray-trace; and delay, dispersion and Faraday rotation on a path to space.

Spyder: Ctrl+Enter runs the cell under the cursor; each plot opens in the Plots pane.
"""

# %% Imports
from datetime import datetime

from ew_toolbox.hf import ccir, transiono
from ew_toolbox.hf import plots as hfp
from ew_toolbox.hf.raytrace import muf

# The sunspot number is on IRI's scale: 0.7 times the number SILSO publishes today.
SSN = 70
WHEN = datetime(2026, 12, 21, 15, 0)      # UTC
DAYTON = (39.78, -84.08)

# %% The F2 peak over Dayton at one moment
p = ccir.peak(*DAYTON, WHEN, SSN)
print("\n".join(ccir.summary_lines(p)))

# %% A day at Dayton, and the profile at that moment
ccir.plot_place(*DAYTON, WHEN, SSN)

# %% The world at the same UT: the equatorial anomaly either side of the dip equator
ccir.plot_world(WHEN, SSN, mark=DAYTON)

# %% Ray-trace through the profile: the MUF of a 3000 km hop against the map's M(3000)F2
prof = p.table()
print(f"MUF(3000) from the map {p.muf3000:.1f} MHz, ray-traced through the profile {muf(prof, 3000.0):.1f} MHz")
hfp.plot_ray_fan(prof, 14.0, title="14 MHz over Dayton from the maps")

# %% A path from Dayton to London: the control point is the midpoint
mid = ccir.midpoint(*DAYTON, 51.5, -0.1)
pm = ccir.peak(*mid, WHEN, SSN)
print(f"midpoint {mid[0]:.1f}, {mid[1]:.1f}: foF2 {pm.foF2:.1f} MHz, MUF(3000) {pm.muf3000:.1f} MHz")

# %% The Dayton-London circuit through the day: which frequency, and when (about 20 s)
from ew_toolbox.hf import link as hflink

circuit = hflink.predict(DAYTON, (51.5, -0.1), datetime(2026, 12, 21), SSN, bounce_ground="sea")
print("\n".join(circuit.lines(every=3)))
print("\n".join(circuit.budget_lines(15.0, 19.0)))
hflink.plot(circuit, "Dayton to London")

# %% The same path at 12 UT, dark at Dayton and day at London: rays through the changing ionosphere
from ew_toolbox.hf import raytrace2d as r2

slice_ = r2.path_slice(DAYTON, (51.5, -0.1), datetime(2026, 12, 21, 12), SSN)
found = r2.modes(slice_, 14.0, max_hops=4)
for m in found:
    print(f"{m.label}: elevation {m.elevation_deg:.2f} deg, group path {m.group_km:.0f} km")
fan = r2.trace(slice_, 14.0, range(2, 40), max_hops=4, record=True, max_range_km=7000)
r2.plot(slice_, fan, found, "Dayton to London, 12 UT, 14 MHz")

# %% Where Dayton is heard on 14 MHz at 15 UT (about 10 s)
from ew_toolbox.hf import area as hfarea

cover = hfarea.area(DAYTON, WHEN, 14.0, SSN)
print("\n".join(cover.lines()))
print(f"London: SNR {cover.at(51.5, -0.1)[0]:.1f} dB by {cover.at(51.5, -0.1)[1]}")
hfarea.plot(cover)

# %% Through the ionosphere to a satellite: UHF at 30 degrees elevation, looking south
link = transiono.link(*DAYTON, az_deg=180.0, elev_deg=30.0, f_hz=250e6, when=datetime(2026, 12, 21, 18), ssn=SSN)
print("\n".join(link.lines(bandwidth_hz=5e6)))

# %% Faraday rotation against frequency: why UHF satellite links use circular polarisation
for f_mhz in (150, 250, 400, 1000, 1575.42):
    lk = transiono.link(*DAYTON, 180.0, 30.0, f_mhz * 1e6, datetime(2026, 12, 21, 18), SSN)
    print(f"{f_mhz:8.2f} MHz: rotation {lk.faraday_rad * 57.2958:7.0f} deg, range error {lk.range_error_m:7.2f} m")
