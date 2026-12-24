# -*- coding: utf-8 -*-
"""Interference stripes in radar satellite images: why they happen, what they take, and where they come from.

A C-band emitter on the ground (a noise jammer, or a search radar that just happens to share the band) shows up
in a radar satellite's image as a bright stripe across the whole swath. One pass fixes where the emitter is
along the track; a pass the other way crosses it. Everything here is notional: invented sites, a satellite with
dimensions like the published ones of current C-band missions.

Spyder: Ctrl+Enter runs the cell under the cursor; each plot opens in the Plots pane. Run the cells in order.
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox.sar import rfi

sat = rfi.Satellite()
print(f"{sat.wavelength_m * 100:.2f} cm, antenna {sat.antenna_az_m} x {sat.antenna_el_m} m ({sat.gain_db:.1f} dBi), "
      f"{sat.range_m / 1e3:.0f} km slant range, {sat.pulses_per_aperture} pulses per {sat.footprint_m / 1e3:.2f} km aperture")

# %% How little power it takes
# The echo comes back two ways (1/R^4) and gains from pulse compression and from adding pulses in phase;
# an emitter arrives one way (1/R^2) and gains nothing. This is the ERP toward the satellite that matches the
# echo of one image cell, by how far along the track the emitter is from the beam centre.
offsets = np.linspace(0, 15, 601) * sat.footprint_m
erp = np.array([rfi.blanking_erp_w(sat, offset_m=x) for x in offsets])
fig, ax = plt.subplots(figsize=(8, 4))
ax.semilogy(offsets / 1e3, erp)
ax.set_xlabel("emitter's distance along the track from the beam centre, km")
ax.set_ylabel("ERP toward the satellite to match the echo, W")
ax.set_title("main beam, then the antenna's sidelobes (nulls between them)")
ax.grid(alpha=0.3, which="both")
print(f"main beam {rfi.blanking_erp_w(sat):.0f} W; second sidelobe "
      f"{rfi.blanking_erp_w(sat, offset_m=2.5 * sat.footprint_m) / 1e3:.1f} kW")

# %% A noise jammer, one pass each way
# 10 kW toward the satellite: one smooth band, centred where the jammer is broadside.
sc = rfi.run(emitter=rfi.Emitter(kind="noise", erp_w=1e4), seed=1)
print("\n".join(rfi.summary_lines(sc)))
rfi.plot(sc, "noise jammer")

# %% A scanning search radar
# 10 MW toward the satellite when its beam sweeps by (100 kW, 35 dBi, satellite 15 dB down its elevation pattern),
# 20 dB less the rest of each 4 s turn. A steady band from its sidelobes, plus a burst wherever the beam met the
# satellite. Bursts near broadside pull the stripe's centre, so one pass each way misses by kilometres.
radar = rfi.Emitter(**rfi.RADAR)
sc1 = rfi.run(emitter=radar, seed=1)
print("\n".join(rfi.summary_lines(sc1)[-3:]))
rfi.plot(sc1, "scanning radar, one pass each way")

# %% Watching for months: repeat passes average the bursts out
for n in (1, 3, 6):
    miss = [np.hypot(*rfi.run(emitter=radar, passes_each=n, seed=s).estimate) for s in range(6)]
    print(f"{n} pass(es) each way: median miss {np.median(miss) / 1e3:.2f} km")
sc6 = rfi.run(emitter=radar, passes_each=6, seed=1)
rfi.plot(sc6, "scanning radar, six passes each way")

# %% Why the ellipse is long: the two tracks are nearly opposite
# A near-polar orbit flies north and south at almost the same heading, so the stripes cross at a shallow angle.
for lat in (0, 30, 45, 58, 70):
    up, down = rfi.track_heading_deg(lat, True), rfi.track_heading_deg(lat, False)
    cross = abs(((up - down + 180) % 360) - 180)
    print(f"latitude {lat:2d}: headings {up:5.1f} / {down:5.1f} deg, stripes cross at {min(cross, 180 - cross):4.1f} deg")

# %% Finding stripes in products: two synthetic Sentinel-1-style products, then the same on real ones
# sar-rfi-detect reads .SAFE folders or .zip files as they come from the Copernicus Data Space; here it makes
# a synthetic pair from the model above (an invented site at 50 N, 100 W) and crosses their stripes.
import tempfile

from ew_toolbox.sar import products

safes = products.synthetic_safe(tempfile.mkdtemp())
prods = [products.read_product(s, decimate=2) for s in safes]
found = [products.find_stripes(p) for p in prods]
print("\n".join(products.lines(prods, found)))
picks = [f[0][0] for f in found]
located = products.cross(picks)
print(f"located at {located[0]:.4f}, {located[1]:.4f} (the site is at 50, -100)")
products.plot(prods, found, located, picks)
# for real products, replace safes with your own paths, e.g. [r"C:\data\S1A_IW_GRDH_...zip", ...]

# %% Try: a weaker jammer, or your own satellite and emitter
weak = rfi.run(emitter=rfi.Emitter(kind="noise", erp_w=300.0), seed=2)
print("\n".join(rfi.summary_lines(weak)[-3:]))
rfi.plot(weak, "300 W jammer")
plt.show()
