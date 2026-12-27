# -*- coding: utf-8 -*-
"""Find interference emitters from free Sentinel-1 images: search an area, read each image's reduced copy straight
from the cloud archive, find the stripes, and see where lines from several passes cross.

The first cells use synthetic images of two invented emitters, so they run anywhere. The "Live archive" cell
searches Microsoft's Planetary Computer (no account needed) and reads real images: set LIVE = True and pick your
own area and dates. It downloads a megabyte or two per image and caches them in ~/.ew_toolbox/sentinel1.

Spyder: Ctrl+Enter runs the cell under the cursor; each plot opens in the Plots pane. Run the cells in order.
"""

# %% Imports
import tempfile

import matplotlib.pyplot as plt

from ew_toolbox.sar import products as sp
from ew_toolbox.sar import scan
from ew_toolbox.sources import sentinel1 as s1

# %% Synthetic images of two invented emitters
# 50.0 N 100.0 W is imaged three times each way, 50.6 N 99.2 W twice each way. Each image has one stripe.
products = scan.demo_products(tempfile.mkdtemp(), decimate=2)
found = [sp.find_stripes(p) for p in products]
for p, (st, _) in zip(products, found):
    print(p.name, p.pass_dir, [f"+{s.strength_db:.1f} dB" for s in st])

# %% Where the lines cross
# A candidate needs lines from at least three passes, both directions, meeting more tightly than chance would give.
cands = scan.candidates(products, found, min_passes=3)
print("\n".join(scan.report(products, found, cands)))
scan.plot(products, found, cands)
plt.show()

# %% One image and its stripes
# The image averaged down, stripes marked on the left edge.
sp.plot(products[:1], found[:1])
plt.show()

# %% Live archive (set LIVE = True)
# Change the area and dates. N images are read, newest first, ascending and descending in turn.
LIVE = False
AREA = s1.area(at=(54.7, 20.5), radius_km=150)          # or s1.area(bbox=(west, south, east, north))
START, END = s1.default_dates(24)                         # or "2026-12-01", "2026-12-25"
N = 12
if LIVE:
    scenes = s1.search(AREA, START, END, mode="IW")
    print(f"{len(scenes)} images found")
    pick = s1.choose(scenes, N)
    signer = s1.Signer()
    live = []
    for sc in pick:
        p, note = s1.read_scene(sc, "vv", 16, signer=signer)
        print(sc.label(), note)
        live.append(p)
    live_found = [sp.find_stripes(p) for p in live]
    live_cands = scan.candidates(live, live_found, centre=(54.7, 20.5), radius_km=150)
    print("\n".join(scan.report(live, live_found, live_cands)))
    scan.plot(live, live_found, live_cands, centre=(54.7, 20.5), radius_km=150)
    plt.show()
