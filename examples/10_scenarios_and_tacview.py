# -*- coding: utf-8 -*-
"""Scenarios: one mission on an invented coast run six ways, and a Tacview recording.

Spyder: Ctrl+Enter runs the cell under the cursor. The mission cell takes a few seconds.
"""

# %% Imports
from pathlib import Path

from ew_toolbox.ops import invented, mission
from ew_toolbox.tacview import Recording

# %% The mission, run six ways
runs = mission(invented())["variants"]
for name, run in runs.items():
    s = run["summary"]
    print(f"{name:12s} arrived {s['arrived']}, home {s['home']}, lost {s['lost']}")

# %% What happened to each missile in the protected run
for m in runs["protected"]["missiles"]:
    print(m["kind"], m["outcome"])

# %% A Tacview recording of two aircraft, written next to this script
rec = Recording("Two aircraft", ref_lat=35, ref_lon=-107)
lead = rec.put(rec.new_id(), 35.2, -106.9, 9000.0, heading=90.0, Type="Air+FixedWing", Name="Receiver")
wing = rec.put(rec.new_id(), 35.18, -106.9, 9000.0, heading=90.0, Type="Air+FixedWing", Name="Wingman")
for t in range(1, 60):
    rec.at(t)
    rec.put(lead, 35.2, -106.9 + 0.0024 * t, 9000.0, heading=90.0)
    rec.put(wing, 35.18, -106.9 + 0.0024 * t, 9000.0, heading=90.0)
rec.message("Half way", lead)
out = Path.cwd() / "two_aircraft.acmi"
rec.save(out)
print(f"open {out} in Tacview")
