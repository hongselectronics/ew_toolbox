# -*- coding: utf-8 -*-
"""Arrays in the near field: focus on a point instead of steering to infinity; planar arrays in two dimensions.

Spyder: Ctrl+Enter runs the cell under the cursor; each plot opens in the Plots pane. Run the cells in order.
"""

# %% The book's 8 patches (Chen and Schmiedel): where the near field ends
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox.array import nearfield as N

pos = N.line(8)                                    # half a wavelength apart, along x, looking along +y
d = N.aperture(pos)
print(f"aperture {d} wl, reactive field to {N.reactive_distance(d):.1f} wl, Fraunhofer {N.fraunhofer_distance(d)} wl")

# %% Focused against far-field phases, on an arc 5.6 wavelengths away, beam at 30 degrees
f = N.point(5.6, 30.0)
a = N.taper("chebyshev", 8)
for phases, label in ((N.focus_phases(pos, f), "focused"), (N.steer_phases(pos, f), "far-field phases")):
    ang, p = N.arc_pattern(pos, a, phases, 5.6)
    print(label, "peak and highest sidelobe:", N.peak_and_sidelobe(ang, p, 30.0))
    plt.plot(ang, p, label=label)
plt.ylim(-35, 1)
plt.legend()
plt.xlabel("angle on the arc, deg")
plt.show()

# %% A 32-element array's focal spot, and the focal shift when aimed too far
pos32 = N.line(32)
for r in (16, 64, 256):
    s = N.focal_spot(pos32, np.ones(32), N.point(r, 0.0))
    print(f"aimed {r:4d} wl: brightest at {s['peak_wl']:.1f} wl, {s['width_wl']:.2f} wl across "
          f"(0.886 lambda R / D: {s['width_theory_wl']:.2f})")

# %% The whole figure, then a planar array
lines, figs, _ = N.run_focus()
lines, figs2, _ = N.run_planar()
print("\n".join(lines))
plt.show()
