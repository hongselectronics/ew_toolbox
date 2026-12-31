# -*- coding: utf-8 -*-
"""Arrays on curves and thinned arrays: convex and concave arcs, a ring round a mast, leaving elements out.

Spyder: Ctrl+Enter runs the cell under the cursor; each plot opens in the Plots pane. Run the cells in order.
"""

# %% Flat, convex and concave arcs of 8 patches, steered to 40 degrees
import matplotlib.pyplot as plt
import numpy as np

from ew_toolbox.array import shaped as S

az = np.linspace(-90, 90, 1801)
w = S.chebyshev(8, 25.0)
for kind in ("flat", "convex", "concave"):
    pos, nrm = S.arc_array(8, 0.5, 2.5, kind)        # half a wavelength apart on an arc of radius 2.5 wavelengths
    p = 20 * np.log10(np.abs(S.far_pattern(pos, nrm, w, S.steer(pos, 40.0), az)) + 1e-12)
    plt.plot(az, p - p.max(), label=kind, ls="--" if kind == "concave" else "-")
plt.ylim(-40, 1)
plt.legend()
plt.xlabel("azimuth, deg")
plt.show()

# %% A concave arc focuses at its centre with no phase shifts at all
pos, nrm = S.arc_array(16, 0.5, 5.0, "concave")
for y in (3.0, 4.0, 5.0, 6.0, 7.0):
    e = S.near_field_normals(np.array([[0.0, y, 0.0]]), pos, nrm, np.ones(16), np.zeros(16))[0]
    print(f"on axis {y:.0f} wl from the arc's middle: |E| = {abs(e):.3f}")

# %% Round a mast: a ring with the facing sector switched on, against four flat faces
cov = S.ring_coverage(64, az_step=2.0)
print(f"ring varies by {cov['ring_ripple_db']:.2f} dB, a flat face loses {cov['face_loss_db']:.2f} dB at 45 deg")

# %% Thinning: half of 100 elements kept at random and by density tapering
rng = np.random.default_rng(7)
x = (np.arange(100) - 49.5) * 0.5
for keep, label in ((S.thin_random(100, 0.5, rng), "random"), (S.thin_density(100, 0.5, rng), "density-tapered")):
    print(f"{label:16s} {keep.sum()} kept, highest sidelobe {S.peak_sidelobe(x[keep], np.ones(keep.sum())):.1f} dB")

# %% Both figures (the thinning statistics take about 15 s)
lines, figs, _ = S.run_conformal()
lines2, figs2, _ = S.run_thinned()
print("\n".join(lines + lines2))
plt.show()
