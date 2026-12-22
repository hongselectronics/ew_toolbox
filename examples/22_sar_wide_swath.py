# -*- coding: utf-8 -*-
"""Wide swath with several channels: high-resolution wide-swath (HRWS) SAR.

Five receive subapertures along the track let the pulse rate fall to a fifth, so the swath grows five times,
without the azimuth ghosts one channel would show at that rate. The channels' samples are put back on one
even grid by a small matrix inverse at each Doppler frequency (Krieger, Gebert and Moreira, 2004).

Spyder: Ctrl+Enter runs the cell under the cursor; each plot opens in the Plots pane.
"""

# %% Imports
import numpy as np

from ew_toolbox.sar import hrws

radar = hrws.Hrws(channels=5, sub_m=2.0, tx_m=2.0)     # C band, 7.5 km/s, 850 km slant range
print("\n".join(hrws.summary_lines(radar, 1700.0)))

# %% One channel against five reconstructed, at 1700 Hz
lk = hrws.look(radar, 1700.0, targets_m=(0.0, 1500.0), amplitudes=(1.0, 0.1))
print(f"first ghosts: {lk.ghost_single_db:.1f} dB with one channel, {lk.ghost_multi_db:.1f} dB reconstructed")
hrws.plot(radar, lk)

# %% The noise cost of the PRF, and where samples coincide
for prf in (1500, 1600, 1700, 1800, 1850, 1870, 2000, 2200):
    print(f"{prf:5d} Hz: swath {hrws.swath_km(prf):5.1f} km, noise cost {hrws.snr_scaling_db(radar, prf):5.1f} dB")

# %% Channel phase mismatch brings the ghosts back (at the uniform PRF, where nothing else is left there)
rng = np.random.default_rng(0)
for deg in (0.0, 1.0, 3.0, 10.0):
    err = np.radians(deg) * rng.standard_normal(radar.channels)
    print(f"{deg:4.0f} deg rms: ghosts {hrws.look(radar, radar.uniform_prf_hz, phase_err_rad=err).ghost_multi_db:6.1f} dB")
