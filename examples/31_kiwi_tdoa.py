# -*- coding: utf-8 -*-
"""Locate an HF transmitter from GNSS-timed recordings at receivers far apart (KiwiSDRs), two ways.

Spyder: Ctrl+Enter runs the cell under the cursor; each plot opens in the Plots pane. Run the cells in order.
"""

# %% Simulated recordings of one transmitter at eight receivers (one with a stale GNSS time)
import matplotlib.pyplot as plt

from ew_toolbox.geoloc import hf_tdoa as H

sc = H.scene(50.0, 8.0, seed=2)
for c in sc.captures:
    t = sc.truth[c.receiver.name]
    print(f"{c.receiver.name:11s} {t['distance_km']:6.0f} km, Doppler {t['doppler_hz']:+.2f} Hz, "
          f"SNR {t['snr_db']:4.1f} dB" + ("   stale GNSS time" if t["stamp_error_s"] else ""))

# %% Both methods
fixes = {m: H.locate_captures(sc.captures, m) for m in ("single", "searched")}
for m, fx in fixes.items():
    print(f"{m:9s} {fx.miss_km(sc.lat, sc.lon):5.0f} km off, CEP50 {fx.cep50_km:.0f} km, CEP90 {fx.cep90_km:.0f} km, "
          f"dropped {[sc.captures[k].receiver.name for k in fx.dropped_rx]}")

# %% One pair's correlation surface: delay against frequency difference
X, _, fs = H.align(sc.captures)
rx = [c.receiver for c in sc.captures]
tau, nu, snr, sigma, (lags, freqs, P) = H.pair_delay(X[0], X[1], fs, H.max_lag_s(rx[0], rx[1]))
print(f"{rx[0].name} after {rx[1].name}: {tau * 1e3:.3f} ms, {nu:+.2f} Hz, peak {snr:.0f} dB over the floor")
plt.figure()
plt.imshow(P, aspect="auto", origin="lower", extent=[lags[0] * 1e3, lags[-1] * 1e3, freqs[0], freqs[-1]])
plt.xlabel("delay, ms")
plt.ylabel("frequency difference, Hz")
plt.show()

# %% The figure, with the comparison over eight captures (about a minute)
cmp = H.compare(8, seed=2)
print(cmp["median"])
H.figure(sc, fixes, cmp)
plt.show()
