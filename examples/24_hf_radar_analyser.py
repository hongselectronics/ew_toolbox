# -*- coding: utf-8 -*-
"""HF radar analyser: find the radar signals in a band, measure each, name it from the radar list, and see its
paths through the ionosphere.

The idea comes from uhf_satcom's HF Radar Analyser (https://x.com/uhf_satcom). The radar list is built from open
sources, each entry naming its own (print it in the last cell). The signals here are synthetic, with the published
rates and widths; swap in your own recording in the "Your own recording" cell.

Spyder: Ctrl+Enter runs the cell under the cursor; each plot opens in the Plots pane. Run the cells in order.
"""

# %% Imports
import matplotlib.pyplot as plt

from ew_toolbox.hfradar import app, band, library, plots, synth

radars = library.load()
print(f"{len(radars)} radars in the list")

# %% A band with four radars in it
# 500 kHz around 6.5 MHz for 10 s: swept pulses on two frequencies (one radar), plain pulses, and a continuous sweep.
x, fs, tuned = app.demo_band()
signals = band.analyse(x, fs, tuned, radars)
print(band.headline(signals))
print(plots.table_text(signals))

# %% One signal in detail
# One period folded, the paths in delay and Doppler, and each period's arrival against an even clock.
sig = signals[0]
print("\n".join(sig.m.lines()))
plots.plot_signal(sig)
plt.show()

# %% One radar on its own, with paths you choose
# Change the paths (extra delay, strength, Doppler) and see them come back in the paths list.
scene = synth.Scene(synth.preset("fmop40"),
                    [synth.Path(), synth.Path(0.52e-3, 0.0, 0.2), synth.Path(1.2e-3, -3.0, -0.5)], snr_db=5)
fs1 = 62_500.0
from ew_toolbox.hfradar.measure import measure  # noqa: E402

m = measure(synth.received(scene, fs1, 10.0), fs1, tuned_hz=6.337e6)
for p in m.paths:
    print(f"{p.delay_s * 1e3:5.2f} ms  {p.gain_db:5.1f} dB  {p.doppler_hz:+.2f} Hz")
print(library.match(m, radars).label)

# %% Your own recording
# SigMF carries its own tuning and rate; for WAV or raw files give them (see ew_toolbox.recordings).
# from ew_toolbox import recordings
# rec = recordings.read(r"C:\Users\you\Documents\band.sigmf-meta")
# signals = band.analyse(rec.x[0][: int(20 * rec.sample_rate)], rec.sample_rate, rec.center_freq, radars)
# print(band.headline(signals))

# %% The radar list and where its numbers come from
print(app.radar_list_text(radars))
