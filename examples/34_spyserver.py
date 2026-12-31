# -*- coding: utf-8 -*-
"""SpyServer receivers: Airspy's public directory, and full-band IQ streamed into the band buffer.

Spyder: Ctrl+Enter runs the cell under the cursor; each plot opens in the Plots pane. Run the cells in order.
The first two cells work offline; the last one needs the internet and a real server.
"""

# %% A local test server playing a simulated band, streamed into the band buffer
import matplotlib.pyplot as plt

from ew_toolbox.search import retro
from ew_toolbox.sources import spyserver as S

x, bursts = retro.demo_band(15.0, 192000.0, seed=2, plan=[("BPSK", 1, 5, -60000, 14), ("2FSK", 6, 13, 30000, 14),
                                                         ("CW", 2, 14, 70000, 14)])
srv = S.FakeSpyServer(S.band_source(x / 4), max_sample_rate=192000.0, drop_every=97)
cl = S.SpyServerClient("127.0.0.1", srv.port).connect()
fs = cl.tune(7.1e6, rate_hz=200000)
print(f"server {cl.server_version}, {cl.device.device}, streaming {fs / 1e3:.0f} kS/s")
buf = retro.BandBuffer(fs, 15.0, cl.freq_hz)
buf.feed(cl.stream(15.0))
cl.close()
srv.close()
print(f"{buf.lost} samples lost on the way")

# %% Box and name what came in
boxes = retro.auto_boxes(buf)
for b in boxes:
    retro.identify_box(buf, b, others=boxes)
    print(f"{b.t0:5.1f}-{b.t1:5.1f} s {b.centre_hz / 1e3:+7.1f} kHz: {b.label} {b.confidence:.0%}")
retro.figure(buf, boxes)
plt.show()

# %% The public directory and a real server (needs the internet; be kind to shared servers)
try:
    servers = S.fetch_directory()
    pick = S.choose(servers, 7.1e6, n=5)
    for r in pick:
        print(r.address, r.extra["device"], r.mhz, f"{r.users}/{r.users_max} users")
    if pick:
        with S.SpyServerClient(pick[0].host, pick[0].port, receiver=pick[0]) as real:
            cap = real.capture(5.0, freq_hz=7.1e6, rate_hz=250e3)
        print(f"recorded {len(cap.x) / cap.fs:.1f} s at {cap.fs / 1e3:.0f} kS/s from {pick[0].address}")
except OSError as e:
    print("no internet here:", e)
