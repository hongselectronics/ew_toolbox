"""The HF coverage scene's data."""

import base64

import numpy as np

from ew_toolbox.web.cover import cover


def test_cover_day_and_night():
    d = cover(detail=0.3, hours=[0, 6, 12, 18])                   # 07:32, 13:32, 19:32 and 01:32 local, coarse grid
    g = d["grid"]
    assert d["id"] == "cover" and g["ne"] >= 5 and g["nn"] >= 5
    hi, lo = d["freqs"]
    assert hi["mhz"] == 14.0 and lo["mhz"] == 7.0
    for f in d["freqs"]:
        for h in f["hours"]:
            assert len(base64.b64decode(h["snr"])) == g["ne"] * g["nn"]
    by = {h["ut"]: h for h in lo["hours"]}
    assert by[18]["good_pct"] > 90 and by[6]["good_pct"] < 30         # 7 MHz: all of it after dark, little at midday
    assert min(h["skip_km"] for h in hi["hours"]) > 500                 # 14 MHz always skips the first few hundred km
    snr = np.frombuffer(base64.b64decode(by[18]["snr"]), dtype=np.uint8)
    assert (snr > 0).mean() > 0.9
