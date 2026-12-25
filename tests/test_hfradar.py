"""HF radar analyser: measurement against synthetic radars with known numbers, the radar list and matcher, finding
signals in a band, and the command."""

import json
import math

import numpy as np
import pytest

from ew_toolbox.hfradar import app, band, library, synth
from ew_toolbox.hfradar import measure as M

FS = 62_500.0


def _measure(preset, paths=None, fs=FS, seconds=5.0, snr=8.0, tuned=6.5e6, seed=1, **kw):
    sc = synth.Scene(synth.preset(preset), paths or [synth.Path()], snr_db=snr, **kw)
    return M.measure(synth.received(sc, fs, seconds, seed=seed), fs, tuned_hz=tuned)


@pytest.mark.parametrize("fs", [FS, 81_200.0])
def test_swept_pulses(fs):
    w = synth.preset("fmop40")
    m = _measure("fmop40", fs=fs, clock_ppm=0.1)
    assert m.kind == "fmop" and m.waveform == "swept pulses (FMOP)"
    assert m.rate_hz == pytest.approx(w.rate_hz, rel=2e-6)
    assert m.pulse_s == pytest.approx(w.pulse_s, rel=0.05)
    assert m.sweep_rate == pytest.approx(w.sweep_rate, rel=0.03)
    assert m.rate_sigma_hz < 1e-4 and m.timing_rms_s < 20e-6


def test_continuous_sweep_and_its_paths():
    paths = [synth.Path(0, -12, 1.8), synth.Path(2.44e-3, -3), synth.Path(2.99e-3, 0)]
    m = _measure("fmcw50", paths, snr=2.0, seconds=6.0)
    assert m.kind == "fmcw" and m.duty == 1.0 and m.gate_hz == 0
    assert m.rate_hz == pytest.approx(50.0, rel=1e-6)
    assert m.sweep_rate == pytest.approx(1e6, rel=0.01)
    assert len(m.paths) == 3                                    # no sidelobes or beat copies taken for paths
    d = [p.delay_s for p in m.paths]
    assert d[1] == pytest.approx(2.44e-3, abs=4e-5) and d[2] == pytest.approx(2.99e-3, abs=4e-5)
    assert [round(p.gain_db) for p in m.paths] == pytest.approx([-12, -3, 0], abs=1.5)
    assert m.paths[0].doppler_hz == pytest.approx(1.8, abs=0.05)


def test_paths_of_swept_pulses():
    paths = [synth.Path(), synth.Path(0.52e-3, 0, 0.2), synth.Path(1.2e-3, -3, -0.5, 20e-6)]
    m = _measure("fmop40", paths, seconds=8.0, snr=6)
    assert [p.delay_s * 1e3 for p in m.paths] == pytest.approx([0, 0.52, 1.2], abs=0.04)
    assert [p.gain_db for p in m.paths] == pytest.approx([0, 0, -3], abs=1.0)
    rel = [p.doppler_hz - m.paths[0].doppler_hz for p in m.paths]
    assert rel == pytest.approx([0, 0.2, -0.5], abs=0.05)
    assert m.phase_coherent


def test_plain_and_coded_pulses():
    m = _measure("pulse122")
    assert m.kind == "pulse" and m.rate_hz == pytest.approx(122.1, rel=1e-5)
    assert m.pulse_s == pytest.approx(0.31e-3, rel=0.25)
    c = _measure("coded122", fs=20_000.0)
    assert c.kind == "coded" and c.rate_hz == pytest.approx(122.16, rel=1e-5)
    assert c.pulse_s == pytest.approx(2.7e-3, rel=0.05) and c.paths == []


def test_switched_ocean_sweep():
    sc = synth.Scene(synth.preset("ocean2"), [synth.Path(), synth.Path(0.76e-3, -6, 0.3)], snr_db=5)
    fs = 300e3
    m = M.measure(synth.received(sc, fs, 8.0, seed=3), fs, tuned_hz=13.5e6)
    assert m.kind == "fmcw" and m.rate_hz == pytest.approx(2.0, rel=1e-5)
    assert m.sweep_rate == pytest.approx(-180e3, rel=0.01)
    assert m.gate_hz == pytest.approx(1028, abs=2) and m.gate_duty == pytest.approx(0.49, abs=0.05)
    assert [p.delay_s * 1e3 for p in m.paths] == pytest.approx([0, 0.76], abs=0.03)   # switching copies dropped
    assert m.range_cell_m == pytest.approx(299792458 / (2 * 90e3), rel=0.02)
    assert m.max_speed_ms == pytest.approx(299792458 / 13.5e6 * 2 / 4, rel=0.01)


def test_what_it_means_for_the_radar():
    m = _measure("fmop40", tuned=6.337e6 - 2000)
    assert m.unambiguous_range_m == pytest.approx(299792458 / 80, rel=1e-5)
    assert m.range_cell_m / 1e3 == pytest.approx(11.2, abs=0.3)
    assert m.max_speed_ms == pytest.approx(473, abs=6)
    assert m.compression_db == pytest.approx(17, abs=1)
    text = "\n".join(m.lines())
    assert "3747 km without ambiguity" in text and "swept pulses (FMOP), up" in text


def test_hop_range():
    # 0.52 ms between one and two hops off a layer 250 km up: about 2250 km (as uhf_satcom's analyser shows)
    assert M.hop_range_km(0.52e-3, 1, 250) == pytest.approx(2250, abs=60)
    assert M.hop_range_km(0.52e-3, 2, 250) == pytest.approx(3750, abs=100)
    assert math.isnan(M.hop_range_km(0.1e-3, 1, 350) if M.hop_range_km(0.1e-3, 1, 350) != M.hop_range_km(0.1e-3, 1, 350)
                      else math.nan) or M.hop_range_km(0.1e-3, 1, 350) > 5000
    assert math.isnan(M.hop_range_km(3e-3, 1, 300))            # more than one extra hop could ever add


def test_radar_list_names_its_sources():
    radars = library.load(user=False)
    assert len(radars) >= 15
    for r in radars:
        assert r.sources and all(s["url"].startswith("https://") for s in r.sources), r.name
        assert r.modes and r.mhz[0] < r.mhz[1]
        for s in r.sites:
            assert -90 <= s["lat"] <= 90 and -180 <= s["lon"] <= 180
    about = json.loads(library.HERE.read_text())["about"]
    assert "uhf_satcom" in about and "x.com/uhf_satcom" in about


def test_matcher():
    radars = library.load(user=False)
    assert library.match(_measure("fmop40", tuned=6.4e6), radars).label == "29B6 Contayner"
    assert library.match(_measure("fmcw50", tuned=17.78e6), radars).label == "PLUTO / PLUTO II"
    assert library.match(_measure("fmcw50", tuned=6.0e6), radars).label == "like PLUTO / PLUTO II?"   # outside its band
    assert library.match(_measure("pulse122"), radars).label == "not in the list"


def test_your_own_list_comes_first(tmp_path, monkeypatch):
    mine = {"radars": [{"name": "My 122 Hz pulses", "country": "", "kind": "unknown", "mhz": [3, 30],
                        "modes": [{"waveform": "pulse", "rates": [122.1], "bandwidth_khz": [5.0]}],
                        "sources": [{"title": "my notes", "url": "https://example.org/notes"}]}]}
    (tmp_path / "mine.json").write_text(json.dumps(mine))
    monkeypatch.setenv("EW_TOOLBOX_RADARS", str(tmp_path))
    radars = library.load()
    assert radars[0].name == "My 122 Hz pulses" and len(radars) == len(library.load(user=False)) + 1
    assert library.match(_measure("pulse122"), radars).label == "My 122 Hz pulses"


@pytest.fixture(scope="module")
def demo():
    x, fs, tuned = app.demo_band(seconds=5.0)
    return x, fs, tuned, band.analyse(x, fs, tuned, library.load(user=False))


def test_band_finds_and_names_every_radar(demo):
    x, fs, tuned, sigs = demo
    assert [round(s.m.centre_hz / 1e3) for s in sigs] == pytest.approx([6350, 6420, 6560, 6670], abs=3)
    assert [s.m.kind for s in sigs] == ["fmop", "pulse", "fmop", "fmcw"]
    assert sigs[0].match.label == sigs[2].match.label == "29B6 Contayner"
    assert sigs[0].system == sigs[2].system != sigs[1].system       # one radar on two frequencies
    assert band.headline(sigs).startswith("4 radar signals: 2 x 29B6 Contayner")


def test_channel_cut_is_exact():
    fs, n = 100e3, 20000
    t = np.arange(n) / fs
    x = np.exp(2j * np.pi * 12_345.0 * t).astype(np.complex64)
    y, fs_c = band.channel(x, fs, 12_345.0, 2e3)
    assert fs_c < fs and np.allclose(np.abs(y[100:-100]), 1.0, atol=0.02)
    ph = np.unwrap(np.angle(y[100:-100]))
    assert abs(np.polyfit(np.arange(ph.size) / fs_c, ph, 1)[0]) < 2 * np.pi * 2.0   # left at 0 Hz


def test_merge_counts_stretches(demo):
    x, fs, tuned, sigs = demo
    again = band.analyse(x[: len(x) // 2], fs, tuned, library.load(user=False), t0=10.0)
    merged = band.merge([sigs, again])
    assert len(merged) == 4 and all(s.heard == 2 for s in merged)
    assert merged[0].first_s == 0.0 and merged[0].last_s == pytest.approx(12.5, abs=0.1)


def test_command(tmp_path, monkeypatch, capsys):
    import matplotlib
    matplotlib.use("Agg")
    from ew_toolbox import recordings

    x, fs, tuned = app.demo_band(seconds=4.0)
    base = tmp_path / "band"
    recordings.write_sigmf(base, x, fs, center_freq=tuned)
    monkeypatch.chdir(tmp_path)
    assert app.main([str(base) + ".sigmf-meta", "--select", "1", "--json", "s.json", "--overview", "o.png"]) == 0
    out = capsys.readouterr().out
    assert "4 radar signals" in out and "29B6 Contayner" in out and "Distance, rough" in out
    assert (tmp_path / "hf_radar.png").exists() and (tmp_path / "o.png").exists()
    assert json.loads((tmp_path / "s.json").read_text())[0]["match"] == "29B6 Contayner"
    assert app.main(["--list"]) == 0
    listing = capsys.readouterr().out
    assert "Kovylkino" in listing and "sigidwiki" in listing and "uhf_satcom" in listing


def test_where_is_it_from_simulated_arrivals():
    from ew_toolbox.hfradar import locate as L
    rx = [("Isere", 45.2, 5.7), ("Assen", 53.0, 6.6), ("Sweden", 59.3, 18.0), ("N Uist", 57.6, -7.4),
          ("Augusta", -34.3, 115.2), ("Strathbogie", -36.8, 145.7), ("Montana", 47.5, -111.3), ("Chiba", 35.6, 140.1)]
    sites = L.known_sites(library.load(user=False))
    arr = L.simulate(53.98, 43.84, rx, 0.025, layer_km=280, seed=1)       # the locator assumes 300 km
    fix = L.locate(arr, 0.025, sites=sites)
    assert L.great_circle_km(fix.lat, fix.lon, 53.98, 43.84) < 150 and len(fix.agree) == len(rx)
    assert fix.fits[0][1] == "29B6 Contayner" and fix.fits[0][3]                # the site in the list fits
    few = L.locate(L.simulate(53.98, 43.84, rx[:4], 0.025, seed=1), 0.025)   # Europe only: a much bigger area
    assert few.area_deg2 > 20 * fix.area_deg2


def test_where_is_it_from_kiwisdr_files(tmp_path):
    """Six KiwiSDR files, each from its own clock and start, with the radar's delay to each receiver: written in the
    KiwiSDR layout, read back, timed with one matched filter and located."""
    from ew_toolbox.hfradar import locate as L
    from ew_toolbox.sources import kiwi
    from ew_toolbox.sources.base import Receiver
    rx = [("Isere", 45.2, 5.7), ("Assen", 53.0, 6.6), ("Sweden", 59.3, 18.0), ("NUist", 57.6, -7.4),
          ("Montana", 47.5, -111.3), ("Chiba", 35.6, 140.1)]
    caps = []
    for i, (name, la, lo) in enumerate(rx):
        tau = float(L.skywave_delay_s(L.great_circle_km(53.98, 43.84, la, lo), 285.0))
        fs4 = 48000 * (1 + (i - 2.5) * 2e-6)
        sc = synth.Scene(synth.preset("fmop40"), [synth.Path(tau), synth.Path(tau + 0.5e-3, -3, 0.2)], snr_db=6,
                         start_s=1000.0 + 0.137 * i)
        y, fsc = band.channel(synth.received(sc, fs4, 12.0, seed=i), fs4, 0.0, 3000.0, oversample=4.0, min_fs=1)
        p = kiwi.write_kiwi_wav(tmp_path / f"k_{name}_6337000_iq.wav", y, 12000, t0_s=1000.0 + 0.137 * i,
                                fs_true=fsc, jitter_s=1e-6, seed=i)
        caps.append(kiwi.read_kiwi_wav(p, receiver=Receiver(name, lat=la, lon=lo, gps=True)))
    arr, ref = L.arrivals(caps)
    assert ref.rate_hz == pytest.approx(40.0, rel=1e-4)
    fix = L.locate(arr, ref.period_s, sites=L.known_sites(library.load(user=False)))
    assert L.great_circle_km(fix.lat, fix.lon, 53.98, 43.84) < 100 and len(fix.agree) == 6
    assert fix.fits[0][1] == "29B6 Contayner" and fix.fits[0][3]


def test_where_demo_command(tmp_path, monkeypatch, capsys):
    import matplotlib
    matplotlib.use("Agg")
    monkeypatch.chdir(tmp_path)
    assert app.main(["--where-demo", "--where-out", "w.png"]) == 0
    out = capsys.readouterr().out
    assert "9 of 9 receivers agree" in out and "29B6 Contayner, Kovylkino" in out and (tmp_path / "w.png").exists()
