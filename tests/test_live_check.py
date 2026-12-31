"""The live check, run offline: a local SpyServer playing a simulated band, and simulated KiwiSDR recordings of WWV."""
import sys
from dataclasses import replace

import numpy as np

from ew_toolbox.geoloc import hf_tdoa
from ew_toolbox.search import retro
from ew_toolbox.sources import live_check as L
from ew_toolbox.sources import spyserver as S
from ew_toolbox.sources.base import Receiver

US_SITES = [("Boulder", 40.0, -105.3), ("Kansas City", 39.1, -94.6), ("Dallas", 32.8, -96.8),
            ("Chicago", 41.9, -87.6), ("Salt Lake", 40.8, -111.9), ("Phoenix", 33.4, -112.1),
            ("Minneapolis", 44.98, -93.3), ("St Louis", 38.6, -90.2), ("Seattle", 47.6, -122.3)]


def _spyserver(tmp_path):
    x, _ = retro.demo_band(12.0, 96000.0, seed=4, plan=[("BPSK", 1, 6, -25000, 16), ("2FSK", 3, 11, 20000, 16)])
    srv = S.FakeSpyServer(S.band_source(x / 4), max_sample_rate=96000.0)
    rx = Receiver("local test server", "127.0.0.1", srv.port, 40.0, -84.0, kind="spyserver", users=0, users_max=4,
                  mhz=(1.0, 30.0), extra={"tunable": True, "centre_hz": 7.1e6, "max_bandwidth": 96000.0})
    return srv, rx


def test_spyserver_step_records_boxes_and_names(tmp_path):
    srv, rx = _spyserver(tmp_path)
    rep = L.Report(tmp_path)
    try:
        cap = L.check_spyserver(rep, [rx], near=(39.8, -84.1), seconds=10.0, rate_hz=96000.0)
    finally:
        srv.close()
    assert cap is not None and abs(len(cap.x) / cap.fs - 10.0) < 0.1
    titles = {s["title"]: s for s in rep.sections}
    assert titles["SpyServer recording"]["ok"]
    assert titles["Band buffer and signal identifier"]["ok"] and (tmp_path / "band_buffer.png").exists()
    labels = {b["label"] for b in rep.data["boxes"]}
    assert labels & {"BPSK", "2FSK"}
    assert titles["Strongest signal, with its evidence"]["ok"]
    assert list(tmp_path.glob("spyserver*.sigmf-meta"))


def test_spyserver_step_moves_on_past_a_dead_server(tmp_path):
    srv, good = _spyserver(tmp_path)
    dead = replace(good, name="dead", host="127.0.0.1", port=1)
    rep = L.Report(tmp_path)
    try:
        cap = L.check_spyserver(rep, [dead, good], seconds=3.0, rate_hz=96000.0)
    finally:
        srv.close()
    assert cap is not None
    rec = rep.sections[0]
    assert rec["ok"] and any("127.0.0.1:1" in ln for ln in rec["lines"])


def test_kiwi_step_locates_wwv_from_simulated_recordings(tmp_path):
    _, lat0, lon0 = L.WWV
    sc = hf_tdoa.scene(lat0, lon0, receivers=US_SITES, n_rx=8, kind="am", bad_clock=0, seed=3)
    pool = [replace(c.receiver, gps=True, users=0, users_max=4, mhz=(0.0, 30.0)) for c in sc.captures]

    def fake_record(pick, freq_hz, seconds, outdir=None, kiwiclient=None):
        names = {r.name for r in pick}
        return [c for c in sc.captures if c.receiver.name in names]

    rep = L.Report(tmp_path)
    fixes = L.check_kiwi_tdoa(rep, pool, record=fake_record)
    assert fixes and rep.sections[-1]["ok"]
    assert fixes["searched"]["miss_km"] < 300


def test_kiwi_step_explains_how_to_get_kiwirecorder(tmp_path, monkeypatch):
    monkeypatch.delenv("EW_TOOLBOX_KIWICLIENT", raising=False)
    monkeypatch.setattr("shutil.which", lambda name: None)
    rep = L.Report(tmp_path)
    assert L.check_kiwi_tdoa(rep, []) is None
    assert not rep.sections[0]["ok"] and any("kiwiclient" in ln for ln in rep.sections[0]["lines"])


def test_command_writes_one_report(tmp_path, monkeypatch, capsys):
    srv, rx = _spyserver(tmp_path)
    monkeypatch.setattr(S, "fetch_directory", lambda *a, **k: [rx])
    from ew_toolbox.sources import kiwi
    monkeypatch.setattr(kiwi, "fetch_public_list", lambda *a, **k: [])
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "live-check", "--seconds", "4", "--out", str(tmp_path / "lc"),
                                      "--skip-kiwi"])
    from ew_toolbox import cli
    try:
        try:
            cli.main()
        except SystemExit as e:
            code = e.code
    finally:
        srv.close()
    report = (tmp_path / "lc" / "report.md").read_text()
    assert "SpyServer recording" in report and "band_buffer.png" in report
    assert code == 1                      # the empty KiwiSDR list is reported as a failed step
    assert np.isfinite(len(report))
