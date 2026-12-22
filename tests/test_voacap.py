"""hf-link against VOACAP's own output for its bundled test circuit (tests/data/voacap_tangier_belgrade.json)."""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from ew_toolbox.hf import link

REF = json.loads((Path(__file__).parent / "data" / "voacap_tangier_belgrade.json").read_text())


class ConstantGain:
    """VOACAP's test uses fixed-gain antennas (10 dBi transmit, 20 dBi receive)."""

    def __init__(self, g):
        self.g = g

    def gain_dbi(self, elev, az, f, ground):
        return np.full(np.shape(elev), float(self.g))


@pytest.fixture(scope="module")
def run():
    c = REF["circuit"]
    freqs = np.array(REF["freqs"])
    p = link.predict(tuple(c["tx"]), tuple(c["rx"]), datetime(c["year"], c["month"], 15), c["ssn"], freqs=freqs,
                     hours=np.arange(24.0), power_w=c["power_kw"] * 1e3, tx_antenna=ConstantGain(c["tx_gain_dbi"]),
                     rx_antenna=ConstantGain(c["rx_gain_dbi"]), bandwidth_hz=1.0,
                     required_snr_db=c["required_snr_db_1hz"], noise_env=-c["man_made_dbw_3mhz"], maps="ccir",
                     ig12=c["ssn"])
    return p, {r["ut"]: r for r in REF["hours"]}, freqs


def test_muf_agrees_with_voacap(run):
    p, v, _ = run
    d = np.array([p.muf[h] - v[h]["muf"] for h in range(24)])
    assert abs(d.mean()) < 1.0 and np.sqrt((d ** 2).mean()) < 1.2          # MHz


def test_noise_agrees_with_voacap(run):
    p, v, _ = run
    d = np.concatenate([p.terms["noise_dbw"][h][np.isfinite(p.terms["noise_dbw"][h])] -
                        np.array(v[h]["n_dbw"])[np.isfinite(p.terms["noise_dbw"][h])] for h in range(24)])
    assert np.abs(d).max() < 0.6


def test_f_layer_signal_agrees_with_voacap(run):
    """Where hf-link's strongest mode is an F-layer mode, below VOACAP's MUF, the median signal matches."""
    p, v, freqs = run
    d = []
    for h in range(24):
        s = p.snr_db[h] + p.terms["noise_dbw"][h]
        for j in range(len(freqs)):
            if np.isfinite(s[j]) and freqs[j] <= v[h]["muf"] and p.mode[h, j].endswith("F"):
                d.append(s[j] - v[h]["s_dbw"][j])
    d = np.array(d)
    assert len(d) > 60 and abs(d.mean()) < 1.5 and np.mean(np.abs(d) <= 3.0) > 0.85


def test_reliability_and_deciles_agree_with_voacap(run):
    p, v, freqs = run
    rel, lw, up = [], [], []
    for h in range(24):
        ok = np.isfinite(p.snr_db[h])
        rel += list(p.rel[h][ok] - np.array(v[h]["rel"])[ok])
        lw += list(p.snr_lower_db[h][ok] - np.array(v[h]["snr_lw"])[ok])
        up += list(p.snr_upper_db[h][ok] - np.array(v[h]["snr_up"])[ok])
    assert abs(np.mean(rel)) < 0.12 and abs(np.mean(lw)) < 3.0 and abs(np.mean(up)) < 2.0
