"""The browser channel explorer must model what ew_toolbox.hf.fading models. Needs Node; skipped without it."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ew_toolbox.hf import fading as F

MODEL = Path(__file__).resolve().parents[1] / "docs" / "channel" / "js" / "model.js"
SCRIPT = """
import { PRESETS, makeTap, responseDb, rc, psk, describe } from %s;
const arg = JSON.parse(process.argv[2]);
const out = { presets: PRESETS };
out.resp = responseDb(arg.g1, arg.g2, arg.f, arg.tau);
out.rc = arg.t.map((t) => rc(t, 0.35));
out.psk = psk(arg.sym, arg.M, arg.tauSym, arg.taps1, arg.taps2, null, false);
out.pskTrack = psk(arg.sym, arg.M, arg.tauSym, arg.taps1, arg.taps2, null, true);
const fs = 50, n = 200000, g = [];
const tap = makeTap(1.0, 7);
for (let i = 0; i < n; i++) g.push(tap(i / fs));
out.tap = g;
out.describe = describe(2e-3, 1.0, 1200);
console.log(JSON.stringify(out));
"""


def _rc(t, beta=0.35):
    t = np.asarray(t, float)
    out = np.sinc(t) * np.cos(np.pi * beta * t)
    d = 1 - (2 * beta * t) ** 2
    sing = np.abs(d) < 1e-9
    out[~sing] /= d[~sing]
    out[sing] = np.pi / 4 * np.sinc(1 / (2 * beta))
    return out


@pytest.fixture(scope="module")
def js(tmp_path_factory):
    if shutil.which("node") is None:
        pytest.skip("needs Node")
    rng = np.random.default_rng(3)
    n, M, tau_sym = 60, 8, 2.4
    arg = dict(g1=[0.3, -0.8], g2=[-0.5, 0.2], f=list(np.linspace(-1500, 1500, 31)), tau=2e-3,
               t=[-3.2, -1 / 0.7, -0.5, 0.0, 0.25, 1 / 0.7, 2.0],
               sym=rng.integers(0, M, n).tolist(), M=M, tauSym=tau_sym,
               taps1=rng.standard_normal((n, 2)).tolist(), taps2=rng.standard_normal((n, 2)).tolist())
    d = tmp_path_factory.mktemp("js")
    script = d / "parity.mjs"
    script.write_text(SCRIPT % json.dumps(MODEL.as_uri()))
    out = json.loads(subprocess.check_output(["node", str(script), json.dumps(arg)], text=True))
    return arg, out


def test_presets_are_the_python_ones(js):
    _, out = js
    assert {k: tuple(v) for k, v in out["presets"].items()} == F.CHANNELS


def test_response_matches_the_python_formula(js):
    arg, out = js
    g1, g2, f = complex(*arg["g1"]), complex(*arg["g2"]), np.array(arg["f"])
    H = (g1 + g2 * np.exp(-2j * np.pi * f * arg["tau"])) / np.sqrt(2)
    assert np.allclose(out["resp"], 10 * np.log10(np.abs(H) ** 2 + 1e-18), atol=1e-9)


def test_raised_cosine(js):
    arg, out = js
    assert np.allclose(out["rc"], _rc(arg["t"]), atol=1e-12)


def test_psk_through_two_paths_matches_a_direct_sum(js):
    arg, out = js
    M, tau, sym = arg["M"], arg["tauSym"], np.array(arg["sym"])
    s = np.exp(2j * np.pi * sym / M)
    g1 = np.array(arg["taps1"]) @ [1, 1j]
    g2 = np.array(arg["taps2"]) @ [1, 1j]
    k = np.arange(len(s))
    isi = np.array([np.sum(s * _rc(kk - k - tau)) for kk in k])
    ref = (g1 * s + g2 * isi) / np.sqrt(2)
    got = np.array(out["psk"]) @ [1, 1j]
    # the page sums 8 symbols either side; the raised cosine's tail beyond is below 1e-3
    assert np.max(np.abs(got - ref)) < 5e-3
    tracked = np.array(out["pskTrack"]) @ [1, 1j]
    h = (g1 + g2) / np.sqrt(2)
    h = np.where(np.abs(h) < 0.1, 0.1 * h / np.abs(h), h)                   # the receiver's gain stops at 20 dB
    assert np.max(np.abs(tracked * h - ref)) < 5e-3


def test_tap_statistics_match_watterson(js):
    _, out = js
    g = np.array(out["tap"]) @ [1, 1j]
    p = np.abs(g) ** 2
    assert np.mean(p) == pytest.approx(1.0, abs=0.15)
    below = np.mean(10 * np.log10(p) < -10)
    assert below == pytest.approx(1 - np.exp(-0.1), abs=0.03)              # Rayleigh: 9.5 %
    f, s = F.doppler_spectrum(g, 50.0, nfft=4096)
    sd = np.sqrt(np.sum(f ** 2 * s) / np.sum(s))
    assert sd == pytest.approx(0.5, rel=0.15)                                # spread 1 Hz -> sigma 0.5 Hz


def test_description(js):
    _, out = js
    d = out["describe"]
    assert d["notchSpacingHz"] == pytest.approx(500) and d["echoSymbols"] == pytest.approx(2.4)
    assert d["selective"] is True and d["fast"] is False
