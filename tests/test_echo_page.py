"""The browser echo page must compute what ew_toolbox.array.rcs computes. Needs Node; skipped without it."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ew_toolbox.array import rcs as R
from ew_toolbox.array.core import taylor

MODEL = Path(__file__).resolve().parents[1] / "docs" / "echo" / "js" / "model.js"
SCRIPT = """
import { arrayRcs, dbsm, radarRangeM } from %s;
const cases = JSON.parse(process.argv[2]);
const th = [-60, -41.1, -20, 0, 12.5, 30, 47];
console.log(JSON.stringify({res: cases.map((p) => { const r = arrayRcs(th, p);
  return ["structural", "reflection", "phased", "total"].map((k) => r[k].map(dbsm)); }), range: radarRangeM(1, 10e9)}));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_browser_model_matches_python(tmp_path):
    script = tmp_path / "parity.mjs"
    script.write_text(SCRIPT % json.dumps(MODEL.as_uri()))
    cases = [dict(n=32, m=32, d=0.5, freq=10e9, scan=30, gConst=0.2, gPhased=0.3, structural=1, t=1, bits=None,
                  taylor=False, tilt=0),
             dict(n=24, m=16, d=0.8, freq=9e9, scan=-12, gConst=0.1, gPhased=0.4, structural=0.5, t=-1, bits=3,
                  taylor=True, tilt=20)]
    out = json.loads(subprocess.check_output(["node", str(script), json.dumps(cases)], text=True))
    th = np.array([-60, -41.1, -20, 0, 12.5, 30, 47.0])
    for c, r in zip(cases, out["res"]):
        py = R.array_rcs(th, n=c["n"], m=c["m"], d_wl=c["d"], freq_hz=c["freq"], scan_deg=c["scan"],
                         gamma_const=c["gConst"], gamma_phased=c["gPhased"], structural=c["structural"], t=c["t"],
                         bits=c["bits"], weights=taylor(c["n"], 35, 6) if c["taylor"] else None, tilt_deg=c["tilt"])
        for key, js in zip(["structural", "reflection", "phased", "total"], r):
            ref = R.dbsm(py[key])
            keep = ref > -200
            assert np.allclose(np.array(js)[keep], ref[keep], atol=1e-6)
    assert out["range"] == pytest.approx(float(R.radar_range_m(1.0)), rel=1e-12)
