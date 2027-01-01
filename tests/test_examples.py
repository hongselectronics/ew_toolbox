"""The Spyder cell scripts in examples/: quick ones run end to end, slow ones are compiled.

Set EW_TOOLBOX_SLOW_EXAMPLES=1 to run the slow ones too.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
SCRIPTS = sorted(EXAMPLES.glob("[0-9][0-9]_*.py"))
SLOW = {"03_hf.py", "06_sea_propagation.py", "08_sar.py", "14_isar.py", "15_air_to_ground.py", "16_sea_clutter_cfar.py",
        "23_sar_interference.py", "31_kiwi_tdoa.py", "32_signal_id.py", "33_band_buffer.py", "34_spyserver.py",
        "36_array_shapes.py", "38_hf_fading.py"}


def test_every_script_is_split_into_cells_and_compiles():
    assert len(SCRIPTS) >= 10
    for path in SCRIPTS:
        text = path.read_text(encoding="utf-8")
        assert text.count("# %%") >= 3, path.name
        compile(text, str(path), "exec")


@pytest.mark.parametrize("path", SCRIPTS, ids=[p.name for p in SCRIPTS])
def test_script_runs(path, tmp_path):
    if path.name in SLOW and not os.environ.get("EW_TOOLBOX_SLOW_EXAMPLES"):
        pytest.skip("slow example: set EW_TOOLBOX_SLOW_EXAMPLES=1 to run it")
    env = dict(os.environ, MPLBACKEND="Agg")
    # a script still running after 540 s prints where it is and stops, so a timeout says what was slow
    wrapper = ("import faulthandler, runpy, sys; faulthandler.dump_traceback_later(540, exit=True); "
               "sys.argv = [sys.argv[1]]; runpy.run_path(sys.argv[0], run_name='__main__')")
    run = subprocess.run([sys.executable, "-c", wrapper, str(path)], cwd=tmp_path, env=env, capture_output=True,
                         text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-4000:]
