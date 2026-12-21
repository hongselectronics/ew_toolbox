# -*- coding: utf-8 -*-
"""ESM: interleaved pulses at several receivers to emitter positions; a wideband search receiver.

Spyder: Ctrl+Enter runs the cell under the cursor. ``res`` holds each emitter's fix.
"""

# %% Imports
from ew_toolbox.esm import demo_scene, report_lines, run_chain
from ew_toolbox.esm.scanloc import demo_scene as scan_scene
from ew_toolbox.esm.scanloc import report_lines as scan_report
from ew_toolbox.esm.scanloc import run_scanloc
from ew_toolbox.search import Lockout, run_search
from ew_toolbox.search import demo_scene as search_scene
from ew_toolbox.search import report_lines as search_report

# %% Deinterleave at every receiver, associate the emitters, then locate each by TDOA
res = run_chain(demo_scene(seed=7))
print("\n".join(report_lines(res)))

# %% Rotating radars located from the times their beams sweep two receivers
scan = run_scanloc(scan_scene(seed=1))
print("\n".join(scan_report(scan)))

# %% Wideband search: find the signals, lock one out, demodulate the rest
x, fs, truth = search_scene()
found = run_search(x, fs, lockouts=[Lockout(-222e3, -218e3, "discard")])
print("\n".join(search_report(found, truth)))
