"""Tacview output: toolbox scenes as ACMI 2.2 recordings, written to a file or streamed live.

* :mod:`.acmi` - the recording itself (:class:`Recording`) and a reader for checking one
* :mod:`.host` - a real-time telemetry host that Tacview connects to
* :mod:`.scenes` - recordings of the toolbox's own scenes (geolocation, scan timing, HF track, engagement)

Tacview shows objects in 3-D: platforms, emitters, beams, lock lines, labels and messages on a
timeline. It does not show plots, so coverage maps and spectra stay with Matplotlib.
"""

from .acmi import Recording, read_acmi
from .host import DEFAULT_PORT, TacviewHost, serve

__all__ = ["Recording", "read_acmi", "TacviewHost", "serve", "DEFAULT_PORT"]
