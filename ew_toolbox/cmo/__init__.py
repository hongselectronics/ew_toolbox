"""A live link to Command: Modern Operations (the Steam edition) for the spectrum analyzer.

* ``lua/`` - the scripts that run inside CMO: ``ewtb_install.lua`` adds an event that runs
  ``ewtb_snap.lua`` every second, which writes a snapshot of the scenario into ``ImportExport/ewtb_live.inst``
* :mod:`.bridge` - finds, reads and parses those snapshots, and copies the scripts into CMO's Lua folder
* :mod:`.live` - turns snapshots into the analyzer's scene, with generic emitters for CMO's sensors
* :mod:`.server` - serves the analyzer on this computer with the live scene (``ew-toolbox cmo-live``)
"""

from .bridge import DEFAULT_CMO, Snapshot, inst_path, install, parse, read_inst, watch
from .live import LiveScene, emitter_params, sensor_class

__all__ = ["DEFAULT_CMO", "Snapshot", "install", "inst_path", "parse", "read_inst", "watch", "LiveScene", "emitter_params", "sensor_class"]
