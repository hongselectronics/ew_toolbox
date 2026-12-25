"""A mock spectrum analyzer: what each receiver in a scenario would show, swept or in real time.

* :mod:`.scene` - the emitters, receivers, timelines and path losses of the mission on the invented coast
* :mod:`.core` - the reference model that turns a scene into traces (the browser view is a port of it)
* :mod:`.page` - writes the browser view's data, or the whole view as one HTML file
"""

from .core import View, auto_sweep_s, rt_rbw
from .scene import LIBRARY, RECEIVERS, mission_scene

__all__ = ["View", "auto_sweep_s", "rt_rbw", "LIBRARY", "RECEIVERS", "mission_scene"]
