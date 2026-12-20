"""Data for the live 3D demo: a chart sheet with real relief, and the toolbox's scenes written as JSON for the web page.

The page (``docs/demo``) only draws; every number on it is computed here from a fixed seed.
``ew-toolbox web-data`` rebuilds the files the page loads.
"""

from .chart import STRAIT, Chart, fetch_terrain
from .scenes import hunt, run, sar, scan, write_scenes
from .wide import PACIFIC, WideSheet

__all__ = ["Chart", "STRAIT", "PACIFIC", "WideSheet", "fetch_terrain", "hunt", "scan", "run", "sar", "write_scenes"]
