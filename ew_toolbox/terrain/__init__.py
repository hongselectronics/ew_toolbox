"""Terrain between two antennas: elevation grids, path profiles, line of sight, knife-edge loss, viewsheds.

The model is in :mod:`.model`; figures are in :mod:`.plots` and imported on demand.
"""

from .model import (
    Clearance,
    Terrain,
    Viewshed,
    clearance,
    destination,
    distance_bearing,
    knife_edge_loss_db,
    line_of_sight,
    load_hgt,
    profile,
    radio_horizon_km,
    save_hgt,
    synthetic,
    viewshed,
)

__all__ = ["Clearance", "Terrain", "Viewshed", "clearance", "destination", "distance_bearing", "knife_edge_loss_db",
           "line_of_sight", "load_hgt", "profile", "radio_horizon_km", "save_hgt", "synthetic", "viewshed"]
