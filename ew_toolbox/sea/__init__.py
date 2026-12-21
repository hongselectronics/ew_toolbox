"""Propagation over the sea: reflection from a rough curved sea, evaporation ducts, and the parabolic equation.

* :mod:`.surface` - sea-water permittivity, Fresnel reflection, roughness from the wind, shadowing
* :mod:`.rays` - two and three rays on a curved Earth, smooth-earth diffraction, small-scale fading
* :mod:`.refractivity` - modified-refractivity profiles: standard air, evaporation and surface ducts
* :mod:`.pe` - split-step parabolic equation: coverage on a range-height grid from any profile
* :mod:`.demos` - the scenes behind ``sea-link``, ``sea-coverage`` and ``sea-fading``

See ``docs/sea.md``.
"""

from .pe import Coverage, solve
from .rays import SeaPath, geometry, horizon_m, path_loss_db, propagation_factor_db, smooth_earth_db
from .refractivity import evaporation, standard, surface_duct, trapped_cutoff_hz
from .surface import reflection, roughness, sea_permittivity, shadowing

__all__ = ["Coverage", "SeaPath", "evaporation", "geometry", "horizon_m", "path_loss_db", "propagation_factor_db",
           "reflection", "roughness", "sea_permittivity", "shadowing", "smooth_earth_db", "solve", "standard",
           "surface_duct", "trapped_cutoff_hz"]
