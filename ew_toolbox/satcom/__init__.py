"""Satellite communications: link budgets, rain, a transponder under uplink jamming, and finding the jammer.

* :mod:`.geometry` - geostationary satellites as seen from the ground, and their daily drift
* :mod:`.rain` - rain attenuation by Recommendations ITU-R P.838-3 and P.618-13
* :mod:`.link` - the link equation and a transparent transponder with a jammer on its uplink
* :mod:`.locate` - the jammer's position from the TDOA and FDOA between two satellites

Figures are in :mod:`.plots` and the worked scenes in :mod:`.demos`, both imported on demand.
"""

from .geometry import GEO_RADIUS_M, GeoSatellite, geo_ecef, look_angles
from .link import (
    BentPipe,
    Jammer,
    LinkResult,
    cn0_dbhz,
    combine_db,
    dish_beamwidth_deg,
    dish_gain_dbi,
    fspl_db,
    g_over_t_dbk,
    qpsk_ber,
    tolerable_js_db,
)
from .locate import calibrated, ephemeris_bias_km, jammer_scene, locate_jammer
from .rain import rain_attenuation_db, rain_coefficients, specific_attenuation

__all__ = ["GEO_RADIUS_M", "GeoSatellite", "geo_ecef", "look_angles", "BentPipe", "Jammer", "LinkResult", "cn0_dbhz",
           "combine_db", "dish_beamwidth_deg", "dish_gain_dbi", "fspl_db", "g_over_t_dbk", "qpsk_ber", "tolerable_js_db",
           "calibrated", "ephemeris_bias_km", "jammer_scene", "locate_jammer", "rain_attenuation_db",
           "rain_coefficients", "specific_attenuation"]
