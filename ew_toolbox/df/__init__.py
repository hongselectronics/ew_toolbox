"""Direction finding: arrays, bearing estimators, accuracy bounds and recorded multichannel IQ.

Written for phase-coherent receivers such as a KrakenSDR (five channels) or a two-channel USRP:
simulate a scene with :mod:`.simulate`, or read a recording with :mod:`.files`, then estimate bearings
with :mod:`.estimate`. Bearings are compass azimuths in radians, ready for
:class:`ew_toolbox.geoloc.observables.AOA`.
"""

from .arrays import Array, C, adcock, uca, uca_radius_for, ula
from .estimate import (
                       apply_calibration,
                       bartlett,
                       bearing,
                       calibrate,
                       capon,
                       count_sources,
                       covariance,
                       crb_rad,
                       interferometer,
                       music,
                       octantal_error_rad,
                       peaks,
                       smoothed_covariance,
                       watson_watt,
)
from .files import load_npy, load_rtl_u8, save_rtl_u8
from .simulate import Source, random_gains, snapshots

__all__ = ["C", "Array", "adcock", "uca", "uca_radius_for", "ula", "apply_calibration", "bartlett", "bearing",
           "calibrate", "capon", "count_sources", "covariance", "crb_rad", "interferometer", "music",
           "octantal_error_rad", "peaks", "smoothed_covariance", "watson_watt", "load_npy", "load_rtl_u8",
           "save_rtl_u8", "Source", "random_gains", "snapshots"]
