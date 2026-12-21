"""Ships in sea clutter: K and generalized-gamma clutter, CFAR thresholds and an extended double-threshold detector."""

from .core import (
    EDT,
    GGD,
    binary_pfa,
    ca_alpha,
    ca_cfar,
    edt_detect,
    ggd_fit,
    k_clutter,
    k_pfa,
    k_threshold,
    os_alpha,
    os_cfar,
)

__all__ = ["EDT", "GGD", "binary_pfa", "ca_alpha", "ca_cfar", "edt_detect", "ggd_fit", "k_clutter", "k_pfa",
           "k_threshold", "os_alpha", "os_cfar"]
