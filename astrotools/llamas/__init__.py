"""LLAMAS IFU spectroscopy helpers (Magellan Baade)."""

from .rss import (
    ARM_LIM_AA,
    RSSArm,
    load_rss_arm,
    source_fibers,
    source_spectrum,
)
from .flatqa import assess_flat, assess_night, pick_flats, FlatQA, ChannelQA
from .rv import measure_epoch_rv, oi_zeropoint, oi_zeropoint_global, barycentric_kms, fit_line, STELLAR_LINES, OI_SKY
from .whitelight import offset_matched_whitelight
from .extract import robust_source_fiber, source_fibers_all_arms, coadd_source
from .fieldqa import (
    SKY_WINDOWS,
    continuum_level,
    dss_cutout,
    field_radec,
    hot_fibre_mask,
    smoothed_field,
)

__all__ = [
    "ARM_LIM_AA",
    "RSSArm",
    "load_rss_arm",
    "source_fibers",
    "source_spectrum",
    "offset_matched_whitelight",
    "robust_source_fiber",
    "source_fibers_all_arms",
    "coadd_source",
    "assess_flat",
    "assess_night",
    "pick_flats",
    "FlatQA",
    "ChannelQA",
    # field-level QA primitives (see fieldqa.py)
    "SKY_WINDOWS",
    "continuum_level",
    "dss_cutout",
    "field_radec",
    "hot_fibre_mask",
    "smoothed_field",
]
from . import calinventory  # noqa: F401
from . import results  # noqa: F401
from . import skysub  # noqa: F401
from . import coadd  # noqa: F401
