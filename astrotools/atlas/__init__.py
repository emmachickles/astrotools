"""ATLAS utilities."""

from .bls import get_bls_stats, get_catalog, get_period, load_catalog
from .config import atlas_base_dir, atlas_data_path, iter_lightcurve_files
from .lightcurves import (
    ATLAS_COLS,
    WD_COLS,
    choose_random_lightcurve,
    count_lightcurves,
    lightcurve_path,
    list_lightcurve_files,
    load_lightcurve,
    plot_lightcurve,
)
from .paths import bls_path, data_path, lc_path, tess_bls_path
from .photometry import (
    ATLAS_ZP_MAG,
    mag_to_ujy,
    ujy_to_mag,
    ujy_to_upperlimit_mag,
)
from .preprocessing import clip_iqr, preprocess_atlas_lc, preprocess_atlas_lc_hdf5
from .quality import CutResult, apply_quality_cuts, format_attrition
from .reductions import per_source_mad

__all__ = [
    "ATLAS_COLS",
    "ATLAS_ZP_MAG",
    "CutResult",
    "WD_COLS",
    "apply_quality_cuts",
    "atlas_base_dir",
    "atlas_data_path",
    "bls_path",
    "choose_random_lightcurve",
    "clip_iqr",
    "count_lightcurves",
    "data_path",
    "format_attrition",
    "get_bls_stats",
    "get_catalog",
    "get_period",
    "iter_lightcurve_files",
    "lc_path",
    "lightcurve_path",
    "list_lightcurve_files",
    "load_catalog",
    "load_lightcurve",
    "mag_to_ujy",
    "per_source_mad",
    "plot_lightcurve",
    "preprocess_atlas_lc",
    "preprocess_atlas_lc_hdf5",
    "tess_bls_path",
    "ujy_to_mag",
    "ujy_to_upperlimit_mag",
]
