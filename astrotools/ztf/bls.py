"""ZTF Box-Least-Squares catalog access (Burdge et al. Bulk_LS pipeline).

The canonical BLS catalog lives at::

    /mnt/hypernova/ztf/catalogs/box_least_squares/

with one ``.result`` file per (field, ccd, quad).  Each file is a
24-column whitespace-separated table; the columns are listed in
``BLS_COLUMNS`` below.  A sister Lomb-Scargle catalog
(``/mnt/hypernova/ztf/catalogs/lomb_scargle/``) shares the directory
structure but uses ``LS_COLUMNS`` (13 columns).

Two entry points:

- ``load_catalog(catalog_dir)`` — read all ``.result`` files into a
  pandas DataFrame.  Slow but exhaustive; auto-detects column schema.
- ``lookup_period(ra, dec)`` — fast field-aware lookup that opens only
  the ``.result`` files covering the target position.  Returns the
  catalog row (period, RA, Dec, ID, BLS power, snr, ...) and the
  positional offset in arcsec from the queried (RA, Dec) to the
  nearest catalog entry.

Both ported from ``~/projects/ztf-ssl-transformer/scripts/ztf_tools.py``.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .fields import get_field_id

DEFAULT_BLS_DIR = "/mnt/hypernova/ztf/catalogs/box_least_squares"
DEFAULT_LS_DIR = "/mnt/hypernova/ztf/catalogs/lomb_scargle"


LS_COLUMNS = [
    "ra", "dec", "ps_id", "period", "significance",
    "significance_half", "significance_twice",
    "mad", "variance", "skew", "kurtosis",
    "ref_flux_flag", "ref_flux",
]

BLS_COLUMNS = [
    "ra", "dec", "ps_id", "period", "bls_power",
    "depth", "depth_err", "depth_odd", "depth_odd_err",
    "depth_even", "depth_even_err", "depth_half", "depth_half_err",
    "depth_phased", "depth_phased_err",
    "harmonic_amplitude", "harmonic_delta_logL",
    "n_transits", "n_points_transit", "transit_duration",
    "mid_transit_time", "out_of_eclipse_scatter", "snr",
    "min_time",
]

_COL_SCHEMAS = {
    len(LS_COLUMNS): LS_COLUMNS,
    len(BLS_COLUMNS): BLS_COLUMNS,
}


@dataclass
class CatalogMatch:
    """One BLS/LS catalog row matched to a queried (RA, Dec)."""
    ra: float
    dec: float
    ps_id: float
    period_days: float
    period_minutes: float
    significance: float    # significance for LS, bls_power for BLS
    snr: float | None      # only present in BLS catalog
    offset_arcsec: float
    field: int
    ccd: int
    quad: int
    catalog: str           # 'BLS' or 'LS'
    raw_row: pd.Series     # full catalog row


def _significance_col(df: pd.DataFrame) -> str:
    if "significance" in df.columns:
        return "significance"
    if "bls_power" in df.columns:
        return "bls_power"
    raise ValueError("DataFrame has no 'significance' or 'bls_power' column")


def _detect_schema(filepath: str) -> list[str] | None:
    try:
        first = pd.read_csv(filepath, sep=r"\s+", header=None, nrows=1)
    except Exception:
        return None
    return _COL_SCHEMAS.get(first.shape[1])


def load_catalog(
    catalog_dir: str = DEFAULT_BLS_DIR,
    max_files: int | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Load all ``.result`` files from a catalog directory.

    Column names are auto-detected (13 cols ⇒ Lomb-Scargle, 24 cols ⇒ BLS).

    Parameters
    ----------
    catalog_dir : str
        Path to the ``.result`` directory.  Default is the BLS catalog.
    max_files : int, optional
        If set, sample this many files (random) instead of all 48k.  Useful
        for prototyping when the full catalog is overkill.
    seed : int
        Seed for the random sampling.

    Returns
    -------
    pandas.DataFrame
        Concatenated catalog.  Empty DataFrame if no files match.
    """
    files = sorted(glob.glob(os.path.join(catalog_dir, "*.result")))
    if max_files is not None and max_files < len(files):
        rng = np.random.default_rng(seed)
        files = list(rng.choice(files, size=max_files, replace=False))

    col_names = None
    for f in files:
        col_names = _detect_schema(f)
        if col_names is not None:
            break
    if col_names is None:
        return pd.DataFrame()

    frames = []
    for f in files:
        try:
            df = pd.read_csv(f, sep=r"\s+", header=None, names=col_names)
            frames.append(df)
        except Exception:
            pass
    if not frames:
        return pd.DataFrame(columns=col_names)
    return pd.concat(frames, ignore_index=True)


def lookup_period(
    ra: float,
    dec: float,
    catalog_dir: str = DEFAULT_BLS_DIR,
    match_radius_arcsec: float = 2.0,
) -> CatalogMatch:
    """Field-aware lookup of the BLS/LS catalog at a given position.

    Opens only the ``.result`` files for the (field, ccd, quad) that cover
    ``(ra, dec)``, then finds the nearest catalog entry within
    ``match_radius_arcsec``.  Much faster than ``load_catalog`` for
    one-target queries.

    Parameters
    ----------
    ra, dec : float
        Source position in degrees.
    catalog_dir : str
        Catalog directory; default is the BLS catalog.
    match_radius_arcsec : float
        Maximum offset from queried position for a valid match.

    Returns
    -------
    CatalogMatch
        Catalog row + position offset.

    Raises
    ------
    ValueError
        If no field covers the queried position, no .result files exist
        for the covering fields, or no entry is within
        ``match_radius_arcsec``.
    """
    field_ccd_quads = get_field_id(ra, dec)
    if not field_ccd_quads:
        raise ValueError(f"No ZTF field covers (ra={ra}, dec={dec})")

    col_names = None
    for field, ccd, quad in field_ccd_quads:
        path = os.path.join(catalog_dir,
                            f"{int(field):04d}_{int(ccd):02d}_{int(quad)}.result")
        if not os.path.exists(path):
            continue
        col_names = _detect_schema(path)
        if col_names is not None:
            break
    if col_names is None:
        raise ValueError(f"No .result files found for fields covering "
                         f"(ra={ra}, dec={dec}); searched {len(field_ccd_quads)} fields")

    catalog_label = "BLS" if "bls_power" in col_names else "LS"

    best_match = None
    best_dist = np.inf
    best_field = best_ccd = best_quad = None
    cos_dec = np.cos(np.deg2rad(dec))

    for field, ccd, quad in field_ccd_quads:
        path = os.path.join(catalog_dir,
                            f"{int(field):04d}_{int(ccd):02d}_{int(quad)}.result")
        if not os.path.exists(path):
            continue
        try:
            df = pd.read_csv(path, sep=r"\s+", header=None, names=col_names)
        except Exception:
            continue
        dist_deg = np.sqrt(((df["ra"] - ra) * cos_dec) ** 2
                           + (df["dec"] - dec) ** 2)
        idx = dist_deg.idxmin()
        if dist_deg[idx] < best_dist:
            best_dist = float(dist_deg[idx])
            best_match = df.loc[idx]
            best_field, best_ccd, best_quad = field, ccd, quad

    offset_arcsec = best_dist * 3600.0
    if best_match is None or offset_arcsec > match_radius_arcsec:
        raise ValueError(
            f"No {catalog_label} catalog entry within "
            f"{match_radius_arcsec:.1f}\" of (ra={ra}, dec={dec})"
            f" — closest was {offset_arcsec:.2f}\""
            if best_match is not None
            else f"No catalog entries at all for fields covering (ra, dec)"
        )

    sig_col = _significance_col(pd.DataFrame([best_match]))
    return CatalogMatch(
        ra=float(best_match["ra"]),
        dec=float(best_match["dec"]),
        ps_id=float(best_match["ps_id"]),
        period_days=float(best_match["period"]),
        period_minutes=float(best_match["period"]) * 1440.0,
        significance=float(best_match[sig_col]),
        snr=float(best_match["snr"]) if "snr" in best_match.index else None,
        offset_arcsec=offset_arcsec,
        field=int(best_field), ccd=int(best_ccd), quad=int(best_quad),
        catalog=catalog_label,
        raw_row=best_match,
    )
