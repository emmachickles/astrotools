"""Spatial crowding / blend diagnostics from Gaia catalog positions.

All metrics here depend only on (ra, dec, target_G) + the Gaia EDR3
source catalog. They are independent of any target light curve, so they
stay valid for steady blends as well as variable ones — a property
our PSF-residual-based ``blend_spearman_rho`` does not have.

Expected validation signatures:

- An ATLAS WD sitting at the photometric noise floor should have either
  no Gaia neighbor within the PSF radius, or only neighbors ≳ 2 mag
  fainter → ``flux_contam_ratio ≲ 0.1``, ``delta_G_brightest > +2``.
- A high-MAD source is expected (per the chi_n diagnostic) to have at
  least one close neighbor of comparable or brighter G →
  ``flux_contam_ratio`` ≳ 0.3, often ``delta_G_brightest < 0``.

Future extension: multiply each neighbor's flux by a PSF response
``P(r)`` evaluated at its separation. For a first pass we use a flat
aperture (``P(r) = 1 for r < r_ap, 0 otherwise``), which is the CROWDSAP
convention used by SPOC/TGLC for TESS.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits

#: Default directory of per-dec-slice Gaia EDR3 FITS files.
GAIA_EDR3_DIR = Path("/data/gaia/edr3_source")

# Cache of loaded dec-slice data so repeated calls in the same dec bin
# don't reload the file.
_DEC_SLICE_CACHE: dict[Path, dict] = {}


def _dec_slice_path(dec: float, gaia_dir: Path = GAIA_EDR3_DIR) -> Optional[Path]:
    """Find the Gaia EDR3 dec-slice file covering *dec*. Filenames look like
    ``gaia_edr3_dec_+000_+010.fits`` (10° bins, signed 3-digit padded)."""
    for p in sorted(gaia_dir.glob("gaia_edr3_dec_*.fits")):
        parts = p.stem.split("_")
        try:
            lo, hi = int(parts[-2]), int(parts[-1])
        except ValueError:
            continue
        if lo <= dec < hi:
            return p
    return None


def _load_dec_slice(path: Path) -> dict:
    if path in _DEC_SLICE_CACHE:
        return _DEC_SLICE_CACHE[path]
    t = fits.open(path)[1].data
    _DEC_SLICE_CACHE[path] = {
        "source_id": np.asarray(t["source_id"], dtype=np.int64),
        "ra":        np.asarray(t["ra"], dtype=np.float64),
        "dec":       np.asarray(t["dec"], dtype=np.float64),
        "G":         np.asarray(t["phot_g_mean_mag"], dtype=np.float32),
    }
    return _DEC_SLICE_CACHE[path]


def get_gaia_neighbors(
    ra: float,
    dec: float,
    radius_arcsec: float = 20.0,
    gaia_dir: Path = GAIA_EDR3_DIR,
) -> Optional[dict]:
    """Return Gaia EDR3 sources within ``radius_arcsec`` of (ra, dec).

    Returns
    -------
    dict or None
        Keys: ``source_id, ra, dec, G, sep_arcsec``. ``None`` if no
        dec-slice file covers the target. Empty arrays if no neighbor
        lies within the radius.
    """
    path = _dec_slice_path(dec, gaia_dir=gaia_dir)
    if path is None:
        return None
    data = _load_dec_slice(path)

    cos_dec = max(math.cos(math.radians(dec)), 0.1)
    box_deg = 2.0 * radius_arcsec / 3600.0
    m = (np.abs(data["dec"] - dec) < box_deg) & \
        (np.abs(data["ra"]  - ra)  * cos_dec < box_deg)
    if not m.any():
        return {"source_id": np.array([], dtype=np.int64),
                "ra": np.array([]), "dec": np.array([]),
                "G": np.array([]), "sep_arcsec": np.array([])}

    coo_target = SkyCoord(ra * u.deg, dec * u.deg)
    coo_cand = SkyCoord(data["ra"][m] * u.deg, data["dec"][m] * u.deg)
    sep = coo_target.separation(coo_cand).to(u.arcsec).value
    keep = sep < radius_arcsec
    return {
        "source_id":  data["source_id"][m][keep],
        "ra":         data["ra"][m][keep],
        "dec":        data["dec"][m][keep],
        "G":          data["G"][m][keep],
        "sep_arcsec": sep[keep],
    }


def compute_gaia_blend_flag(
    ra: float,
    dec: float,
    target_G: float,
    radius_arcsec: float,
    gaia_dir: Path = GAIA_EDR3_DIR,
    self_match_arcsec: float = 0.3,
) -> Optional[dict]:
    """Spatial-only blend-contamination flag for a single target.

    Performs a cone search against the Gaia EDR3 catalog, excludes the
    target itself (anything within ``self_match_arcsec``), and reports:

    - ``delta_G_brightest``: ``G_brightest_neighbor − target_G``.
      Negative values indicate a neighbor brighter than the target
      inside the aperture (catastrophic blend).
    - ``flux_contam_ratio``: sum over neighbors of ``10**((G_t − G_i)/2.5)``
      in a flat aperture of radius ``radius_arcsec``. Ratio of expected
      neighbor flux to target flux. 1 − 1/(1 + ratio) equals the fraction
      of aperture flux that comes from neighbors (≈ 1 − CROWDSAP).
    - ``n_neighbors_within``: number of Gaia sources (excluding self)
      inside the aperture with finite G.

    Parameters
    ----------
    ra, dec : float
        Target ICRS coordinates in degrees.
    target_G : float
        Target's Gaia G magnitude (used for the flux ratio).
    radius_arcsec : float
        Aperture radius. Use 3.7 for ATLAS (~2 pixels × 1.86"/pix), 21
        for a single TESS pixel, or 42 for a 2×2 TESS aperture.
    gaia_dir : Path, optional
        Override for the Gaia EDR3 dec-slice directory.
    self_match_arcsec : float, optional
        Separation below which a Gaia source is treated as the target
        itself and excluded from the neighbor list.

    Returns
    -------
    dict or None
        ``None`` if the dec-slice file is unavailable; otherwise a dict
        with the three metrics above plus ``n_neighbors_within``.
    """
    nbrs = get_gaia_neighbors(ra, dec, radius_arcsec, gaia_dir=gaia_dir)
    if nbrs is None:
        return None
    sep = nbrs["sep_arcsec"]
    g = nbrs["G"]
    is_self = sep < self_match_arcsec
    is_valid = np.isfinite(g) & (~is_self)
    g_nbr = g[is_valid]

    if len(g_nbr) == 0:
        return {
            "delta_G_brightest": float("inf"),
            "flux_contam_ratio": 0.0,
            "n_neighbors_within": 0,
        }

    delta_G_brightest = float(np.min(g_nbr) - target_G)
    # Flux ratio: each neighbor's flux relative to target, summed.
    # F_i / F_t = 10 ** ((G_t - G_i)/2.5).
    flux_ratio = float(np.sum(10.0 ** ((target_G - g_nbr.astype(float)) / 2.5)))
    return {
        "delta_G_brightest": delta_G_brightest,
        "flux_contam_ratio": flux_ratio,
        "n_neighbors_within": int(len(g_nbr)),
    }
