"""On-sky image cutouts via the CDS Aladin HiPS service (hips2fits).

Wraps ``astroquery.hips2fits`` for the common case of grabbing a small
RGB cutout around a target position for proposal-quality verification
plots.

Surveys we use:
- ``CDS/P/PanSTARRS/DR1/color-i-r-g``: deepest northern coverage
  (Dec > -30°)
- ``CDS/P/DSS2/color``: all-sky DSS2 (Red+Blue) — fallback for far-south
  targets that PanSTARRS misses

Returned cutouts are RGBA numpy arrays (uint8), ready for
``matplotlib.pyplot.imshow``.

Cached results live under ``~/.astrotools/cache/cutout/``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

DEFAULT_CACHE = os.path.expanduser("~/.astrotools/cache/cutout")
DEFAULT_HIPS = "CDS/P/PanSTARRS/DR1/color-i-r-g"
DEFAULT_FALLBACK_HIPS = "CDS/P/DSS2/color"


@dataclass
class Cutout:
    image: np.ndarray   # (H, W, 3 or 4) uint8
    ra: float           # deg, image centre
    dec: float
    fov_arcsec: float
    survey: str
    pixscale_arcsec: float


def _cache_path(ra, dec, fov_arcsec, hips, cache_dir):
    safe_hips = hips.replace("/", "_")
    name = f"cutout_{ra:.5f}_{dec:+.5f}_fov{fov_arcsec:.0f}_{safe_hips}.npy"
    return os.path.join(cache_dir, name)


def grab_cutout(
    ra: float,
    dec: float,
    fov_arcsec: float = 120.0,
    n_pix: int = 300,
    hips: str = DEFAULT_HIPS,
    fallback_hips: str | None = DEFAULT_FALLBACK_HIPS,
    cache_dir: str | None = None,
    refresh: bool = False,
    timeout: float = 60.0,
) -> Cutout:
    """Fetch an RGBA on-sky cutout via Aladin hips2fits.

    Parameters
    ----------
    ra, dec : float
        Centre position in degrees (ICRS).
    fov_arcsec : float
        Field of view in arcseconds (square).
    n_pix : int
        Pixel size of the returned image (square).
    hips : str
        HiPS survey identifier; default PanSTARRS DR1 colour.
    fallback_hips : str, optional
        If the primary survey returns a blank/empty cutout (typical for
        targets outside its sky coverage), retry with this survey.

    Returns
    -------
    Cutout
        ``image`` is a (n_pix, n_pix, 4) RGBA uint8 array.
    """
    import warnings
    warnings.filterwarnings("ignore")
    import astropy.units as u
    from astroquery.hips2fits import hips2fits

    cache_dir = cache_dir or DEFAULT_CACHE
    os.makedirs(cache_dir, exist_ok=True)
    path = _cache_path(ra, dec, fov_arcsec, hips, cache_dir)

    if (not refresh) and os.path.isfile(path):
        img = np.load(path)
        return Cutout(image=img, ra=ra, dec=dec, fov_arcsec=fov_arcsec,
                      survey=hips, pixscale_arcsec=fov_arcsec / n_pix)

    def _query(h):
        return hips2fits.query(
            hips=h,
            ra=ra * u.deg, dec=dec * u.deg,
            fov=fov_arcsec * u.arcsec,
            width=n_pix, height=n_pix,
            projection="TAN", coordsys="icrs",
            format="png",
        )

    img = _query(hips)
    survey_used = hips
    # Fall back if the image is essentially blank (no signal, e.g. outside
    # PanSTARRS footprint)
    if fallback_hips and (np.nanmax(img) < 5 or np.std(img.astype(float)) < 1.0):
        try:
            img = _query(fallback_hips)
            survey_used = fallback_hips
        except Exception:
            pass

    np.save(path, img)
    return Cutout(image=img, ra=ra, dec=dec, fov_arcsec=fov_arcsec,
                  survey=survey_used, pixscale_arcsec=fov_arcsec / n_pix)
