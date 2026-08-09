"""Broadband photometric SED helpers (Vizier cone search + blackbody fit).

Pulls catalog photometry from a handful of public surveys via
``astroquery.vizier``, converts to f_lambda at each band's effective
wavelength, and provides a tiny blackbody-fit utility for first-order
effective-temperature estimates.

We intentionally use a blackbody — not Koester DA atmospheres — for
this initial Teff fit because:
  * the photometric bands are broadband (10s-100s of nm wide), so the
    Balmer absorption is averaged over the bandpass and the SED shape
    is close to Planckian for hot DAs;
  * blackbody is template-free, robust, and gives the right answer to
    ~10% on Teff which is sufficient to set ETC-grid templates.

For science-quality fits use astrotools.spectral.fit_teff_logg_grid
against the Koester / Tremblay templates with a proper SED + spectrum
joint analysis.

Cached results live under ``~/.astrotools/cache/sed/``.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass

import numpy as np

DEFAULT_CACHE = os.path.expanduser("~/.astrotools/cache/sed")


# Effective wavelengths (Å) and AB-mag→f_nu zero points for each band we use.
# Effective wavelengths are SVO-filter-service values, rounded.
# Catalogs that report AB mags need no zero-point shift for the f_nu calc;
# Vega-mag systems (2MASS, WISE) require a Vega→AB shift listed below.
BANDS = {
    # Gaia DR3 (Vega-ish; we treat as AB to first order — small offsets <0.1 mag for hot WDs)
    "Gaia_BP": dict(lam_aa=5040.0, vega_ab=0.0),
    "Gaia_G":  dict(lam_aa=6230.0, vega_ab=0.0),
    "Gaia_RP": dict(lam_aa=7790.0, vega_ab=0.0),
    # PanSTARRS DR2 (AB)
    "PS1_g":   dict(lam_aa=4810.0, vega_ab=0.0),
    "PS1_r":   dict(lam_aa=6170.0, vega_ab=0.0),
    "PS1_i":   dict(lam_aa=7520.0, vega_ab=0.0),
    "PS1_z":   dict(lam_aa=8660.0, vega_ab=0.0),
    "PS1_y":   dict(lam_aa=9620.0, vega_ab=0.0),
    # 2MASS (Vega → AB offsets from Blanton & Roweis 2007)
    "2MASS_J": dict(lam_aa=12350.0, vega_ab=0.91),
    "2MASS_H": dict(lam_aa=16620.0, vega_ab=1.39),
    "2MASS_K": dict(lam_aa=21590.0, vega_ab=1.85),
    # AllWISE (Vega → AB offsets)
    "WISE_W1": dict(lam_aa=33526.0, vega_ab=2.699),
    "WISE_W2": dict(lam_aa=46028.0, vega_ab=3.339),
}


@dataclass
class SEDPoint:
    band: str
    lam_aa: float       # effective wavelength
    f_lambda: float     # erg/s/cm^2/Å
    f_lambda_err: float # 1σ
    mag_AB: float       # AB magnitude
    mag_err: float      # 1σ
    source: str         # catalog name


def _cache_path(name: str, ra: float, dec: float, cache_dir: str) -> str:
    safe = name.replace(" ", "_")
    return os.path.join(cache_dir, f"sed_{safe}_{ra:.5f}_{dec:+.5f}.npz")


def ab_to_flambda(mag_AB: float, mag_err: float, lam_aa: float
                  ) -> tuple[float, float]:
    """Convert AB magnitude to f_lambda (erg/s/cm^2/Å)."""
    f_nu = 10 ** (-0.4 * (mag_AB + 48.6))           # erg/s/cm^2/Hz
    c_aa_per_s = 2.998e18                             # Å/s
    f_lam = f_nu * c_aa_per_s / lam_aa ** 2
    f_lam_err = f_lam * 0.4 * np.log(10) * mag_err
    return f_lam, f_lam_err


def query_vizier_photometry(ra: float, dec: float, radius_arcsec: float = 3.0
                            ) -> list[SEDPoint]:
    """Cone search via astroquery.vizier; collect photometry rows.

    Returns a list of SEDPoint objects.  Robust to missing surveys —
    catalogues that don't return any rows are silently skipped.
    """
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    warnings.filterwarnings("ignore")
    from astroquery.vizier import Vizier

    Vizier.ROW_LIMIT = 5
    coord = SkyCoord(ra, dec, unit=(u.deg, u.deg), frame="icrs")
    radius = radius_arcsec * u.arcsec
    out: list[SEDPoint] = []

    # PanSTARRS DR2
    try:
        res = Vizier.query_region(coord, radius=radius, catalog="II/349")
        if res:
            row = res[0][0]
            for ps_band, pscat_col in [("g", "gmag"), ("r", "rmag"),
                                        ("i", "imag"), ("z", "zmag"),
                                        ("y", "ymag")]:
                if pscat_col in row.colnames:
                    m = row[pscat_col]
                    e_col = "e_" + pscat_col
                    em = row[e_col] if e_col in row.colnames else 0.05
                    if m is None or hasattr(m, 'mask') and m.mask:
                        continue
                    band = f"PS1_{ps_band}"
                    info = BANDS[band]
                    f_lam, f_lam_err = ab_to_flambda(
                        float(m), float(em) if em else 0.05, info["lam_aa"])
                    out.append(SEDPoint(band, info["lam_aa"], f_lam, f_lam_err,
                                         float(m), float(em) if em else 0.05,
                                         "PanSTARRS DR2"))
    except Exception as e:
        warnings.warn(f"PanSTARRS query failed: {e}")

    # Gaia DR3
    try:
        res = Vizier.query_region(coord, radius=radius, catalog="I/355")
        if res:
            row = res[0][0]
            for ga_band, col in [("BP", "BPmag"), ("G", "Gmag"),
                                  ("RP", "RPmag")]:
                if col in row.colnames:
                    m = row[col]
                    e_col = "e_" + col
                    em = row[e_col] if e_col in row.colnames else 0.02
                    if m is None or (hasattr(m, 'mask') and m.mask):
                        continue
                    band = f"Gaia_{ga_band}"
                    info = BANDS[band]
                    m_AB = float(m) + info["vega_ab"]
                    f_lam, f_lam_err = ab_to_flambda(
                        m_AB, float(em) if em else 0.02, info["lam_aa"])
                    out.append(SEDPoint(band, info["lam_aa"], f_lam, f_lam_err,
                                         m_AB, float(em) if em else 0.02,
                                         "Gaia DR3"))
    except Exception as e:
        warnings.warn(f"Gaia query failed: {e}")

    # 2MASS
    try:
        res = Vizier.query_region(coord, radius=radius, catalog="II/246")
        if res:
            row = res[0][0]
            for tm_band, col in [("J", "Jmag"), ("H", "Hmag"), ("K", "Kmag")]:
                if col in row.colnames:
                    m = row[col]
                    e_col = "e_" + col
                    em = row[e_col] if e_col in row.colnames else 0.03
                    if m is None or (hasattr(m, 'mask') and m.mask):
                        continue
                    band = f"2MASS_{tm_band}"
                    info = BANDS[band]
                    m_AB = float(m) + info["vega_ab"]
                    f_lam, f_lam_err = ab_to_flambda(
                        m_AB, float(em) if em else 0.03, info["lam_aa"])
                    out.append(SEDPoint(band, info["lam_aa"], f_lam, f_lam_err,
                                         m_AB, float(em) if em else 0.03,
                                         "2MASS"))
    except Exception as e:
        warnings.warn(f"2MASS query failed: {e}")

    # AllWISE
    try:
        res = Vizier.query_region(coord, radius=radius, catalog="II/328/allwise")
        if res:
            row = res[0][0]
            for w_band, col in [("W1", "W1mag"), ("W2", "W2mag")]:
                if col in row.colnames:
                    m = row[col]
                    e_col = "e_" + col
                    em = row[e_col] if e_col in row.colnames else 0.05
                    if m is None or (hasattr(m, 'mask') and m.mask):
                        continue
                    band = f"WISE_{w_band}"
                    info = BANDS[band]
                    m_AB = float(m) + info["vega_ab"]
                    f_lam, f_lam_err = ab_to_flambda(
                        m_AB, float(em) if em else 0.05, info["lam_aa"])
                    out.append(SEDPoint(band, info["lam_aa"], f_lam, f_lam_err,
                                         m_AB, float(em) if em else 0.05,
                                         "AllWISE"))
    except Exception as e:
        warnings.warn(f"AllWISE query failed: {e}")

    return out


def fit_blackbody(points: list[SEDPoint], teff_grid: np.ndarray | None = None
                  ) -> tuple[float, float, float]:
    """Fit a blackbody to f_lambda points; return (Teff_K, scale, chi2).

    The fit is a linear least-squares scale factor at each Teff in the grid;
    the best-fit Teff is the one that minimises chi2.  We don't fit Teff +
    scale jointly because a 1D scan is more robust and Teff is nonlinear.
    """
    if not points:
        return float("nan"), float("nan"), float("nan")

    teff_grid = teff_grid if teff_grid is not None else np.geomspace(2500, 80000, 200)
    h = 6.626e-27; k = 1.381e-16; c = 2.998e10
    lam_cm = np.array([p.lam_aa * 1e-8 for p in points])
    f = np.array([p.f_lambda for p in points])
    fe = np.array([max(p.f_lambda_err, p.f_lambda * 0.05) for p in points])

    best_chi2 = np.inf
    best_teff = teff_grid[0]
    best_scale = 1.0
    for T in teff_grid:
        x = h * c / (lam_cm * k * T)
        b_lambda = (2 * h * c ** 2 / lam_cm ** 5) / (np.exp(np.clip(x, 0, 700)) - 1.0)
        # b_lambda in erg/s/cm^2/cm/sr — units don't matter, scale absorbs them.
        # Convert to per-Å: 1 cm = 1e8 Å → divide by 1e8
        b_lambda_per_A = b_lambda / 1e8
        # weighted scale that minimises chi2: scale = Σ(f * b / σ²) / Σ(b² / σ²)
        w = 1.0 / fe ** 2
        scale = float(np.sum(f * b_lambda_per_A * w) / np.sum(b_lambda_per_A ** 2 * w))
        if scale <= 0:
            continue
        chi2 = float(np.sum(((f - scale * b_lambda_per_A) / fe) ** 2))
        if chi2 < best_chi2:
            best_chi2 = chi2
            best_teff = float(T)
            best_scale = scale
    return best_teff, best_scale, best_chi2


def blackbody_flambda(wave_aa: np.ndarray, T_K: float, scale: float = 1.0
                       ) -> np.ndarray:
    h = 6.626e-27; k = 1.381e-16; c = 2.998e10
    lam_cm = wave_aa * 1e-8
    x = h * c / (lam_cm * k * T_K)
    b_lambda = (2 * h * c ** 2 / lam_cm ** 5) / (np.exp(np.clip(x, 0, 700)) - 1.0)
    return scale * b_lambda / 1e8
