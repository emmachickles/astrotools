r"""Synthetic AM CVn / evolved-CV / period-bouncer source spectra.

These are toy templates intended for ETC and Bouchy-information
calculations on compact-binary targets where mass transfer has either
exhausted the donor's hydrogen envelope (AM CVn) or driven the system
through the CV period minimum so the donor is sub-stellar (period
bouncer / evolved CV).  In both regimes the optical spectrum is
dominated by an accretion disk plus the (white-dwarf) accretor
continuum; the donor itself is dark and contributes negligible flux at
visible wavelengths.

Physical regimes covered
------------------------
* **Short-period AM CVn** (P < ~25 min, e.g. HM Cnc-, V407 Vul-like
  ultracompacts): hot disk + accretor SED, Teff_eff ~ 35,000-50,000 K.
  He II 4686 is the strongest line and is broad (high accretion rate
  / inner-disk-dominated emission).  No hydrogen.
* **Long-period AM CVn** (~25-70 min; the bulk of the population
  surveyed by Solheim 2010; Carter et al.\ 2013, 2014; Levitan et al.\
  2015): cooler continuum (T~20,000-30,000 K), He I 4471/4922/5016/
  5876/6678/7065 emission, weaker He II 4686.  No hydrogen lines.
* **Evolved CV / period bouncer** (P ~ 70-90 min, near the CV period
  minimum; Knigge 2006; Patterson 2011; McAllister et al.\ 2017):
  hydrogen-rich donor that has evolved through P_min into a brown
  dwarf-like remnant.  Strong H Balmer (Hα-Hδ) emission from the disk,
  weak He I 5876/6678, cooler continuum (T~12,000-18,000 K).  In
  genuine bouncers a stellar Balmer absorption from the slowly
  accreting WD photosphere can sit underneath the disk emission.

In all three regimes the donor is dark — RV signals trace the WD
(and hot-spot / disk) motion, not the secondary.

The continuum uses the Koester (2010) DA pure-hydrogen LTE grid
(see `astrotools.spectral.koester`).  The DA grid is technically the
wrong atmosphere for an AM CVn (which is helium-dominated), but at the
hot continuum temperatures of interest the slope is set by the Rayleigh-
Jeans tail and the choice of metallicity has negligible impact on the
photon-noise-limited RV information content — which is all this module
is meant to feed.

This is intended for proposal-quality information-content estimates;
for science analysis use a real observed template.
"""

from __future__ import annotations

import numpy as np
import astropy.constants as const

from .koester import koester_flambda_at_g, load_koester


# Speed of light in km/s, derived from astropy constants.
_C_KMS = const.c.to("km/s").value


# (rest_wavelength_AA, peak_to_continuum_ratio, FWHM_AA)
DEFAULT_HE_LINES = [
    (4471.5, 2.0, 30.0),  # He I 4471
    (4685.7, 3.0, 35.0),  # He II 4686 (typically strongest)
    (4921.9, 1.5, 30.0),  # He I 4922
    (5015.7, 1.5, 30.0),  # He I 5016
    (5875.6, 2.5, 35.0),  # He I 5876
    (6678.2, 2.0, 30.0),  # He I 6678
    (7065.2, 1.5, 30.0),  # He I 7065
]


# ---------------------------------------------------------------------------
# Per-kind line catalogs (lambda_AA, peak/cont, FWHM in km/s, label)
# ---------------------------------------------------------------------------
#
# Calibrated to look qualitatively like:
#   - Solheim (2010) AM CVn review composites,
#   - Levitan et al. (2015) AM CVn spectroscopic survey,
#   - McAllister et al. (2017) and Patterson (2011) period-bouncer
#     compilations.
#
# These are NOT fits to any individual object — they are typical
# values designed to give realistic photon-noise-limited RV precision
# from ETC simulations.

LINES_AMCVN_SHORT = [
    # Hot, high-accretion: He II 4686 dominant and broad; weak He I.
    (4685.7, 4.0, 1500.0, "He II 4686"),
    (4471.5, 1.0, 1200.0, "He I 4471"),
    (5875.6, 1.0, 1200.0, "He I 5876"),
]

LINES_AMCVN_LONG = [
    # Classical AM CVn He emission ladder; He I dominant.
    (4471.5, 2.0,  800.0, "He I 4471"),
    (4685.7, 1.5,  800.0, "He II 4686"),
    (4921.9, 1.0,  800.0, "He I 4922"),
    (5015.7, 1.0,  800.0, "He I 5016"),
    (5875.6, 2.5,  800.0, "He I 5876"),
    (6678.2, 1.5,  800.0, "He I 6678"),
    (7065.2, 1.0,  800.0, "He I 7065"),
]

LINES_EVOLVED_CV = [
    # Hydrogen-rich donor / period bouncer disk emission.
    (6562.8, 3.0,  800.0, r"H$\alpha$"),
    (4861.3, 2.5,  800.0, r"H$\beta$"),
    (4340.5, 2.0,  800.0, r"H$\gamma$"),
    (4101.7, 1.5,  800.0, r"H$\delta$"),
    (5875.6, 1.2,  800.0, "He I 5876"),
    (6678.2, 1.0,  800.0, "He I 6678"),
]


KIND_CATALOG = {
    "amcvn_short":    LINES_AMCVN_SHORT,
    "amcvn_long":     LINES_AMCVN_LONG,
    "evolved_cv":     LINES_EVOLVED_CV,
    "period_bouncer": LINES_EVOLVED_CV,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def fwhm_kms_to_aa(fwhm_kms: float, lam0_aa: float) -> float:
    """Convert a FWHM in km/s to a FWHM in Å at rest wavelength `lam0_aa`."""
    return lam0_aa * fwhm_kms / _C_KMS


# Hydrogen Balmer line centres used when stripping intrinsic Koester DA
# photospheric absorption from "no-H" AM CVn templates.
_BALMER_LINES_AA = (
    (6562.8, 80.0),   # Hα — narrow at low Teff but width grows with logg
    (4861.3, 80.0),   # Hβ
    (4340.5, 70.0),   # Hγ
    (4101.7, 60.0),   # Hδ
    (3970.1, 50.0),   # Hε
)


def _suppress_balmer_absorption(wave_aa, flux):
    """Fill in Koester DA Balmer absorption cores with a smooth continuum.

    Real AM CVn spectra do not show hydrogen lines.  The Koester grid
    is a pure-H atmosphere, so we strip the line cores by replacing
    the flux within ±2σ of each Balmer centre with a value smoothly
    interpolated between the two wing edges (so the continuum is
    monotonic across the line).
    """
    flux_out = flux.copy()
    for lam0, half_aa in _BALMER_LINES_AA:
        if lam0 < wave_aa.min() or lam0 > wave_aa.max():
            continue
        # Wing anchor levels: median of the next halfwidth on either side.
        left_mask = (wave_aa >= lam0 - 2.0 * half_aa) & (
            wave_aa < lam0 - half_aa
        )
        right_mask = (wave_aa > lam0 + half_aa) & (
            wave_aa <= lam0 + 2.0 * half_aa
        )
        if not (np.any(left_mask) and np.any(right_mask)):
            continue
        wave_left = float(np.mean(wave_aa[left_mask]))
        wave_right = float(np.mean(wave_aa[right_mask]))
        flux_left = float(np.median(flux_out[left_mask]))
        flux_right = float(np.median(flux_out[right_mask]))

        core_mask = (wave_aa >= lam0 - half_aa) & (wave_aa <= lam0 + half_aa)
        # Linear interp between wing anchors only where the existing
        # flux is below the interpolated wing level — preserves any
        # emission already present (this function is only called on
        # the continuum, but be defensive).
        interp = np.interp(
            wave_aa[core_mask],
            [wave_left, wave_right],
            [flux_left, flux_right],
        )
        flux_out[core_mask] = np.maximum(flux_out[core_mask], interp)
    return flux_out


def _pseudo_continuum_at(wave_aa, continuum, lam0, halfwidth_aa=200.0):
    """Estimate the wing-level pseudo-continuum at `lam0`.

    The Koester DA continuum has intrinsic Balmer/He absorption that
    can dip far below the smooth surrounding continuum.  When adding a
    disk emission line we want its peak amplitude to be set by the
    *pseudo-continuum* (the flux level the spectrum would have without
    the photospheric absorption trough), not by the depressed flux at
    line core — otherwise the emission gets swallowed.

    We estimate the pseudo-continuum as the larger of (a) the local
    flux at `lam0` and (b) the 80th percentile of the flux in a band
    of half-width `halfwidth_aa` either side of the line.  Taking the
    high percentile picks out the wing level even when the band
    contains the absorption core.
    """
    mask = (wave_aa >= lam0 - halfwidth_aa) & (wave_aa <= lam0 + halfwidth_aa)
    if not np.any(mask):
        return float(np.interp(lam0, wave_aa, continuum))
    band = continuum[mask]
    wing = float(np.percentile(band, 80))
    core = float(np.interp(lam0, wave_aa, continuum))
    return max(core, wing)


def add_gaussian_emission(
    wave_aa: np.ndarray,
    continuum: np.ndarray,
    lines,
    use_pseudo_continuum: bool = True,
) -> np.ndarray:
    """Add Gaussian emission lines on top of a continuum.

    Parameters
    ----------
    wave_aa : array
        Wavelength in Angstroms.
    continuum : array
        Continuum f_lambda (any units; lines are added in the same units
        scaled by the continuum near line centre).
    lines : list of tuples
        Either ``(lam_aa, peak_to_cont, fwhm_aa)`` (3-tuple, FWHM in Å)
        or ``(lam_aa, peak_to_cont, fwhm_kms, label)`` (4-tuple, FWHM in
        km/s with a label) — both are supported.
    use_pseudo_continuum : bool
        If True (default), evaluate the local continuum from the wing
        level around each line via :func:`_pseudo_continuum_at` so that
        the emission amplitude is not suppressed by underlying
        photospheric absorption.

    Returns
    -------
    f_lambda : array
        ``continuum + emission`` in the same units as ``continuum``.
    """
    if lines is None:
        lines = DEFAULT_HE_LINES
    flux = continuum.copy()
    for entry in lines:
        if len(entry) == 4:
            lam0, p2c, fwhm_kms, _label = entry
            fwhm_aa = fwhm_kms_to_aa(fwhm_kms, lam0)
        elif len(entry) == 3:
            lam0, p2c, fwhm_aa = entry
        else:
            raise ValueError(
                f"line entry must be 3- or 4-tuple, got {entry!r}"
            )
        if lam0 < wave_aa.min() or lam0 > wave_aa.max():
            continue
        if use_pseudo_continuum:
            c_local = _pseudo_continuum_at(wave_aa, continuum, lam0)
        else:
            c_local = float(np.interp(lam0, wave_aa, continuum))
        amp = (p2c - 1.0) * c_local
        sigma = fwhm_aa / 2.3548  # FWHM → σ
        gauss = amp * np.exp(-0.5 * ((wave_aa - lam0) / sigma) ** 2)
        flux = flux + gauss
    return flux


# ---------------------------------------------------------------------------
# Continuum-temperature mapping
# ---------------------------------------------------------------------------
#
# Koester DA grid points available locally / on SVO go up to 100,000 K,
# but the most commonly cached are 5000-40,000 K in 1000-2000 K steps.
# We therefore *snap* the requested Teff to a sensible nearby grid
# point. The mapping below is calibrated to typical AM CVn / CV Teff
# values from the literature.

# Available Koester DA grid points used here (all are present on SVO
# and trivially auto-downloadable).
_KOESTER_GRID_T = np.array(
    [12000, 14000, 16000, 18000, 20000, 25000, 30000, 40000],
    dtype=float,
)


def _snap_to_grid(teff: float) -> float:
    return float(_KOESTER_GRID_T[np.argmin(np.abs(_KOESTER_GRID_T - teff))])


def continuum_teff_for(kind: str, period_min: float) -> float:
    """Map (kind, orbital period) to a representative continuum Teff.

    These are *not* derived temperatures — they are reasonable values
    one might use for a synthetic ETC template, motivated by:

    * AM CVn ultracompacts (P < 25 min): T_eff ~ 35,000-50,000 K, set
      by the inner disk + accretor.
    * AM CVn long-period (25 < P < 70 min): T_eff ~ 18,000-30,000 K,
      with a shallow trend toward cooler systems at longer P.
    * Evolved CVs / period bouncers (P > 70 min): T_eff ~ 12,000-18,000
      K, dominated by the slowly accreting WD photosphere; the
      brown-dwarf-like donor contributes nothing to the optical SED.

    The result is snapped to the nearest available Koester DA grid
    point to avoid SVO downloads at non-grid temperatures.
    """
    P = float(period_min)
    k = kind.lower()
    if k == "amcvn_short":
        # Ramp 50,000 K at P=5 min down to 35,000 K at P=25 min.
        teff = np.interp(P, [5.0, 25.0], [50000.0, 35000.0])
    elif k == "amcvn_long":
        # 30,000 K at 25 min, 20,000 K at 50 min, 18,000 K at 70 min.
        teff = np.interp(P, [25.0, 50.0, 70.0], [30000.0, 20000.0, 18000.0])
    elif k in ("evolved_cv", "period_bouncer"):
        # 18,000 K at 70 min, 14,000 K at 80 min, 12,000 K at 95 min.
        teff = np.interp(P, [70.0, 80.0, 95.0], [18000.0, 14000.0, 12000.0])
    else:
        raise ValueError(
            f"Unknown kind {kind!r}; expected one of "
            "'amcvn_short', 'amcvn_long', 'evolved_cv', 'period_bouncer'."
        )
    return _snap_to_grid(teff)


# ---------------------------------------------------------------------------
# Public template builders
# ---------------------------------------------------------------------------


def synthetic_compact_binary_template(
    g_AB: float,
    kind: str,
    period_min: float,
    wave_nm: np.ndarray | None = None,
    teff_continuum: float | None = None,
    logg_continuum: float = 8.0,
    return_lines: bool = False,
):
    """Build a synthetic spectrum for AM CVn / evolved-CV / period-bouncer.

    The continuum is a Koester (2010) DA model at a Teff chosen from
    `kind` and `period_min` (overridable via `teff_continuum`),
    rescaled to the requested AB g magnitude.  Emission lines from the
    `kind`-specific catalog are added on top with Gaussian profiles
    whose widths are specified in km/s and converted to Å at each line
    centre using astropy's tabulated speed of light.

    Parameters
    ----------
    g_AB : float
        Target apparent AB g-band magnitude.
    kind : {'amcvn_short', 'amcvn_long', 'evolved_cv', 'period_bouncer'}
        Spectral regime.  See module docstring for physical rationale.
    period_min : float
        Orbital period in minutes.  Used (together with `kind`) to
        pick a representative continuum Teff via
        `continuum_teff_for`.
    wave_nm : array, optional
        Output wavelength grid (nm).  Default: 4000 points from 300 to
        1100 nm.
    teff_continuum : float, optional
        Override the default Teff mapping.  Will be snapped to the
        nearest available Koester DA grid point.
    logg_continuum : float
        Continuum log gravity (default 8.0 — typical CO/ONe WD).
    return_lines : bool
        If True, also return the line catalog used (list of
        (lam_AA, peak/cont, FWHM_kms, label)).

    Returns
    -------
    f_lambda : array (erg/s/cm^2/Å)
        Synthetic spectrum on `wave_nm`.
    lines : list, optional
        Returned only if `return_lines=True`.
    """
    if wave_nm is None:
        wave_nm = np.linspace(300.0, 1100.0, 4000)

    if kind not in KIND_CATALOG:
        raise ValueError(
            f"Unknown kind {kind!r}; expected one of {list(KIND_CATALOG)}."
        )

    if teff_continuum is None:
        teff = continuum_teff_for(kind, period_min)
    else:
        teff = _snap_to_grid(float(teff_continuum))

    model = load_koester(teff, logg_continuum)
    f_cont = koester_flambda_at_g(
        model.wave_aa, model.flux_flam, g_AB, wave_nm=wave_nm
    )
    wave_aa = wave_nm * 10.0
    lines = KIND_CATALOG[kind]

    # AM CVn donors are hydrogen-depleted, so the *real* spectra do
    # not show Balmer absorption.  The Koester DA grid is a pure-H
    # atmosphere and inevitably carries Balmer cores that we want to
    # suppress for the AM CVn regimes.  We do that by replacing the
    # absorbed cores with the wing-level pseudo-continuum at each
    # Balmer line — leaving a smooth (effectively He-atmosphere-like)
    # continuum on top of which we then add the He emission lines.
    if kind in ("amcvn_short", "amcvn_long"):
        f_cont = _suppress_balmer_absorption(wave_aa, f_cont)

    # For genuine period bouncers the slowly accreting WD photosphere
    # contributes additional stellar Balmer absorption underneath the
    # disk emission.  The Koester DA model already carries
    # photospheric absorption, but for cosmetic/diagnostic purposes we
    # deepen the cores slightly (~10-15%) so that the absorption is
    # visible in the wings of the disk emission peaks.
    if kind == "period_bouncer":
        for lam0, depth, width_aa in [
            (6562.8, 0.10, 50.0),
            (4861.3, 0.12, 45.0),
            (4340.5, 0.14, 40.0),
            (4101.7, 0.15, 35.0),
        ]:
            if lam0 < wave_aa.min() or lam0 > wave_aa.max():
                continue
            sigma = width_aa / 2.3548
            absorb = 1.0 - depth * np.exp(
                -0.5 * ((wave_aa - lam0) / sigma) ** 2
            )
            f_cont = f_cont * absorb

    flux = add_gaussian_emission(wave_aa, f_cont, lines=lines)

    if return_lines:
        return flux, lines
    return flux


def synthetic_amcvn_template(
    g_AB: float,
    teff_continuum: float = 25000.0,
    logg_continuum: float = 8.0,
    wave_nm: np.ndarray | None = None,
    lines: list[tuple[float, float, float]] | None = None,
) -> np.ndarray:
    """Build a synthetic AM CVn-like spectrum (continuum + He emission).

    Back-compatible wrapper: same defaults and behaviour as before.
    For period-aware templates use
    :func:`synthetic_compact_binary_template`.

    The continuum is a Koester DA at ``teff_continuum`` (default
    25,000 K) scaled to AB g = ``g_AB``.  Helium emission lines
    from ``lines`` (default ``DEFAULT_HE_LINES``) are added on top.

    Parameters
    ----------
    g_AB : float
        Target AB g magnitude.
    teff_continuum : float
        Continuum effective temperature; default 25,000 K.
    logg_continuum : float
        Continuum log gravity; default 8.0.
    wave_nm : array, optional
        Wavelength grid in nm.  If None, uses 300-1100 nm at 4000 points.
    lines : list, optional
        Emission line list; see ``add_gaussian_emission``.  Each entry
        is ``(lam_AA, peak/cont, FWHM_AA)``.

    Returns
    -------
    f_lambda : array
        Spectrum in erg/s/cm^2/Angstrom on the input wavelength grid.
    """
    if wave_nm is None:
        wave_nm = np.linspace(300.0, 1100.0, 4000)
    model = load_koester(teff_continuum, logg_continuum)
    f_cont = koester_flambda_at_g(
        model.wave_aa, model.flux_flam, g_AB, wave_nm=wave_nm
    )
    wave_aa = wave_nm * 10.0
    return add_gaussian_emission(wave_aa, f_cont, lines=lines)
