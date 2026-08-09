"""ellc-based eclipse fitting helpers for WD eclipsing binaries.

Conventions
-----------
For our compact-binary targets the primary is always a WD with assumed
mass ``M_1 = 0.6 M_sun`` unless otherwise stated.  ``ellc`` itself works
in geometric units (radii in fractions of the orbital separation ``a``);
``semi_major_axis_au`` converts a (period, M_1, M_2) triple to ``a`` so
that fitted ``radius_1`` can be reported in physical R_sun.

Wraps Pierre Maxted's ``ellc`` package (Maxted 2016) for the common
proposal-relevant case: a detached eclipsing pair (WD-WD, WD-BD,
WD-companion) at a known orbital period from photometric variability,
where we want to recover

    * radius_1 / a  (primary radius in units of separation)
    * radius_2 / a  (companion radius)
    * surface-brightness ratio
    * inclination
    * the time of central eclipse

from a phase-folded ZTF / ATLAS / TESS lightcurve.

We assume circular orbits (eccentricity 0), spherical components
(``shape_1 = shape_2 = 'sphere'``), and a single linear limb-darkening
coefficient.  These are reasonable for compact, detached WDs.

The two entry points are:

* ``fit_eclipse(time, mag, magerr, period, ...)`` — least-squares fit
* ``model_lightcurve(time, period, params, ...)`` — predicted lightcurve
* ``plot_phase_fold(...)`` — convenience plotting

The fit uses scipy.optimize.least_squares with bounded parameters; for
production-quality posteriors switch to MCMC (emcee, dynesty) but this
is good enough for proposal-figure quality.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Sequence

import numpy as np

import ellc

# Physical constants (SI -> CGS / solar)
_G = 6.67430e-8                  # cgs
_MSUN = 1.989e33                 # g
_RSUN = 6.957e10                 # cm
_AU = 1.496e13                   # cm
_DAY_S = 86400.0


def semi_major_axis_rsun(P_days: float, M1_Msun: float = 0.6,
                          M2_Msun: float = 0.0) -> float:
    """Kepler-3 orbital separation ``a`` (R_sun) for a circular binary.

    Default assumes a 0.6 M_sun primary and a negligible-mass companion
    (planet limit).  For DWD pass ``M2_Msun`` to get the right ``a``.
    """
    P_s = P_days * _DAY_S
    M_tot = (M1_Msun + M2_Msun) * _MSUN
    a_cm = (_G * M_tot * P_s ** 2 / (4 * np.pi ** 2)) ** (1.0 / 3.0)
    return a_cm / _RSUN


def radius_in_rsun(radius_over_a: float, P_days: float,
                    M1_Msun: float = 0.6, M2_Msun: float = 0.0) -> float:
    """Convert a fitted ``radius_1`` (= R/a) into physical R in R_sun
    given period and assumed component masses."""
    return radius_over_a * semi_major_axis_rsun(P_days, M1_Msun, M2_Msun)


def refine_t_zero_to_eclipse(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t_zero: float,
    n_bins: int = 40,
    refine_window_phase: float = 0.05,
    n_refine: int = 200,
) -> float:
    """Snap ``t_zero`` to the *centroid* of the deepest in-eclipse points.

    BLS catalog ``mid_transit_time`` values can be offset by a fraction
    of P from the true eclipse centre.  We:

    1. Coarse-find the deepest 40-bin to locate the eclipse roughly.
    2. Take all points within ±``refine_window_phase`` of that bin
       centre.
    3. Compute their flux-weighted phase centroid (low-flux points get
       higher weight via ``w = 1/flux²`` so the eclipse minimum
       dominates).  This gives sub-bin accuracy, which matters for
       narrow eclipses that don't fill a whole bin.

    Parameters
    ----------
    time : array
        Observation times (any unit consistent with ``period``).
    flux : array
        Normalised or absolute flux.
    period : float
        Orbital period in same units as ``time``.
    t_zero : float
        Initial t_zero (e.g. BLS catalog mid_transit_time).
    n_bins : int
        Phase-bin count for the coarse step.
    refine_window_phase : float
        Half-width (in phase units) of the window used in the centroid step.
    n_refine : int
        Unused; kept for API back-compat.

    Returns
    -------
    t_zero_refined : float
        ``t_zero + phase_of_eclipse_centroid * period``.
    """
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    phase = np.mod((time - t_zero) / period, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Use *mean* (not median) — for narrow deep eclipses, only 1-2 points
    # per bin are in-eclipse and the median is dominated by out-of-eclipse
    # values, hiding the dip.  The mean correctly drops when even one
    # eclipse point lands in the bin.
    bin_mean = np.full(n_bins, np.nan)
    for i in range(n_bins):
        sel = (phase >= edges[i]) & (phase < edges[i + 1])
        if sel.sum():
            bin_mean[i] = float(np.nanmean(flux[sel]))
    if not np.isfinite(bin_mean).any():
        return float(t_zero)
    idx = int(np.nanargmin(bin_mean))
    phase_coarse = 0.5 * (edges[idx] + edges[idx + 1])

    # Sub-bin refinement: weighted centroid of low-flux points within
    # ±refine_window_phase of the coarse minimum.  Handle phase wrap-around
    # by computing distances on the circle.
    delta = ((phase - phase_coarse + 0.5) % 1.0) - 0.5
    sel = np.abs(delta) <= refine_window_phase
    if sel.sum() < 3:
        return float(t_zero + phase_coarse * period)
    f_sel = flux[sel]
    d_sel = delta[sel]
    f_floor = float(np.nanmin(f_sel))
    f_max = float(np.nanmax(f_sel))
    span = max(f_max - f_floor, 1e-3)
    w = (f_max - f_sel) / span    # 0 → out-of-eclipse, 1 → deepest
    w = np.clip(w, 0.0, 1.0) ** 2
    if w.sum() < 1e-3:
        return float(t_zero + phase_coarse * period)
    centroid_delta = float(np.sum(d_sel * w) / np.sum(w))
    phase_eclipse = (phase_coarse + centroid_delta) % 1.0
    return float(t_zero + phase_eclipse * period)


@dataclass
class EclipseModelParams:
    """Free parameters of our simple WD-eclipsing model."""
    radius_1: float       # R1 / a
    radius_2: float       # R2 / a
    sbratio: float        # S2 / S1
    incl: float           # degrees
    t_zero: float         # MJD-style time of primary eclipse centre
    light_3: float = 0.0  # third-light fraction (0 = none)

    def as_array(self) -> np.ndarray:
        return np.array([self.radius_1, self.radius_2, self.sbratio,
                         self.incl, self.t_zero, self.light_3])

    @classmethod
    def from_array(cls, x: Sequence[float]) -> "EclipseModelParams":
        return cls(*x)


def model_lightcurve(
    time: np.ndarray,
    period: float,
    params: EclipseModelParams,
    ld_1: str = "lin",
    ldc_1: float = 0.3,
    ld_2: str = "lin",
    ldc_2: float = 0.3,
    t_exp: float | None = None,
    n_int: int = 5,
) -> np.ndarray:
    """Predicted ellc lightcurve (relative flux) at given times.

    ``t_exp`` is the exposure time in the same units as ``time``/``period``
    (typically days).  When set, ellc convolves the model with a top-hat
    of width ``t_exp`` using ``n_int`` sub-samples — important for
    surveys whose exposure is a non-trivial fraction of the eclipse
    duration (e.g. ZTF's 30 s exposure on sub-minute eclipses).
    """
    kwargs = dict(
        t_obs=np.asarray(time, dtype=float),
        radius_1=params.radius_1,
        radius_2=params.radius_2,
        sbratio=params.sbratio,
        incl=params.incl,
        t_zero=params.t_zero,
        period=period,
        ld_1=ld_1,
        ldc_1=ldc_1,
        ld_2=ld_2,
        ldc_2=ldc_2,
        shape_1="sphere",
        shape_2="sphere",
        light_3=params.light_3,
    )
    if t_exp is not None and t_exp > 0:
        kwargs["t_exp"] = float(t_exp)
        kwargs["n_int"] = int(n_int)
    return ellc.lc(**kwargs)


def mag_to_flux(mag: np.ndarray, magerr: np.ndarray, m_ref: float | None = None
               ) -> tuple[np.ndarray, np.ndarray, float]:
    """Convert magnitudes to relative flux, normalised at the (75th-percentile)
    out-of-eclipse level so eclipses sit at flux < 1.

    Returns (flux, flux_err, m_ref).  m_ref is the magnitude used as the unit.
    """
    mag = np.asarray(mag, dtype=float)
    magerr = np.asarray(magerr, dtype=float)
    if m_ref is None:
        m_ref = float(np.nanpercentile(mag, 25))  # bright (out-of-eclipse) end
    flux = 10 ** (-0.4 * (mag - m_ref))
    flux_err = flux * 0.4 * np.log(10) * magerr
    return flux, flux_err, m_ref


@dataclass
class FitResult:
    params: EclipseModelParams
    cov: np.ndarray
    residuals: np.ndarray
    chi2: float
    ndof: int
    success: bool
    message: str


def fit_eclipse(
    time: np.ndarray,
    mag: np.ndarray,
    magerr: np.ndarray,
    period: float,
    initial_params: EclipseModelParams,
    fit_t_zero: bool = True,
    fit_light_3: bool = False,
    fit_sbratio: bool = True,
    fit_radius_1: bool = True,
    bounds: dict | None = None,
    t_exp: float | None = None,
    n_int: int = 5,
) -> FitResult:
    """Least-squares fit of the simple ellc eclipse model.

    Parameters
    ----------
    time : array
        Times of the observations (e.g. HJD-2400000.5).
    mag, magerr : arrays
        Magnitudes and 1σ uncertainties.  Internally converted to relative flux.
    period : float
        Fixed orbital period in same time units as ``time``.
    initial_params : EclipseModelParams
        Initial guess for free parameters.
    fit_t_zero : bool
        If False, ``t_zero`` is held fixed (use this when the ephemeris is
        already excellent).
    fit_light_3 : bool
        If True, fit a third-light (constant offset) parameter.
    fit_sbratio : bool
        If False, surface-brightness ratio ``sbratio`` is held at its
        ``initial_params.sbratio`` value.  Set ``initial_params.sbratio``
        to a tiny positive value (e.g. 1e-6) for transits by *dark*
        companions like planets — the secondary eclipse vanishes and only
        the transit remains.
    fit_radius_1 : bool
        If False, ``radius_1`` is held at ``initial_params.radius_1``.
        Useful when the primary radius is fixed by physics (e.g. a 0.6
        M_sun WD has R_1 ≈ 0.012 R_sun) and only R_2 should be fit.
    bounds : dict, optional
        Per-parameter (lo, hi) tuples.  Defaults to physically sensible WD-WD
        bounds.

    Returns
    -------
    FitResult
    """
    from scipy.optimize import least_squares

    time = np.asarray(time, dtype=float)
    flux, flux_err, _ = mag_to_flux(mag, magerr)

    # Decide which parameters to fit
    free = ["radius_2", "incl"]
    if fit_radius_1:
        free.insert(0, "radius_1")
    if fit_sbratio:
        free.append("sbratio")
    if fit_t_zero:
        free.append("t_zero")
    if fit_light_3:
        free.append("light_3")

    default_bounds = {
        "radius_1": (1e-4, 0.5),
        "radius_2": (1e-4, 0.5),
        "sbratio": (1e-4, 5.0),
        "incl": (60.0, 90.0),
        "t_zero": (initial_params.t_zero - 0.5 * period, initial_params.t_zero + 0.5 * period),
        "light_3": (-0.5, 0.5),
    }
    if bounds is not None:
        default_bounds.update(bounds)

    init_dict = asdict(initial_params)
    p0 = np.array([init_dict[k] for k in free])
    lo = np.array([default_bounds[k][0] for k in free])
    hi = np.array([default_bounds[k][1] for k in free])

    def residuals(p):
        pdict = dict(init_dict)  # start from initial, override the free ones
        for k, v in zip(free, p):
            pdict[k] = float(v)
        params = EclipseModelParams(**pdict)
        try:
            model = model_lightcurve(time, period, params,
                                     t_exp=t_exp, n_int=n_int)
        except Exception:
            return np.full_like(flux, 1e6)
        return (flux - model) / np.where(flux_err > 0, flux_err, 1e-3)

    res = least_squares(residuals, p0, bounds=(lo, hi),
                        method="trf", max_nfev=2000)

    # Build full param object from fit
    pdict = dict(init_dict)
    for k, v in zip(free, res.x):
        pdict[k] = float(v)
    final_params = EclipseModelParams(**pdict)

    # Approximate covariance from Jacobian (Cov ≈ (J^T J)^-1, scaled by chi2/dof)
    J = res.jac
    chi2 = float(np.sum(res.fun ** 2))
    ndof = max(1, len(flux) - len(res.x))
    try:
        cov = np.linalg.inv(J.T @ J) * (chi2 / ndof)
    except np.linalg.LinAlgError:
        cov = np.full((len(res.x), len(res.x)), np.nan)

    return FitResult(
        params=final_params,
        cov=cov,
        residuals=res.fun,
        chi2=chi2,
        ndof=ndof,
        success=bool(res.success),
        message=str(res.message),
    )


def plot_phase_fold(
    ax,
    time: np.ndarray,
    mag: np.ndarray,
    magerr: np.ndarray,
    period: float,
    params: EclipseModelParams,
    n_phase: int = 1000,
    n_bins: int = 24,
    mode: str = "mag",
    color: str = "C0",
    label: str = "data",
):
    """Plot phase-folded data + ellc model.

    ``mode`` ∈ {"mag", "flux"} controls the y-axis.  Magnitude mode uses
    inverted Y so eclipses dip downward.
    """
    time = np.asarray(time, dtype=float)
    mag = np.asarray(mag, dtype=float)
    magerr = np.asarray(magerr, dtype=float)

    phase = np.mod((time - params.t_zero) / period, 1.0)

    # Bin
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_phase = 0.5 * (edges[:-1] + edges[1:])
    bin_mag = np.full(n_bins, np.nan)
    bin_err = np.full(n_bins, np.nan)
    for i in range(n_bins):
        sel = (phase >= edges[i]) & (phase < edges[i + 1])
        if sel.sum():
            w = 1.0 / np.maximum(magerr[sel], 1e-3) ** 2
            bin_mag[i] = float(np.sum(mag[sel] * w) / np.sum(w))
            bin_err[i] = float(1.0 / np.sqrt(np.sum(w)))

    # Model
    pgrid = np.linspace(0.0, 1.0, n_phase, endpoint=False)
    tgrid = params.t_zero + pgrid * period
    fgrid = model_lightcurve(tgrid, period, params)
    # Convert model flux back to mag for plotting
    flux, _, m_ref = mag_to_flux(mag, magerr)
    mgrid = m_ref - 2.5 * np.log10(np.maximum(fgrid, 1e-6))

    if mode == "mag":
        # Plot data
        ax.errorbar(np.concatenate([phase, phase + 1.0]),
                    np.concatenate([mag, mag]),
                    yerr=np.concatenate([magerr, magerr]),
                    fmt=".", ms=2, alpha=0.4, color=color, lw=0.5,
                    capsize=0, label=f"{label} (per epoch)")
        ax.errorbar(np.concatenate([bin_phase, bin_phase + 1.0]),
                    np.concatenate([bin_mag, bin_mag]),
                    yerr=np.concatenate([bin_err, bin_err]),
                    fmt="o", ms=4, color=color, capsize=2, lw=1.0,
                    markeredgecolor="k", markeredgewidth=0.5,
                    label=f"{label} (binned)")
        ax.plot(np.concatenate([pgrid, pgrid + 1.0]),
                np.concatenate([mgrid, mgrid]),
                color="crimson", lw=1.0, label="ellc fit")
        ax.invert_yaxis()
        ax.set_ylabel("Magnitude")
    else:  # flux mode
        flux_data, flux_err_data, _ = mag_to_flux(mag, magerr)
        ax.errorbar(np.concatenate([phase, phase + 1.0]),
                    np.concatenate([flux_data, flux_data]),
                    yerr=np.concatenate([flux_err_data, flux_err_data]),
                    fmt=".", ms=2, alpha=0.4, color=color, lw=0.5)
        ax.plot(np.concatenate([pgrid, pgrid + 1.0]),
                np.concatenate([fgrid, fgrid]),
                color="crimson", lw=1.0, label="ellc fit")
        ax.set_ylabel("Relative flux")
    ax.set_xlim(0, 2)
    ax.set_xlabel("Orbital phase")
