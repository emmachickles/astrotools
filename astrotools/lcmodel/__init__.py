"""Light-curve modelling helpers (ellc wrapper, etc.)."""

from .ellc_fit import (
    EclipseModelParams,
    FitResult,
    fit_eclipse,
    mag_to_flux,
    model_lightcurve,
    plot_phase_fold,
    radius_in_rsun,
    refine_t_zero_to_eclipse,
    semi_major_axis_rsun,
)

__all__ = [
    "EclipseModelParams",
    "FitResult",
    "fit_eclipse",
    "mag_to_flux",
    "model_lightcurve",
    "plot_phase_fold",
    "radius_in_rsun",
    "refine_t_zero_to_eclipse",
    "semi_major_axis_rsun",
]
