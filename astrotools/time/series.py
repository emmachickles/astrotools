"""Light-curve time-series utilities (ported from atlas-quicklook)."""

import numpy as np

from .barycentric import bjd_convert


def phase_fold(
    time,
    period,
    period_derivative=0.0,
    reference_epoch=None,
):
    """Phase-fold time series data accounting for optional period derivative."""

    time = np.asarray(time)
    if reference_epoch is None:
        reference_epoch = np.min(time)

    dt = time - reference_epoch
    phases = ((dt - 0.5 * period_derivative / period * dt**2) % period) / period
    return phases


def bin_phase_folded_data(
    time,
    flux,
    flux_err,
    period,
    period_derivative=0.0,
    reference_epoch=None,
    num_bins=500,
    num_cycles=3,
    normalization=False,
):
    """Bin phase-folded light-curve data with inverse-variance weighting."""

    phases = phase_fold(time, period, period_derivative, reference_epoch)
    bin_edges = np.linspace(0, 1, num_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    binned = []
    for i, center in enumerate(bin_centers):
        phase_min = bin_edges[i]
        phase_max = bin_edges[i + 1]
        mask = (phases >= phase_min) & (phases < phase_max)
        if not np.any(mask):
            binned.append([center, np.nan, np.nan])
            continue

        bin_flux = np.asarray(flux)[mask]
        bin_flux_err = np.asarray(flux_err)[mask]
        valid = (bin_flux_err > 0) & np.isfinite(bin_flux_err) & np.isfinite(bin_flux)
        if not np.any(valid):
            binned.append([center, np.nan, np.nan])
            continue

        weights = 1.0 / (bin_flux_err[valid] ** 2)
        weighted_mean = np.sum(bin_flux[valid] * weights) / np.sum(weights)
        weighted_error = np.sqrt(1.0 / np.sum(weights))
        binned.append([center, weighted_mean, weighted_error])

    binned = np.array(binned)

    if normalization:
        valid_flux = binned[:, 1][np.isfinite(binned[:, 1])]
        if len(valid_flux) == 0:
            raise ValueError("No valid flux values for normalization")

        norm_methods = {
            "median": np.median,
            "min": np.min,
            "max": np.max,
            "mean": np.mean,
        }
        norm_method = str(normalization).lower()
        if norm_method not in norm_methods:
            raise ValueError(f"Unknown normalization method: {normalization}")
        norm_factor = norm_methods[norm_method](valid_flux)
        binned[:, 1] /= norm_factor
        binned[:, 2] /= norm_factor

    if num_cycles == 1:
        pass
    elif num_cycles == 2:
        prev = binned.copy()
        prev[:, 0] -= 1.0
        binned = np.vstack([prev, binned])
    elif num_cycles == 3:
        prev = binned.copy()
        prev[:, 0] -= 1.0
        nxt = binned.copy()
        nxt[:, 0] += 1.0
        binned = np.vstack([prev, binned, nxt])
    else:
        raise ValueError(f"num_cycles must be 1, 2, or 3, got {num_cycles}")

    return {
        "phase": binned[:, 0],
        "flux": binned[:, 1],
        "flux_err": binned[:, 2],
    }


def center_eclipse_phases(phases, flux, n_bins=50):
    """Shift phases so the deepest bin (eclipse minimum) is at phase 0.

    Parameters
    ----------
    phases : array-like
        Phase values in [0, 1).
    flux : array-like
        Corresponding flux values.
    n_bins : int
        Number of bins for finding the minimum.

    Returns
    -------
    ndarray
        Shifted phases in [0, 1).
    """
    phases = np.asarray(phases)
    flux = np.asarray(flux)
    edges = np.linspace(0, 1, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_f = np.full(n_bins, np.nan)
    for i in range(n_bins):
        m = (phases >= edges[i]) & (phases < edges[i + 1])
        if m.sum() >= 3:
            bin_f[i] = np.median(flux[m])
    if np.all(np.isnan(bin_f)):
        return phases
    shift = centers[np.nanargmin(bin_f)]
    return (phases - shift) % 1.0


def bin_phase_curve(phases, flux, flux_err=None, n_bins=100, n_cycles=3):
    """Bin a phase-folded light curve.

    Parameters
    ----------
    phases : array-like
        Phase values in [0, 1).
    flux : array-like
        Flux values.
    flux_err : array-like or None
        Flux uncertainties.  If provided, uses inverse-variance weighting.
    n_bins : int
        Number of phase bins per cycle.
    n_cycles : int
        Number of repeated cycles (1 or 3).

    Returns
    -------
    bin_centers, bin_flux, bin_err : ndarray
        Binned phase curve tiled over *n_cycles* cycles.
    """
    phases = np.asarray(phases)
    flux = np.asarray(flux)
    edges = np.linspace(0, 1, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_f = np.full(n_bins, np.nan)
    bin_e = np.full(n_bins, np.nan)

    for i in range(n_bins):
        m = (phases >= edges[i]) & (phases < edges[i + 1])
        if m.sum() < 2:
            continue
        vals = flux[m]
        if flux_err is not None:
            errs = np.asarray(flux_err)[m]
            good = (errs > 0) & np.isfinite(errs)
            if good.sum() < 2:
                bin_f[i] = np.median(vals)
                bin_e[i] = np.std(vals) / np.sqrt(len(vals))
                continue
            w = 1.0 / errs[good] ** 2
            bin_f[i] = np.sum(w * vals[good]) / np.sum(w)
            bin_e[i] = 1.0 / np.sqrt(np.sum(w))
        else:
            bin_f[i] = np.median(vals)
            bin_e[i] = np.std(vals) / np.sqrt(len(vals))

    if n_cycles == 3:
        centers = np.concatenate([centers - 1, centers, centers + 1])
        bin_f = np.tile(bin_f, 3)
        bin_e = np.tile(bin_e, 3)

    return centers, bin_f, bin_e
