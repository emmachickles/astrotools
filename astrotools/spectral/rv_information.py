"""Photon-noise-limited radial-velocity uncertainty.

Bouchy, Pepe & Queloz (2001), A&A 374, 733.

The information content of a noisy spectrum constrains the centroid
velocity to a precision

    sigma_v = c / sqrt( sum_i [ (lambda_i / sigma_F_i) * dF/dlambda |_i ]^2 )

i.e. each pixel contributes Fisher information proportional to the square
of its flux-derivative-to-noise ratio.  Continuum pixels (dF/dlambda ~ 0)
contribute nothing; only spectral lines carry velocity information.

This module exposes a single function, ``bouchy_sigma_v``, plus a small
``bouchy_per_arm`` helper for the common case of multi-arm spectrographs
where you have separate (wave, counts, noise) tuples per arm and want a
joint precision via inverse-variance combination.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

C_KMS = 299792.458  # speed of light, km/s


def bouchy_sigma_v(
    wave_aa: np.ndarray,
    counts: np.ndarray,
    noise: np.ndarray,
    mask: np.ndarray | None = None,
) -> float:
    """Photon-noise-limited RV uncertainty for one extracted spectrum.

    Parameters
    ----------
    wave_aa : array of pixel-centre wavelengths, in Angstrom.
    counts : array of source photoelectrons per pixel
        (NOT including sky; sky enters only through `noise`).
    noise : array of total noise per pixel (electrons; standard deviation).
        For a Poisson-limited spectrum, noise = sqrt(counts + sky + RN^2 + dark).
    mask : optional boolean mask, same shape as `wave_aa`.
        Pixels where mask is False are excluded.

    Returns
    -------
    sigma_v : RV uncertainty (km/s, scalar).

    Notes
    -----
    The formula is:

        sigma_v^2 = c^2 / sum_i [ (lambda_i)^2 * (dF/dlambda)_i^2 / sigma_F_i^2 ]

    The derivative is computed via numpy.gradient on the (possibly non-uniform)
    wavelength grid.  Pixels with non-finite or non-positive noise are silently
    dropped from the sum.
    """
    wave_aa = np.asarray(wave_aa, dtype=float)
    counts = np.asarray(counts, dtype=float)
    noise = np.asarray(noise, dtype=float)

    if wave_aa.shape != counts.shape or wave_aa.shape != noise.shape:
        raise ValueError("wave_aa, counts, noise must all have the same shape")

    good = np.isfinite(wave_aa) & np.isfinite(counts) & np.isfinite(noise) & (noise > 0)
    if mask is not None:
        good &= mask
    if good.sum() < 3:
        return np.inf

    # Sort to a monotonic wavelength grid (gradient assumes ordering)
    order = np.argsort(wave_aa[good])
    w = wave_aa[good][order]
    c = counts[good][order]
    n = noise[good][order]

    # Per-pixel flux gradient
    dF_dlam = np.gradient(c, w)

    # Information per pixel (1/sigma_v^2 in (km/s)^-2)
    # sigma_v_pix^-2 = (lambda * dF/dlambda / (c_kms * sigma_F))^2
    info = (w * dF_dlam) ** 2 / (C_KMS ** 2 * n ** 2)

    total_info = np.nansum(info)
    if total_info <= 0:
        return np.inf
    return float(1.0 / np.sqrt(total_info))


def bouchy_per_arm(
    arms: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[dict[int, float], float]:
    """Compute per-arm RV uncertainties and the joint inverse-variance combined value.

    Parameters
    ----------
    arms : iterable of (wave_aa, counts, noise) tuples, one per spectrograph arm.

    Returns
    -------
    per_arm : list of sigma_v (km/s), one per input arm.
    sigma_joint : joint RV uncertainty (km/s) assuming uncorrelated arms.

    Examples
    --------
    >>> arms = [(wb, cb, nb), (wg, cg, ng), (wr, cr, nr)]
    >>> per_arm, joint = bouchy_per_arm(arms)
    """
    per_arm = [bouchy_sigma_v(w, c, n) for (w, c, n) in arms]
    inv_var = sum(1.0 / s ** 2 for s in per_arm if np.isfinite(s) and s > 0)
    sigma_joint = float(1.0 / np.sqrt(inv_var)) if inv_var > 0 else np.inf
    return per_arm, sigma_joint
