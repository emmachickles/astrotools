"""Coadding fibre spectra: weighting schemes and per-wavelength quality.

Moved here 2026-09-08 from atlasj1013-lightspeed-flickering/utils/llamas (see
skysub.py for why). Generic -- numpy and scipy only.

:func:`ivw_coadd` is the one to reach for when errors are trustworthy;
:func:`weighted_coadd` accepts the S/N and "spectral richness" weightings for when
they are not. :func:`compute_per_wavelength_quality` sigma-clips wavelength by
wavelength rather than rejecting whole exposures, which matters when a cosmic ray
or a bad column affects one small stretch of one frame.

Gotcha, measured 2026-09-08: :func:`ivw_coadd` does NOT reject outliers. On 8
synthetic frames with a 500-count cosmic ray injected into one, it returned 72.3
at the affected pixels against a true level of 10.0 -- inverse-variance weighting
alone has no way to know the variance was wrong. Pair it with
:func:`compute_per_wavelength_quality`, which zeroed exactly those pixels
(weight 0.000 there, 1.000 elsewhere) while keeping the rest of that frame.
"""
import numpy as np
from scipy.ndimage import median_filter
from scipy.interpolate import UnivariateSpline


def estimate_continuum(
    flux,
    median_filter_size=51,
    spline_s=None,
    spline_k=3,
    spline_pad=50,
):
    """
    Estimate a smooth continuum using a median filter followed by a B-spline fit.

    This approach reduces sensitivity to spectral lines and mitigates edge ringing
    by reflecting/padding the spectrum before fitting the spline.

    Parameters
    ----------
    flux : ndarray, shape (n_wave,)
        Input flux spectrum
    median_filter_size : int
        Window size for median filter pre-smoothing (default: 51)
    spline_s : float or None
        Smoothing factor for UnivariateSpline. If None, estimated from data variance.
    spline_k : int
        Spline order (default: 3 for cubic)
    spline_pad : int
        Number of samples to reflect-pad on each edge before fitting (default: 50)
        continuum_normalize : bool
            If True, normalize by continuum before coadding (default: False)
        median_filter_size : int
            Window size for pre-smoothing in continuum estimation
        spline_s : float or None
            Spline smoothing factor (None estimates from data)
        spline_k : int
            Spline order for continuum estimation
        spline_pad : int
            Reflect padding size before spline fit
    -------
    continuum : ndarray, shape (n_wave,)
        Estimated smooth continuum
    """
    n_wave = len(flux)

    # Ensure flux is float64 for scipy compatibility
    flux = np.asarray(flux, dtype=np.float64)

    # Replace NaNs with median for stability before smoothing
    finite_mask = np.isfinite(flux)
    if not np.any(finite_mask):
        # All NaN: return flat small continuum to avoid crashes
        return np.ones_like(flux) * 1e-6
    flux_filled = flux.copy()
    flux_filled[~finite_mask] = np.nanmedian(flux[finite_mask])

    # Robust pre-smoothing to limit line influence
    flux_smooth = median_filter(flux_filled, size=median_filter_size)

    # Reflect-pad to reduce edge oscillations
    pad = min(spline_pad, n_wave - 1) if n_wave > 1 else 0
    if pad > 0:
        left = flux_smooth[1:pad + 1][::-1]
        right = flux_smooth[-pad - 1:-1][::-1]
        flux_pad = np.concatenate([left, flux_smooth, right])
        x_pad = np.arange(-pad, n_wave + pad)
    else:
        flux_pad = flux_smooth
        x_pad = np.arange(n_wave)

    # Mask any remaining NaNs in padded data
    valid = np.isfinite(flux_pad)
    if np.sum(valid) <= spline_k:
        # Not enough points for a spline: fallback to median filter only
        continuum = flux_smooth
        continuum = np.maximum(continuum, np.nanpercentile(flux_filled, 1))
        return continuum

    x_fit = x_pad[valid]
    y_fit = flux_pad[valid]

    # Estimate smoothing if not provided: scale with variance and length
    if spline_s is None:
        var = np.nanvar(y_fit)
        spline_s = 0.5 * len(y_fit) * var

    try:
        spline = UnivariateSpline(x_fit, y_fit, k=spline_k, s=spline_s)
        x = np.arange(n_wave)
        continuum = spline(x)
    except Exception:
        # Fallback: median-smoothed continuum if spline fails
        continuum = flux_smooth

    # Floor to avoid zeros/negatives
    continuum = np.maximum(continuum, np.nanpercentile(flux_filled, 1))

    return continuum


def normalize_spectra_by_continuum(sel_flux, median_filter_size=51,
                                    spline_s=None, spline_k=3, spline_pad=50):
    """
    Normalize multiple fiber spectra by their individual continua.
    
    Parameters
    ----------
    sel_flux : ndarray, shape (n_fiber, n_wave)
        Flux for selected fibers
    median_filter_size : int
        Window size for median filter pre-smoothing
    spline_s : float or None
        Spline smoothing factor (None estimates from data)
    spline_k : int
        Spline order (default: 3)
    spline_pad : int
        Reflect padding size before spline fit
    
    Returns
    -------
    flux_norm : ndarray, shape (n_fiber, n_wave)
        Continuum-normalized spectra (continuum ~ 1)
    continua : ndarray, shape (n_fiber, n_wave)
        Estimated continua for each fiber
    """
    n_fib, n_wave = sel_flux.shape
    
    flux_norm = np.zeros_like(sel_flux)
    continua = np.zeros_like(sel_flux)
    
    for i in range(n_fib):
        cont = estimate_continuum(
            sel_flux[i],
            median_filter_size=median_filter_size,
            spline_s=spline_s,
            spline_k=spline_k,
            spline_pad=spline_pad,
        )
        continua[i] = cont
        flux_norm[i] = sel_flux[i] / cont
    
    return flux_norm, continua


def compute_snr_weights(sel_flux, median_filter_size=51):
    """
    Compute per-fiber SNR-based weights.
    
    Weight each fiber by SNR = (continuum level) / (noise).
    This naturally weights bright, clean fibers higher than dim or noisy ones.
    
    Parameters
    ----------
    sel_flux : ndarray, shape (n_fiber, n_wave)
        Flux for selected fibers (interpolated to common wavelength grid)
    median_filter_size : int
        Window size for median filter to estimate continuum (default: 51)
    
    Returns
    -------
    fiber_weights : ndarray, shape (n_fiber,)
        Normalized per-fiber weights (sum to 1)
    """
    n_fib, n_wave = sel_flux.shape
    
    # Estimate continuum per fiber via median filtering
    continuum = np.zeros_like(sel_flux)
    for i in range(n_fib):
        continuum[i] = median_filter(sel_flux[i], size=median_filter_size)
    
    # Floor at low percentile to avoid zeros
    cont_floor = np.nanpercentile(sel_flux, 1, axis=1, keepdims=True)
    continuum = np.maximum(continuum, cont_floor)
    
    # Compute noise as RMS around continuum
    residuals = sel_flux - continuum
    noise_per_fib = np.array([
        np.nanstd(residuals[i])
        for i in range(n_fib)
    ])
    noise_per_fib = np.maximum(noise_per_fib, 1e-6)  # avoid division by zero
    
    # SNR per fiber: median continuum / noise
    snr_per_fib = np.nanmedian(continuum, axis=1) / noise_per_fib
    snr_per_fib = np.maximum(snr_per_fib, 0.1)  # ensure positive
    
    # Normalize to sum to 1
    fiber_weights = snr_per_fib / np.sum(snr_per_fib)
    
    return fiber_weights


def compute_spectral_richness_weights(sel_flux, smooth_kernel_size=201):
    """
    Compute per-fiber weights based on spectral richness (MAD of residuals).
    
    Weights fibers by the amount of spectral structure they contain:
    flux = smooth_continuum + residual (spectral lines, absorption features).
    Fibers with more spectral features (higher MAD of residual) get higher weight,
    while sky fibers with minimal features get lower weight.
    
    Parameters
    ----------
    sel_flux : ndarray, shape (n_fiber, n_wave)
        Flux for selected fibers (interpolated to common wavelength grid)
    smooth_kernel_size : int
        Kernel size for median filter to estimate smooth continuum (default: 201).
        Larger kernel captures only broad trends, leaving spectral lines in residual.
    
    Returns
    -------
    fiber_weights : ndarray, shape (n_fiber,)
        Normalized per-fiber weights (sum to 1)
    """
    n_fib, n_wave = sel_flux.shape
    
    # Smooth each fiber to isolate broad continuum trends
    smooth = np.zeros_like(sel_flux)
    for i in range(n_fib):
        smooth[i] = median_filter(sel_flux[i], size=smooth_kernel_size)
    
    # Residual contains spectral lines, absorption features, and noise
    residual = sel_flux - smooth
    
    # Compute MAD of residual per fiber (robust measure of spectral richness)
    mad_per_fib = np.array([
        np.nanmedian(np.abs(residual[i] - np.nanmedian(residual[i])))
        for i in range(n_fib)
    ])
    
    # Floor to avoid zeros
    mad_per_fib = np.maximum(mad_per_fib, 1e-6)
    
    # Normalize to sum to 1
    fiber_weights = mad_per_fib / np.sum(mad_per_fib)
    
    return fiber_weights


def compute_per_wavelength_quality(sel_flux, sigma_clip=3.0, transition_width=2.0):
    """
    Compute per-wavelength quality factor for soft outlier suppression.
    
    For each wavelength bin, identify outliers (fibers deviating from median)
    and suppress their weight via a soft Gaussian decay rather than hard clipping.
    
    Parameters
    ----------
    sel_flux : ndarray, shape (n_fiber, n_wave)
        Flux for selected fibers
    sigma_clip : float
        Number of MAD sigmas above which to start suppressing (default: 3.0)
    transition_width : float
        Width of transition region for Gaussian decay (default: 2.0)
    
    Returns
    -------
    quality : ndarray, shape (n_fiber, n_wave)
        Per-wavelength quality factor (0 to 1)
    """
    n_fib, n_wave = sel_flux.shape
    quality = np.ones_like(sel_flux)
    
    for j in range(n_wave):
        col = sel_flux[:, j]
        med = np.nanmedian(col)
        mad = np.nanmedian(np.abs(col - med))
        
        if mad <= 0:
            # No variation; all fibers are equally good
            continue
        
        # Normalized deviation in units of MAD
        z = np.abs(col - med) / (1.4826 * mad)
        
        # Soft suppression via Gaussian decay
        # Full weight (q=1) for z < sigma_clip
        # Exponential decay for sigma_clip <= z
        quality[:, j] = np.where(
            z < sigma_clip,
            1.0,
            np.exp(-0.5 * ((z - sigma_clip) / transition_width) ** 2)
        )
    
    return quality


def weighted_coadd(flux_arr, indices, wave_arr=None, wave_ref=None,
                   sigma_clip=3.0, min_weight=0.0, weighting_method="spectral_richness",
                   continuum_normalize=False, median_filter_size=51,
                   spline_s=None, spline_k=3, spline_pad=50):
    """
    Improved whitelight-weighted coadd with per-fiber weighting based on
    spectral richness and per-wavelength soft outlier suppression.
    
    Parameters
    ----------
    flux_arr : ndarray
        Full flux array
    indices : array-like
        Indices of fibers to coadd
    wave_arr : ndarray, optional
        Wavelength array (if fibers are on different grids)
    wave_ref : ndarray, optional
        Reference wavelength grid to interpolate onto
    sigma_clip : float
        Number of MAD sigmas for outlier suppression threshold (default: 3.0)
    min_weight : float
        Minimum per-fiber weight floor (default: 0.0)
    weighting_method : str
        "spectral_richness" : Weight by MAD of residuals (default, recommended)
        "snr" : SNR-based per-fiber weighting
        "flux" : Original flux-sum weighting (for comparison)
    continuum_normalize : bool
        If True, normalize by continuum before coadding (default: False)
    median_filter_size : int
        Window size for pre-smoothing in continuum estimation
    spline_s : float or None
        Spline smoothing factor (None estimates from data)
    spline_k : int
        Spline order for continuum estimation
    spline_pad : int
        Reflect padding size before spline fit
    
    Returns
    -------
    coadd_flux : ndarray
        Coadded spectrum (normalized if continuum_normalize=True)
    coadd_err : ndarray
        Robust error estimate
    w : ndarray, shape (n_fiber, n_wave)
        Final weight matrix (for diagnostics)
    continua : ndarray or None
        Estimated continua (if continuum_normalize=True), else None
    """
    sel_flux = flux_arr[indices]

    # Interpolate to common wavelength grid if needed
    if wave_arr is not None and wave_ref is not None:
        wave_sel = wave_arr[indices]
        n_sel, n_ref = sel_flux.shape[0], wave_ref.shape[0]
        flux_interp = np.empty((n_sel, n_ref), dtype=float)

        for i in range(n_sel):
            w_i, f_i = wave_sel[i], sel_flux[i]
            if w_i[0] > w_i[-1]:
                w_i, f_i = w_i[::-1], f_i[::-1]
            flux_interp[i] = np.interp(wave_ref, w_i, f_i)

        sel_flux = flux_interp

    # Optional: Continuum normalization
    continua = None
    if continuum_normalize:
        sel_flux, continua = normalize_spectra_by_continuum(
            sel_flux,
            median_filter_size=median_filter_size,
            spline_s=spline_s,
            spline_k=spline_k,
            spline_pad=spline_pad,
        )


    # Stage 1: Compute per-fiber baseline weights
    if weighting_method == "spectral_richness":
        fiber_weights = compute_spectral_richness_weights(sel_flux)
    elif weighting_method == "snr":
        fiber_weights = compute_snr_weights(sel_flux)
    elif weighting_method == "flux":
        # Original method: just total flux
        flux_per_fib = np.nansum(sel_flux, axis=1)
        flux_per_fib = np.maximum(flux_per_fib, 1e-6)
        fiber_weights = flux_per_fib / np.sum(flux_per_fib)
    else:
        raise ValueError(f"Unknown weighting_method: {weighting_method}")

    # Broadcast fiber weights to all wavelengths
    w = fiber_weights[:, None] * np.ones_like(sel_flux)

    # Stage 2: Apply per-wavelength quality factor (soft outlier suppression)
    if sigma_clip is not None:
        quality = compute_per_wavelength_quality(sel_flux, sigma_clip=sigma_clip)
        w = w * quality

    # Coadd using final weights
    num = np.nansum(w * sel_flux, axis=0)
    den = np.nansum(w, axis=0)
    coadd_flux = np.divide(num, den, out=np.zeros_like(num), where=den > 0)

    # Robust error estimation
    resid = sel_flux - coadd_flux[None, :]
    mad_wave = np.nanmedian(np.abs(resid), axis=0)
    robust_sigma = 1.4826 * mad_wave
    n_eff = np.maximum(np.sum(w > 0, axis=0), 1)
    coadd_err = robust_sigma / np.sqrt(n_eff)

    return coadd_flux, coadd_err, w, continua


def ivw_coadd(flux_arr, err_arr, indices, err_floor=0.0,
              wave_arr=None, wave_ref=None, sigma_clip=None):
    """Inverse-variance weighted coadd (optionally interpolated onto wave_ref)."""
    sel_flux = flux_arr[indices]
    sel_err = err_arr[indices]

    if wave_arr is not None and wave_ref is not None:
        wave_sel = wave_arr[indices]
        n_sel, n_ref = sel_flux.shape[0], wave_ref.shape[0]
        flux_interp = np.empty((n_sel, n_ref), dtype=float)
        err_interp = np.empty((n_sel, n_ref), dtype=float)

        for i in range(n_sel):
            w_i, f_i, e_i = wave_sel[i], sel_flux[i], sel_err[i]
            if w_i[0] > w_i[-1]:
                w_i, f_i, e_i = w_i[::-1], f_i[::-1], e_i[::-1]
            flux_interp[i] = np.interp(wave_ref, w_i, f_i)
            err_interp[i] = np.interp(wave_ref, w_i, e_i)

        sel_flux, sel_err = flux_interp, err_interp

    if sigma_clip is not None:
        n_fibers, n_wave = sel_flux.shape
        clip_mask = np.ones_like(sel_flux, dtype=bool)
        for j in range(n_wave):
            flux_at_wave = sel_flux[:, j]
            med = np.nanmedian(flux_at_wave)
            mad = np.nanmedian(np.abs(flux_at_wave - med))
            if mad > 0:
                clip_mask[:, j] = np.abs(flux_at_wave - med) <= sigma_clip * 1.4826 * mad
    else:
        clip_mask = None

    denom = np.square(sel_err)
    if err_floor > 0:
        denom = denom + err_floor**2

    w = np.zeros_like(sel_err, dtype=float)
    mask = np.isfinite(denom) & (denom > 0)
    if clip_mask is not None:
        mask = mask & clip_mask
    w[mask] = 1.0 / denom[mask]

    num = np.nansum(w * sel_flux, axis=0)
    den = np.nansum(w, axis=0)

    coadd_flux = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    coadd_err = np.sqrt(1.0 / np.maximum(den, 1e-300))
    return coadd_flux, coadd_err


def median_coadd(flux_arr, indices, wave_arr=None, wave_ref=None,
                continuum_normalize=False, median_filter_size=51,
                spline_s=None, spline_k=3, spline_pad=50):
    """Median coadd (optionally interpolated onto wave_ref and continuum-normalized)."""
    sel_flux = flux_arr[indices]

    if wave_arr is not None and wave_ref is not None:
        wave_sel = wave_arr[indices]
        n_sel, n_ref = sel_flux.shape[0], wave_ref.shape[0]
        flux_interp = np.empty((n_sel, n_ref), dtype=float)

        for i in range(n_sel):
            w_i, f_i = wave_sel[i], sel_flux[i]
            if w_i[0] > w_i[-1]:
                w_i, f_i = w_i[::-1], f_i[::-1]
            flux_interp[i] = np.interp(wave_ref, w_i, f_i)

        sel_flux = flux_interp

    continua = None
    if continuum_normalize:
        sel_flux, continua = normalize_spectra_by_continuum(
            sel_flux,
            median_filter_size=median_filter_size,
            spline_s=spline_s,
            spline_k=spline_k,
            spline_pad=spline_pad,
        )

    coadd_flux = np.nanmedian(sel_flux, axis=0)
    mad = np.nanmedian(np.abs(sel_flux - coadd_flux), axis=0)
    coadd_err = 1.4826 * mad / np.sqrt(sel_flux.shape[0])
    return coadd_flux, coadd_err, continua


def coadd_obj_sky(
    spec_band,
    obj_inds,
    sky_inds,
    sigma_clip=3.0,
    weighting_method="snr",
    continuum_normalize=False,
    median_filter_size=51,
    spline_s=None,
    spline_k=3,
    spline_pad=50,
):
    """
    Coadd object and sky fibers for one band.
    
    Uses improved SNR-based weighting with per-wavelength soft outlier detection.

    Parameters
    ----------
    spec_band : dict
        Spectral data with keys 'flux' and 'wave'
    obj_inds : array-like
        Indices of object fibers
    sky_inds : array-like
        Indices of sky fibers
    sigma_clip : float
        Outlier suppression threshold (in MAD units, default: 3.0)
    weighting_method : str
        "snr" (recommended) or "flux" for comparison
    continuum_normalize : bool
        If True, normalize by continuum before coadding (default: False)
        median_filter_size : int
            Window size for pre-smoothing in continuum estimation
        spline_s : float or None
            Spline smoothing factor (None estimates from data)
        spline_k : int
            Spline order for continuum estimation
        spline_pad : int
            Reflect padding size before spline fit

    Returns
    -------
    dict with keys:
        wave, obj_flux, obj_err, sky_flux, sky_err,
        obj_inds, sky_inds, obj_weights, sky_weights, obj_continua
    """
    flux_arr = spec_band["flux"]
    wave_arr = spec_band["wave"]

    wave_ref = wave_arr[obj_inds[0]]

    obj_flux, obj_err, obj_weights, obj_continua = weighted_coadd(
        flux_arr,
        obj_inds,
        wave_arr=wave_arr,
        wave_ref=wave_ref,
        sigma_clip=sigma_clip,
        weighting_method=weighting_method,
        continuum_normalize=continuum_normalize,
        median_filter_size=median_filter_size,
        spline_s=spline_s,
        spline_k=spline_k,
        spline_pad=spline_pad,
    )

    sky_flux, sky_err, sky_continua = median_coadd(
        flux_arr,
        sky_inds,
        wave_arr=wave_arr,
        wave_ref=wave_ref,
        continuum_normalize=continuum_normalize,
        median_filter_size=median_filter_size,
        spline_s=spline_s,
        spline_k=spline_k,
        spline_pad=spline_pad,
    )

    return {
        "wave": wave_ref,
        "obj_flux": obj_flux,
        "obj_err": obj_err,
        "sky_flux": sky_flux,
        "sky_err": sky_err,
        "obj_inds": np.array(obj_inds),
        "sky_inds": np.array(sky_inds),
        "obj_weights": obj_weights,
        "sky_weights": None,  # median coadd has no weights
        "obj_continua": obj_continua,  # None if continuum_normalize=False
        "sky_continua": sky_continua,  # None if continuum_normalize=False
    }