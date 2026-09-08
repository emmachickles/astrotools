"""Sky subtraction for fibre spectra, with alignment and scaling.

Moved here 2026-09-08 from atlasj1013-lightspeed-flickering/utils/llamas, which
was the only implementation -- astrotools had none, so analyses were reaching into
a programme repo for shared machinery. That repo now re-exports from here.

The two things this does that a plain sky-frame subtraction does not:

  * :func:`estimate_sky_shift` cross-correlates object against sky to find the
    sub-pixel offset before subtracting. Flexure moves the two apart by up to a
    few pixels; subtracting unaligned sky leaves P-Cygni-shaped airglow residuals
    that mimic real line asymmetry.
  * :func:`estimate_sky_scale` fits a polynomial (order configurable) rather than
    a single scalar, because fibre throughput is chromatic -- a scalar leaves the
    blue and red ends of a sky line over/under-subtracted in opposite directions.

Airglow-only wavelengths are identified by :func:`mask_sky_emission_lines` so the
fit is driven by the sky, not by the target continuum.
"""
import numpy as np


def mask_sky_emission_lines(wave_sky, flux_sky, threshold_sigma=2.5):
    """
    Create a boolean mask identifying sky emission lines.

    Uses median absolute deviation (MAD) to estimate noise robustly, then identifies
    pixels where flux exceeds median + threshold_sigma * sigma.

    Parameters
    ----------
    wave_sky : array
        Wavelength grid of the sky spectrum.
    flux_sky : array
        Sky flux.
    threshold_sigma : float
        Number of standard deviations above median to define sky lines.

    Returns
    -------
    mask : ndarray of bool
        True where flux is elevated (sky emission lines), False elsewhere.
    median : float
        Median flux used.
    sigma : float
        Estimated standard deviation.
    """
    flux_sky = np.asarray(flux_sky)
    
    good = np.isfinite(flux_sky)
    if good.sum() < 2:
        return np.zeros_like(flux_sky, dtype=bool), np.nan, np.nan
    
    median = np.median(flux_sky[good])
    # Robust sigma estimate using MAD
    mad = np.median(np.abs(flux_sky[good] - median))
    sigma = 1.4826 * mad  # convert MAD to sigma for normal distribution
    
    threshold = median + threshold_sigma * sigma
    mask = flux_sky > threshold
    
    return mask, median, sigma


def _interp_sky(wave_obj, wave_sky, flux_sky, shift_pix=0.0):
    """Interpolate sky onto the object grid after applying a pixel shift."""
    if len(wave_obj) < 2:
        return np.full_like(wave_obj, np.nan, dtype=float)

    step = np.median(np.diff(wave_obj))
    delta = shift_pix * step
    return np.interp(wave_obj, wave_sky + delta, flux_sky, left=np.nan, right=np.nan)


def estimate_sky_shift(wave_obj, flux_obj, wave_sky, flux_sky, mask=None, max_shift_pix=5, detrend=True):
    """
    Estimate a small wavelength shift (in object-pixel units) that best aligns the sky to the object.

    Parameters
    ----------
    wave_obj : array
        Wavelength grid of the object spectrum.
    flux_obj : array
        Object flux on wave_obj grid (continuum-normalized is fine).
    wave_sky : array
        Wavelength grid of the sky spectrum (may differ slightly from wave_obj).
    flux_sky : array
        Sky flux.
    mask : array of bool, optional
        Mask on wave_obj grid indicating pixels to include (e.g., sky-line regions).
    max_shift_pix : int
        Evaluate integer shifts in the range [-max_shift_pix, +max_shift_pix].
    detrend : bool
        Subtract median before correlation to reduce continuum bias.

    Returns
    -------
    shift_pix : float
        Best-fit shift in object-pixel units (can be fractional via parabolic refinement).
    corr_peak : float
        Correlation peak value at the returned shift.
    """
    wave_obj = np.asarray(wave_obj)
    flux_obj = np.asarray(flux_obj)
    wave_sky = np.asarray(wave_sky)
    flux_sky = np.asarray(flux_sky)

    if wave_obj.size == 0:
        return 0.0, np.nan

    if mask is None:
        mask = np.ones_like(wave_obj, dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != wave_obj.shape:
            raise ValueError("mask must match wave_obj shape")

    shifts = np.arange(-max_shift_pix, max_shift_pix + 1, 1, dtype=float)
    corr_vals = np.full_like(shifts, -np.inf, dtype=float)

    obj = flux_obj.copy()
    if detrend:
        obj = obj - np.nanmedian(obj[mask])

    for i, s in enumerate(shifts):
        sky_aligned = _interp_sky(wave_obj, wave_sky, flux_sky, shift_pix=s)
        good = mask & np.isfinite(obj) & np.isfinite(sky_aligned)
        if good.sum() < 8:
            continue
        sky_vec = sky_aligned[good]
        obj_vec = obj[good]
        if detrend:
            sky_vec = sky_vec - np.nanmedian(sky_vec)
        denom = np.sqrt(np.sum(obj_vec * obj_vec) * np.sum(sky_vec * sky_vec))
        if denom <= 0:
            continue
        corr_vals[i] = np.sum(obj_vec * sky_vec) / denom

    best_idx = int(np.nanargmax(corr_vals))
    best_shift = shifts[best_idx]
    best_corr = corr_vals[best_idx]

    # Parabolic refinement for sub-pixel shift if not on edge
    if 0 < best_idx < len(shifts) - 1:
        y1, y2, y3 = corr_vals[best_idx - 1: best_idx + 2]
        x1, x2, x3 = shifts[best_idx - 1: best_idx + 2]
        denom = (y1 - 2 * y2 + y3)
        if np.isfinite(denom) and denom != 0:
            x_peak = x2 + 0.5 * (y1 - y3) / denom
            best_shift = x_peak

            # Recompute correlation at refined shift
            sky_aligned = _interp_sky(wave_obj, wave_sky, flux_sky, shift_pix=best_shift)
            good = mask & np.isfinite(obj) & np.isfinite(sky_aligned)
            if good.sum() >= 8:
                sky_vec = sky_aligned[good]
                obj_vec = obj[good]
                if detrend:
                    sky_vec = sky_vec - np.nanmedian(sky_vec)
                denom2 = np.sqrt(np.sum(obj_vec * obj_vec) * np.sum(sky_vec * sky_vec))
                if denom2 > 0:
                    best_corr = np.sum(obj_vec * sky_vec) / denom2

    return float(best_shift), float(best_corr)


def estimate_sky_scale(wave_obj, flux_obj, flux_sky_aligned, mask=None, order=0):
    """
    Fit a scale (or low-order polynomial) that maps sky to object flux.

    Model: flux_obj ≈ flux_sky_aligned * P(x), where P is polynomial in scaled wavelength.

    Parameters
    ----------
    wave_obj : array
        Wavelength grid of the object spectrum.
    flux_obj : array
        Object flux on wave_obj grid.
    flux_sky_aligned : array
        Sky flux already interpolated onto wave_obj grid (and shifted if needed).
    mask : array of bool, optional
        Mask on wave_obj grid used for the fit.
    order : int
        Polynomial order (0 = single scale factor).

    Returns
    -------
    coeffs : ndarray
        Polynomial coefficients (length order+1), lowest order first.
    meta : dict
        Contains normalization used for the polynomial basis.
    """
    wave_obj = np.asarray(wave_obj)
    flux_obj = np.asarray(flux_obj)
    flux_sky_aligned = np.asarray(flux_sky_aligned)

    if mask is None:
        mask = np.ones_like(wave_obj, dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != wave_obj.shape:
            raise ValueError("mask must match wave_obj shape")

    good = mask & np.isfinite(wave_obj) & np.isfinite(flux_obj) & np.isfinite(flux_sky_aligned)
    if good.sum() < order + 2:
        return np.zeros(order + 1), {"lambda_center": np.nan, "lambda_scale": np.nan}

    lam = wave_obj[good]
    obj = flux_obj[good]
    sky = flux_sky_aligned[good]

    lam_center = 0.5 * (lam.min() + lam.max())
    lam_scale = max(lam.max() - lam.min(), 1.0)
    x = (lam - lam_center) / lam_scale

    design = [sky]
    for k in range(1, order + 1):
        design.append(sky * (x ** k))
    A = np.column_stack(design)

    coeffs, *_ = np.linalg.lstsq(A, obj, rcond=None)

    return coeffs, {"lambda_center": lam_center, "lambda_scale": lam_scale}


def subtract_sky_with_alignment(
    wave_obj,
    flux_obj,
    wave_sky,
    flux_sky,
    mask=None,
    mask_scale=None,
    max_shift_pix=5,
    scale_order=0,
):
    """
    Align and scale a sky spectrum before subtraction.

    Steps: estimate shift (cross-correlation), interpolate sky to object grid,
    fit scale (polynomial), subtract.

    Returns
    -------
    flux_sub : ndarray
        Sky-subtracted object flux on wave_obj grid.
    sky_model : ndarray
        Shifted + scaled sky on wave_obj grid.
    meta : dict
        Diagnostics: shift_pix, shift_angstrom, corr_peak, scale_coeffs.
    """
    wave_obj = np.asarray(wave_obj)
    flux_obj = np.asarray(flux_obj)
    wave_sky = np.asarray(wave_sky)
    flux_sky = np.asarray(flux_sky)

    if wave_obj.size == 0:
        return flux_obj, np.zeros_like(flux_obj), {}

    if mask is None:
        mask = np.ones_like(wave_obj, dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool)
    if mask_scale is None:
        mask_scale = mask
    else:
        mask_scale = np.asarray(mask_scale, dtype=bool)

    shift_pix, corr_peak = estimate_sky_shift(
        wave_obj,
        flux_obj,
        wave_sky,
        flux_sky,
        mask=mask,
        max_shift_pix=max_shift_pix,
    )

    sky_shifted = _interp_sky(wave_obj, wave_sky, flux_sky, shift_pix=shift_pix)

    coeffs, meta_scale = estimate_sky_scale(
        wave_obj,
        flux_obj,
        sky_shifted,
        mask=mask_scale,
        order=scale_order,
    )

    lam_center = meta_scale.get("lambda_center", np.nan)
    lam_scale = meta_scale.get("lambda_scale", np.nan)
    x = (wave_obj - lam_center) / lam_scale if np.isfinite(lam_scale) else np.zeros_like(wave_obj)

    scale_vec = np.zeros_like(wave_obj, dtype=float)
    for k, c in enumerate(coeffs):
        scale_vec += c * (x ** k)

    sky_model = sky_shifted * scale_vec
    flux_sub = flux_obj - sky_model

    step = np.median(np.diff(wave_obj)) if wave_obj.size > 1 else np.nan
    meta = {
        "shift_pix": float(shift_pix),
        "shift_angstrom": float(shift_pix * step) if np.isfinite(step) else np.nan,
        "corr_peak": float(corr_peak),
        "scale_coeffs": coeffs,
        "lambda_center": lam_center,
        "lambda_scale": lam_scale,
    }

    return flux_sub, sky_model, meta


def fit_gaussian_to_line(wave, flux, center_estimate=None, width_estimate=5):
    """
    Fit a simple Gaussian profile to a spectral line.

    Parameters
    ----------
    wave : array
        Wavelength grid.
    flux : array
        Flux values.
    center_estimate : float, optional
        Initial guess for line center (wavelength). If None, use peak location.
    width_estimate : float
        Initial guess for FWHM (Angstrom).

    Returns
    -------
    amplitude : float
        Line amplitude (peak above continuum).
    center : float
        Line center (wavelength).
    sigma : float
        Gaussian sigma (wavelength units); FWHM ≈ 2.355 * sigma.
    continuum : float
        Continuum level (baseline).
    """
    wave = np.asarray(wave, dtype=float)
    flux = np.asarray(flux, dtype=float)
    
    good = np.isfinite(flux)
    if good.sum() < 3:
        return np.nan, np.nan, np.nan, np.nan
    
    # Estimate continuum as low percentile
    continuum = np.percentile(flux[good], 10)
    flux_above = flux[good] - continuum
    
    if center_estimate is None:
        center_estimate = wave[good][np.argmax(flux_above)]
    
    sigma_estimate = width_estimate / 2.355
    
    # Simple Gaussian fit via least squares
    # model: A * exp(-0.5 * ((w - center) / sigma)^2) + continuum
    def gaussian_residuals(params):
        amp, cen, sig = params
        model = amp * np.exp(-0.5 * ((wave[good] - cen) / sig) ** 2) + continuum
        return flux[good] - model
    
    from scipy.optimize import least_squares
    
    amp_estimate = np.max(flux_above)
    try:
        result = least_squares(
            gaussian_residuals,
            [amp_estimate, center_estimate, sigma_estimate],
            bounds=([0, wave.min(), 0.1], [np.inf, wave.max(), 100]),
        )
        amplitude, center, sigma = result.x
    except Exception:
        return np.nan, np.nan, np.nan, np.nan
    
    return float(amplitude), float(center), float(sigma), float(continuum)


def subtract_sky_with_line_profiles(
    wave_obj,
    flux_obj,
    wave_sky,
    flux_sky,
    labeled_array,
    num_features,
    shift_pix=0.0,
):
    """
    Subtract sky by fitting Gaussian profiles to each identified line and scaling individually.

    Parameters
    ----------
    wave_obj : array
        Object wavelength grid.
    flux_obj : array
        Object flux.
    wave_sky : array
        Sky wavelength grid.
    flux_sky : array
        Sky flux.
    labeled_array : ndarray
        Output from scipy.ndimage.label(mask); identifies contiguous line regions.
    num_features : int
        Number of labeled regions.
    shift_pix : float
        Wavelength shift to apply (pixel units) before fitting.

    Returns
    -------
    flux_sub : ndarray
        Sky-subtracted object flux.
    sky_model : ndarray
        Per-line-scaled sky model.
    per_line_scales : list of dict
        Diagnostics for each line: {'region_label', 'scale_factor', 'obj_params', 'sky_params'}.
    """
    wave_obj = np.asarray(wave_obj, dtype=float)
    flux_obj = np.asarray(flux_obj, dtype=float)
    wave_sky = np.asarray(wave_sky, dtype=float)
    flux_sky = np.asarray(flux_sky, dtype=float)

    # Shift sky onto object wavelength grid
    sky_shifted = _interp_sky(wave_obj, wave_sky, flux_sky, shift_pix=shift_pix)
    
    # Initialize sky model
    sky_model = np.zeros_like(wave_obj, dtype=float)
    per_line_scales = []

    for region_label in range(1, num_features + 1):
        region_mask = labeled_array == region_label
        region_inds = np.where(region_mask)[0]
        
        if len(region_inds) < 5:
            # Too small; use unscaled sky
            sky_model[region_mask] = sky_shifted[region_mask]
            continue
        
        # Extract line region
        i_min, i_max = region_inds[0], region_inds[-1]
        pad = max(5, (i_max - i_min) // 3)
        i_min_fit = max(0, i_min - pad)
        i_max_fit = min(len(wave_obj) - 1, i_max + pad)
        
        wave_line = wave_obj[i_min_fit:i_max_fit+1]
        obj_line = flux_obj[i_min_fit:i_max_fit+1]
        sky_line = sky_shifted[i_min_fit:i_max_fit+1]
        
        # Fit Gaussians to object and sky line
        obj_amp, obj_cen, obj_sig, obj_cont = fit_gaussian_to_line(wave_line, obj_line)
        sky_amp, sky_cen, sky_sig, sky_cont = fit_gaussian_to_line(wave_line, sky_line)
        
        # Compute per-line transformations: center shift, width ratio, amplitude scale
        if (sky_amp > 0 and np.isfinite(obj_amp) and np.isfinite(obj_cen) and 
            np.isfinite(sky_cen) and np.isfinite(obj_sig) and np.isfinite(sky_sig) and 
            sky_sig > 0 and obj_sig > 0):
            
            delta_center = obj_cen - sky_cen  # wavelength shift for this line
            sigma_ratio = obj_sig / sky_sig    # width adjustment
            scale = obj_amp / sky_amp          # amplitude scale
            
            # Transform the sky profile to match object profile:
            # We want: wave_obj = sky_cen + (wave_sky - sky_cen) * sigma_ratio + delta_center
            # Inverting: wave_sky = sky_cen + (wave_obj - sky_cen - delta_center) / sigma_ratio
            # Interpolate sky at the inverse-transformed wavelengths
            wave_sky_equiv = sky_cen + (wave_line - sky_cen - delta_center) / sigma_ratio
            sky_line_adjusted = np.interp(wave_sky_equiv, wave_line, sky_line, left=np.nan, right=np.nan)
            
            # Apply amplitude scale
            sky_line_final = sky_line_adjusted * scale
        else:
            # Fall back to simple amplitude scaling if fits failed
            delta_center = 0.0
            sigma_ratio = 1.0
            scale = obj_amp / sky_amp if (sky_amp > 0 and np.isfinite(obj_amp)) else 1.0
            sky_line_final = sky_line * scale
        
        # Apply to sky model
        sky_model[i_min_fit:i_max_fit+1] = sky_line_final
        
        per_line_scales.append({
            'region_label': region_label,
            'scale_factor': scale,
            'delta_center': delta_center,
            'sigma_ratio': sigma_ratio,
            'obj_params': {'amplitude': obj_amp, 'center': obj_cen, 'sigma': obj_sig},
            'sky_params': {'amplitude': sky_amp, 'center': sky_cen, 'sigma': sky_sig},
        })
    
    # For regions not in the labeled array (continuum), use unscaled sky
    unlabeled = labeled_array == 0
    sky_model[unlabeled] = sky_shifted[unlabeled]
    
    flux_sub = flux_obj - sky_model
    
    return flux_sub, sky_model, per_line_scales
