"""Metrics for discriminating real vs false-positive BLS detections.

Computes metrics from three domains:
  1. BLS periodogram shape (peak isolation, harmonic structure)
  2. Phase-folded light curve (eclipse depth, SNR, shape quality)
  3. Time-domain noise structure (von Neumann ratio, autocorrelation)
"""

from __future__ import annotations

import numpy as np

from ..periodogram import compute_bls, find_peaks, significance
from ..time.series import bin_phase_curve, center_eclipse_phases, phase_fold

TESS_MIN_PERIOD_MIN = 5.0


def compute_periodogram_metrics(
    t,
    f,
    f_err,
    period_min_bls,
    min_period_min=TESS_MIN_PERIOD_MIN,
    max_period_min=500.0,
):
    """Compute metrics from the BLS periodogram shape.

    Parameters
    ----------
    t, f, f_err : array-like
        Time, flux, and flux error arrays.
    period_min_bls : float
        Best BLS period in minutes.
    min_period_min, max_period_min : float
        Search range in minutes.

    Returns
    -------
    dict
        Keys: sig, best_period_min, best_power, peak_ratio,
        harm_ratio_half, harm_ratio_double, n_peaks_above_half,
        power_concentration, periodogram_snr.
    """
    min_p = min_period_min / 1440.0
    max_p = max_period_min / 1440.0
    baseline = float(np.ptp(t))
    max_p = min(max_p, baseline / 4.0)

    periods, power = compute_bls(
        t, f, flux_err=f_err,
        min_period=min_p, max_period=max_p,
        remove_tess_harmonics=False,
    )
    sig_val = significance(power)

    peaks_p, peaks_pow = find_peaks(periods, power, n=50)

    best_pow = peaks_pow[0]
    best_p_min = peaks_p[0] * 1440

    peak_ratio = (
        best_pow / peaks_pow[1]
        if len(peaks_pow) > 1 and peaks_pow[1] > 0
        else np.inf
    )

    def power_at_period(target_p_day):
        idx = np.argmin(np.abs(periods - target_p_day))
        return power[idx]

    best_p_day = peaks_p[0]
    harm_half = power_at_period(best_p_day / 2) / best_pow if best_pow > 0 else 0
    harm_double = power_at_period(best_p_day * 2) / best_pow if best_pow > 0 else 0

    n_above_half = sum(1 for p in peaks_pow if p > 0.5 * best_pow)

    total_power = np.sum(power)
    power_conc = best_pow / total_power if total_power > 0 else 0

    med_power = np.median(power)
    mad_power = np.median(np.abs(power - med_power))
    periodogram_snr = (
        (best_pow - med_power) / (1.4826 * mad_power) if mad_power > 0 else 0
    )

    return {
        "sig": sig_val,
        "best_period_min": best_p_min,
        "best_power": best_pow,
        "peak_ratio": peak_ratio,
        "harm_ratio_half": harm_half,
        "harm_ratio_double": harm_double,
        "n_peaks_above_half": n_above_half,
        "power_concentration": power_conc,
        "periodogram_snr": periodogram_snr,
    }


def compute_phase_fold_metrics(t, f, f_err, period_day, q=0.05):
    """Compute metrics from the phase-folded light curve.

    Parameters
    ----------
    t, f, f_err : array-like
        Time, flux, and flux error arrays.
    period_day : float
        Period in days.
    q : float
        Transit duty cycle (fractional width).

    Returns
    -------
    dict or None
        Keys: depth, depth_snr, scatter_ratio, in_out_mean_diff,
        chi2_flat, binned_amplitude, transit_fraction, phase_coverage,
        sharpness, smoothness.  Returns None if insufficient data.
    """
    n_bins = 50
    phases = phase_fold(t, period_day)
    phases = center_eclipse_phases(phases, f)

    bc, bf, be = bin_phase_curve(phases, f, f_err, n_bins=n_bins, n_cycles=1)
    good = np.isfinite(bf)
    if good.sum() < 10:
        return None

    bc_g, bf_g, be_g = bc[good], bf[good], be[good]

    half_q = q / 2
    in_mask_binned = (bc_g < half_q) | (bc_g > 1 - half_q)
    out_mask_binned = ~in_mask_binned

    in_mask_raw = (phases < half_q) | (phases > 1 - half_q)
    out_mask_raw = ~in_mask_raw

    # Depth metrics
    if out_mask_binned.sum() > 0 and in_mask_binned.sum() > 0:
        median_out = np.median(bf_g[out_mask_binned])
        min_in = np.min(bf_g[in_mask_binned])
        depth = median_out - min_in
    else:
        median_out = np.median(bf_g)
        depth = np.max(bf_g) - np.min(bf_g)

    # Depth SNR
    if out_mask_raw.sum() > 10:
        out_vals = f[out_mask_raw]
        mad_out = np.median(np.abs(out_vals - np.median(out_vals)))
        depth_snr = depth / (1.4826 * mad_out) if mad_out > 0 else 0
    else:
        depth_snr = 0

    # Scatter ratio
    if in_mask_raw.sum() > 5 and out_mask_raw.sum() > 10:
        in_vals = f[in_mask_raw]
        mad_in = np.median(np.abs(in_vals - np.median(in_vals)))
        scatter_ratio = mad_in / mad_out if mad_out > 0 else np.nan
    else:
        scatter_ratio = np.nan

    # In vs out mean flux difference
    if in_mask_raw.sum() > 5 and out_mask_raw.sum() > 10:
        in_out_mean_diff = np.median(f[out_mask_raw]) - np.median(f[in_mask_raw])
    else:
        in_out_mean_diff = 0

    # Chi-squared against flat model
    flat = np.median(bf_g)
    if be_g.min() > 0:
        chi2_flat = np.sum(((bf_g - flat) / be_g) ** 2) / len(bf_g)
    else:
        chi2_flat = (
            np.sum((bf_g - flat) ** 2) / (np.std(bf_g) ** 2 * len(bf_g))
            if np.std(bf_g) > 0
            else 0
        )

    binned_amplitude = np.max(bf_g) - np.min(bf_g)
    transit_fraction = in_mask_raw.sum() / len(f)
    phase_coverage = good.sum() / n_bins

    # Eclipse sharpness
    bin_width = 1.0 / n_bins
    narrow_mask = (bc_g < 1.5 * bin_width) | (bc_g > 1 - 1.5 * bin_width)
    wide_mask = (bc_g < 3.5 * bin_width) | (bc_g > 1 - 3.5 * bin_width)
    if narrow_mask.sum() > 0 and wide_mask.sum() > 0:
        depth_narrow = median_out - np.min(bf_g[narrow_mask])
        depth_wide = median_out - np.min(bf_g[wide_mask])
        sharpness = depth_narrow / depth_wide if depth_wide > 0 else 1.0
    else:
        sharpness = 1.0

    # Binned curve smoothness
    sorted_idx = np.argsort(bc_g)
    bf_sorted = bf_g[sorted_idx]
    diffs = np.diff(bf_sorted)
    smoothness = np.std(diffs) if len(diffs) > 2 else np.nan

    return {
        "depth": depth,
        "depth_snr": depth_snr,
        "scatter_ratio": scatter_ratio,
        "in_out_mean_diff": in_out_mean_diff,
        "chi2_flat": chi2_flat,
        "binned_amplitude": binned_amplitude,
        "transit_fraction": transit_fraction,
        "phase_coverage": phase_coverage,
        "sharpness": sharpness,
        "smoothness": smoothness,
    }


def count_eclipses(t, f, period_day, q=0.05, depth_threshold=0.5):
    """Count distinct eclipse events and measure depth consistency.

    Parameters
    ----------
    t, f : array-like
        Time and flux arrays.
    period_day : float
        Orbital period in days.
    q : float
        Transit duty cycle.
    depth_threshold : float
        Minimum depth relative to expected for counting.

    Returns
    -------
    dict
        Keys: n_eclipses, eclipse_depth_mean, eclipse_depth_std,
        eclipse_depth_cv.
    """
    phases = phase_fold(t, period_day)
    phases = center_eclipse_phases(phases, f)

    half_q = q / 2
    in_transit = (phases < half_q) | (phases > 1 - half_q)

    if in_transit.sum() < 3:
        return {
            "n_eclipses": 0,
            "eclipse_depth_mean": 0,
            "eclipse_depth_std": 0,
            "eclipse_depth_cv": np.nan,
        }

    orbit = np.floor((t - t.min()) / period_day).astype(int)
    unique_orbits = np.unique(orbit[in_transit])
    out_median = np.median(f[~in_transit]) if (~in_transit).sum() > 0 else 1.0

    depths = []
    for orb in unique_orbits:
        mask = in_transit & (orbit == orb)
        if mask.sum() < 2:
            continue
        depths.append(out_median - np.median(f[mask]))

    depths = np.array(depths)
    positive_depths = depths[depths > 0]

    n_eclipses = len(positive_depths)
    if n_eclipses > 0:
        mean_d = np.mean(positive_depths)
        std_d = np.std(positive_depths)
        cv = std_d / mean_d if mean_d > 0 else np.nan
    else:
        mean_d = std_d = 0
        cv = np.nan

    return {
        "n_eclipses": n_eclipses,
        "eclipse_depth_mean": mean_d,
        "eclipse_depth_std": std_d,
        "eclipse_depth_cv": cv,
    }


def compute_lc_metrics(t, f, t_raw=None, f_raw=None, f_detrended=None):
    """Light-curve noise structure and quality metrics.

    Parameters
    ----------
    t, f : array-like
        Preprocessed time and flux arrays.
    t_raw, f_raw : array-like, optional
        Raw (pre-detrend) time and flux for trend metrics.
    f_detrended : array-like, optional
        Detrended flux if available separately.

    Returns
    -------
    dict
        Keys: n_obs, baseline_d, mad_flux, von_neumann, autocorr_1,
        duty_cycle, cadence_cv, largest_seg_frac, n_segments,
        trend_rms, trend_var_frac, mad_highfreq, rednoise_ratio.
    """
    t = np.asarray(t)
    f = np.asarray(f)
    mad = np.median(np.abs(f - np.median(f)))
    n = len(t)

    # von Neumann ratio
    if n > 2:
        successive_diffs = np.diff(f)
        mean_sq_diff = np.mean(successive_diffs ** 2)
        var_f = np.var(f, ddof=1)
        von_neumann = mean_sq_diff / var_f if var_f > 0 else 2.0
    else:
        von_neumann = 2.0

    # Autocorrelation at lag 1
    if n > 10:
        f_centered = f - np.mean(f)
        var_f = np.var(f)
        autocorr_1 = (
            np.mean(f_centered[:-1] * f_centered[1:]) / var_f if var_f > 0 else 0.0
        )
    else:
        autocorr_1 = 0.0

    # Duty cycle
    baseline = float(np.ptp(t))
    if baseline > 0 and n > 1:
        dt_median = np.median(np.diff(np.sort(t)))
        expected_n = baseline / dt_median if dt_median > 0 else n
        duty_cycle = min(n / expected_n, 1.0) if expected_n > 0 else 1.0
    else:
        duty_cycle = 1.0

    # Cadence regularity
    if n > 2:
        dt = np.diff(np.sort(t))
        dt_positive = dt[dt > 0]
        cadence_cv = (
            np.std(dt_positive) / np.mean(dt_positive)
            if len(dt_positive) > 2
            else 0.0
        )
    else:
        cadence_cv = 0.0

    # Gap analysis
    if n > 2:
        dt = np.diff(np.sort(t))
        cadence_est = np.median(dt)
        gap_mask = dt > 5 * cadence_est
        gap_indices = np.where(gap_mask)[0]
        seg_starts = np.concatenate([[0], gap_indices + 1])
        seg_ends = np.concatenate([gap_indices + 1, [n]])
        seg_lengths = seg_ends - seg_starts
        largest_seg_frac = np.max(seg_lengths) / n
        n_segments = len(seg_lengths)
    else:
        largest_seg_frac = 1.0
        n_segments = 1

    # Trend metrics
    if f_raw is not None and len(f_raw) > 20:
        from scipy.ndimage import median_filter

        win = min(201, len(f_raw) // 3)
        if win % 2 == 0:
            win += 1
        if win >= 3:
            trend = median_filter(f_raw, size=win, mode="reflect")
            trend_rms = np.sqrt(np.mean((trend - np.median(trend)) ** 2))
            total_var = np.var(f_raw)
            trend_var = np.var(trend)
            trend_var_frac = trend_var / total_var if total_var > 0 else 0.0
        else:
            trend_rms = trend_var_frac = 0.0
    else:
        trend_rms = trend_var_frac = np.nan

    # High-frequency noise floor
    if n > 50:
        from scipy.ndimage import median_filter

        win_hf = min(51, n // 5)
        if win_hf % 2 == 0:
            win_hf += 1
        if win_hf >= 3:
            trend_local = median_filter(f, size=win_hf, mode="reflect")
            residual = f - trend_local
            mad_hf = np.median(np.abs(residual - np.median(residual)))
            rednoise_ratio = (mad - mad_hf) / mad if mad > 0 else 0.0
        else:
            mad_hf = mad
            rednoise_ratio = 0.0
    else:
        mad_hf = mad
        rednoise_ratio = 0.0

    return {
        "n_obs": n,
        "baseline_d": baseline,
        "mad_flux": mad,
        "von_neumann": von_neumann,
        "autocorr_1": autocorr_1,
        "duty_cycle": duty_cycle,
        "cadence_cv": cadence_cv,
        "largest_seg_frac": largest_seg_frac,
        "n_segments": n_segments,
        "trend_rms": trend_rms,
        "trend_var_frac": trend_var_frac,
        "mad_highfreq": mad_hf,
        "rednoise_ratio": rednoise_ratio,
    }


def compute_all_metrics(
    t,
    f,
    f_err,
    period_min_bls,
    q=0.05,
    run_bls=True,
    max_period_min=500.0,
    t_raw=None,
    f_raw=None,
):
    """Compute all vetting metrics for one source.

    Parameters
    ----------
    t, f, f_err : array-like
        Preprocessed time, flux, and flux error.
    period_min_bls : float
        Best BLS period in minutes.
    q : float
        Transit duty cycle.
    run_bls : bool
        If True, recompute BLS periodogram metrics (requires GPU or CPU BLS).
    max_period_min : float
        Maximum search period in minutes.
    t_raw, f_raw : array-like, optional
        Raw light curve for trend metrics.

    Returns
    -------
    dict or None
        Combined metrics from all domains.  Returns None if phase-fold
        metrics cannot be computed (insufficient data).
    """
    period_day = period_min_bls / 1440.0
    metrics = {}

    metrics.update(compute_lc_metrics(t, f, t_raw=t_raw, f_raw=f_raw))

    if run_bls:
        try:
            pmetrics = compute_periodogram_metrics(
                t, f, f_err, period_min_bls, max_period_min=max_period_min
            )
            metrics.update(pmetrics)
        except Exception:
            pass

    pfmetrics = compute_phase_fold_metrics(t, f, f_err, period_day, q=q)
    if pfmetrics is None:
        return None
    metrics.update(pfmetrics)

    ecl = count_eclipses(t, f, period_day, q=q)
    metrics.update(ecl)

    return metrics
