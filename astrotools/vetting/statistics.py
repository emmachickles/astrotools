"""Statistical helpers for periodicity candidate vetting."""

from __future__ import annotations

import numpy as np


def compute_lc_stats(
    time,
    flux,
    flux_err,
    per_day,
    epo,
    q,
    n_bins=100,
):
    """Compute phase-folded light-curve statistics.

    Parameters
    ----------
    time : array-like
        Timestamps (e.g. BTJD).
    flux : array-like
        Normalized flux.
    flux_err : array-like
        Flux uncertainties.
    per_day : float
        Period in days.
    epo : float
        Reference epoch (same units as *time*).
    q : float
        Transit duty cycle (fractional width).
    n_bins : int
        Number of phase bins.

    Returns
    -------
    dict
        Keys: fold_depth, fold_snr, in_out_ratio, phase_chi2,
        n_eclipses, n_points.
    """
    time = np.asarray(time)
    flux = np.asarray(flux)
    flux_err = np.asarray(flux_err)

    result = {
        "fold_depth": np.nan,
        "fold_snr": np.nan,
        "in_out_ratio": np.nan,
        "phase_chi2": np.nan,
        "n_eclipses": np.nan,
        "n_points": len(time),
    }

    if len(time) < 50 or per_day <= 0:
        return result

    phases = ((time - epo) % per_day) / per_day
    phases = phases % 1.0

    edges = np.linspace(0, 1, n_bins + 1)
    bin_f = np.full(n_bins, np.nan)
    bin_e = np.full(n_bins, np.nan)

    for i in range(n_bins):
        m = (phases >= edges[i]) & (phases < edges[i + 1])
        if m.sum() < 2:
            continue
        vals = flux[m]
        bin_f[i] = np.median(vals)
        bin_e[i] = np.std(vals) / np.sqrt(m.sum())

    good = np.isfinite(bin_f)
    if good.sum() < 10:
        return result

    bf = bin_f[good]
    be = bin_e[good]

    # fold_depth
    med_flux = np.median(bf)
    if med_flux > 0:
        result["fold_depth"] = (np.max(bf) - np.min(bf)) / med_flux
    else:
        result["fold_depth"] = np.max(bf) - np.min(bf)

    # fold_snr
    scatter = np.std(bf)
    if scatter > 0:
        result["fold_snr"] = result["fold_depth"] / (
            scatter / med_flux if med_flux > 0 else scatter
        )

    # in_out_ratio
    half_q = q / 2.0
    in_transit = (phases < half_q) | (phases > 1.0 - half_q)
    out_transit = ~in_transit

    if in_transit.sum() > 5 and out_transit.sum() > 5:
        mad_in = np.median(np.abs(flux[in_transit] - np.median(flux[in_transit])))
        mad_out = np.median(np.abs(flux[out_transit] - np.median(flux[out_transit])))
        if mad_out > 0:
            result["in_out_ratio"] = mad_in / mad_out

    # phase_chi2
    flat_model = np.median(bf)
    if np.all(be > 0):
        chi2 = np.sum(((bf - flat_model) / be) ** 2)
        dof = max(1, len(bf) - 1)
        result["phase_chi2"] = chi2 / dof
    elif scatter > 0:
        chi2 = np.sum((bf - flat_model) ** 2) / scatter ** 2
        dof = max(1, len(bf) - 1)
        result["phase_chi2"] = chi2 / dof

    # n_eclipses
    if in_transit.sum() > 0:
        in_times = np.sort(time[in_transit])
        gaps = np.diff(in_times)
        result["n_eclipses"] = int(1 + np.sum(gaps > 0.5 * per_day))
    else:
        result["n_eclipses"] = 0

    return result


def classify_period(bls_period_min, true_period_min, tol=0.03):
    """Classify a BLS period against the true period.

    Parameters
    ----------
    bls_period_min, true_period_min : float
        BLS and true periods in minutes.
    tol : float
        Fractional tolerance for matching.

    Returns
    -------
    str
        One of "correct", "half", "double", "third", "triple", "wrong",
        or "unknown".
    """
    if true_period_min <= 0 or np.isnan(true_period_min):
        return "unknown"
    ratio = bls_period_min / true_period_min
    for r, label in [
        (1.0, "correct"),
        (0.5, "half"),
        (2.0, "double"),
        (1 / 3, "third"),
        (3.0, "triple"),
    ]:
        if abs(ratio - r) / r < tol:
            return label
    return "wrong"


def compute_auc(y_true, scores):
    """Compute AUC for binary classification.

    Parameters
    ----------
    y_true : array-like
        Binary labels (1 = real, 0 = fake).
    scores : array-like
        Continuous scores.

    Returns
    -------
    auc : float
        Area under the ROC curve (NaN if insufficient data).
    fpr, tpr : ndarray or None
        False/true positive rate arrays.
    """
    from sklearn.metrics import roc_auc_score, roc_curve

    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    valid = np.isfinite(scores)
    if valid.sum() < 5 or len(np.unique(y_true[valid])) < 2:
        return np.nan, None, None
    auc = roc_auc_score(y_true[valid], scores[valid])
    fpr, tpr, _ = roc_curve(y_true[valid], scores[valid])
    return auc, fpr, tpr


def compute_ks(real_vals, fake_vals):
    """KS test between real and fake distributions.

    Parameters
    ----------
    real_vals, fake_vals : array-like
        Metric values for real and fake samples.

    Returns
    -------
    stat, pval : float
        KS statistic and p-value.
    """
    from scipy import stats

    real_clean = np.asarray(real_vals, dtype=float)
    fake_clean = np.asarray(fake_vals, dtype=float)
    real_clean = real_clean[np.isfinite(real_clean)]
    fake_clean = fake_clean[np.isfinite(fake_clean)]
    if len(real_clean) < 3 or len(fake_clean) < 3:
        return np.nan, np.nan
    stat, pval = stats.ks_2samp(real_clean, fake_clean)
    return stat, pval
