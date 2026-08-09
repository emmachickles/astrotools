"""ATLAS light-curve preprocessing for BLS validation pipelines.

Extracted from ``injection_recovery_atlas.py`` to be reusable across
cross-match validation, injection-recovery, and candidate vetting scripts.
"""

from __future__ import annotations

import numpy as np


def clip_iqr(t, y, dy, mag=None, pos_iqr=3, neg_iqr=10):
    """Asymmetric IQR clipping matching the original ATLAS BLS pipeline.

    Clips at *pos_iqr* × IQR above the median (removes positive outliers
    aggressively) and *neg_iqr* × IQR below the median (preserves deep
    eclipses / dips).

    Parameters
    ----------
    t, y, dy : array-like
        Time, flux, flux-error arrays.
    mag : array-like or None
        Magnitude array (carried along if supplied).
    pos_iqr : float
        Positive-outlier clipping threshold in IQR units.
    neg_iqr : float
        Negative-outlier clipping threshold in IQR units.

    Returns
    -------
    (t, y, dy) or (t, y, dy, mag) — clipped arrays.
    """
    q3, q1 = np.percentile(y, [75, 25])
    iqr = (q3 - q1) / 2

    # Clip positive outliers (tight)
    good = (y - np.median(y)) < pos_iqr * iqr
    t, y, dy = t[good], y[good], dy[good]
    if mag is not None:
        mag = mag[good]

    # Clip negative outliers (loose — preserves eclipses)
    good = (np.median(y) - y) < neg_iqr * iqr
    t, y, dy = t[good], y[good], dy[good]
    if mag is not None:
        mag = mag[good]

    # Remove non-positive errors
    good = dy > 0
    t, y, dy = t[good], y[good], dy[good]
    if mag is not None:
        mag = mag[good]

    if mag is not None:
        return t, y, dy, mag
    return t, y, dy


def preprocess_atlas_lc(lc_dict, filt_select="both", pos_iqr=3, neg_iqr=10):
    """Preprocess a raw ATLAS light curve for metric computation.

    Matches the original ATLAS BLS pipeline preprocessing:

    1. Keep only finite, positive-flux points with positive errors
    2. Match filter medians (shift o-band to c-band median)
    3. Asymmetric IQR clipping
    4. Normalize flux to median = 1

    Parameters
    ----------
    lc_dict : dict
        Output of ``astrotools.atlas.load_lightcurve()`` with keys
        ``time``, ``flux``, ``flux_err``, ``filter`` (and optionally ``mag``).
    filt_select : {"both", "o", "c"}
        Which ATLAS filter(s) to keep.
    pos_iqr : float
        Positive-outlier clipping threshold (IQR units).
    neg_iqr : float
        Negative-outlier clipping threshold (IQR units).

    Returns
    -------
    dict with ``time``, ``flux``, ``flux_err``, ``n_obs``, ``mag_median``,
    ``mad``, or ``None`` on failure (too few points, etc.).
    """
    if lc_dict is None:
        return None

    t = np.asarray(lc_dict["time"], dtype=np.float64)
    ujy = np.asarray(lc_dict["flux"], dtype=np.float64)
    dujy = np.asarray(lc_dict["flux_err"], dtype=np.float64)
    filt = np.asarray(lc_dict["filter"])
    mag = np.asarray(lc_dict.get("mag", []), dtype=np.float64)
    has_mag = len(mag) == len(t)

    # ── Keep only good data (finite, positive flux and errors) ───────────
    good = np.isfinite(ujy) & (ujy > 0) & np.isfinite(dujy) & (dujy > 0)
    t, ujy, dujy, filt = t[good], ujy[good], dujy[good], filt[good]
    if has_mag:
        mag = mag[good]

    if len(t) < 50:
        return None

    # ── Filter selection / median matching ───────────────────────────────
    # Filter values: "o"/"c" from text, or 0/1 from HDF5 (handled below)
    c_mask = (filt == "c") | (filt == 0) | (filt == b"c")
    o_mask = (filt == "o") | (filt == 1) | (filt == b"o")

    if filt_select == "both":
        if c_mask.sum() > 10 and o_mask.sum() > 10:
            med_c = np.median(ujy[c_mask])
            med_o = np.median(ujy[o_mask])
            ujy[o_mask] += med_c - med_o
    elif filt_select == "o":
        sel = o_mask
        t, ujy, dujy = t[sel], ujy[sel], dujy[sel]
        if has_mag:
            mag = mag[sel]
    elif filt_select == "c":
        sel = c_mask
        t, ujy, dujy = t[sel], ujy[sel], dujy[sel]
        if has_mag:
            mag = mag[sel]

    if len(t) < 50:
        return None

    # ── Asymmetric IQR clipping ──────────────────────────────────────────
    if has_mag:
        t, ujy, dujy, mag = clip_iqr(t, ujy, dujy, mag=mag,
                                       pos_iqr=pos_iqr, neg_iqr=neg_iqr)
    else:
        t, ujy, dujy = clip_iqr(t, ujy, dujy, pos_iqr=pos_iqr,
                                 neg_iqr=neg_iqr)

    if len(t) < 50:
        return None

    # ── Normalize flux to median = 1 ────────────────────────────────────
    med_flux = np.median(ujy)
    if med_flux <= 0:
        return None
    flux = ujy / med_flux
    flux_err = dujy / med_flux

    # ── Magnitude stats ─────────────────────────────────────────────────
    if has_mag:
        good_mag = np.isfinite(mag)
        mag_median = float(np.median(mag[good_mag])) if good_mag.sum() > 10 else np.nan
        mad = float(np.median(np.abs(mag[good_mag] - mag_median))) if good_mag.sum() > 10 else np.nan
    else:
        mag_median = np.nan
        mad = np.nan

    return {
        "time": t,
        "flux": flux,
        "flux_err": flux_err,
        "n_obs": len(t),
        "mag_median": mag_median,
        "mad": mad,
    }


def preprocess_atlas_lc_hdf5(h5, idx, filt_select="both",
                              pos_iqr=3, neg_iqr=10):
    """Preprocess a single ATLAS LC directly from an open HDF5 file.

    This is the batch-processing variant that avoids the overhead of
    ``load_lightcurve()`` when iterating over many sources.

    Parameters
    ----------
    h5 : h5py.File
        Open HDF5 handle (read-only).
    idx : int
        Index into the source arrays.
    filt_select : {"both", "o", "c"}
    pos_iqr, neg_iqr : float

    Returns
    -------
    dict or None — same format as ``preprocess_atlas_lc()``.
    """
    off_start = int(h5["offsets"][idx])
    off_end = int(h5["offsets"][idx + 1])
    if off_end <= off_start:
        return None

    mjd = h5["mjd"][off_start:off_end]
    ujy = h5["ujy"][off_start:off_end]
    dujy = h5["dujy"][off_start:off_end]
    filt = h5["filt"][off_start:off_end]
    mag = h5["mag"][off_start:off_end]

    # Keep only good data (finite, positive flux and errors)
    good = np.isfinite(ujy) & (ujy > 0) & np.isfinite(dujy) & (dujy > 0)
    mjd, ujy, dujy, filt, mag = (
        mjd[good], ujy[good], dujy[good], filt[good], mag[good],
    )

    if len(mjd) < 50:
        return None

    # Match filter medians before combining (shift o to c)
    if filt_select == "both":
        c_mask = filt == 0
        o_mask = filt == 1
        if c_mask.sum() > 10 and o_mask.sum() > 10:
            med_c = np.median(ujy[c_mask])
            med_o = np.median(ujy[o_mask])
            ujy[o_mask] += med_c - med_o
    elif filt_select == "o":
        sel = filt == 1
        mjd, ujy, dujy, mag = mjd[sel], ujy[sel], dujy[sel], mag[sel]
    elif filt_select == "c":
        sel = filt == 0
        mjd, ujy, dujy, mag = mjd[sel], ujy[sel], dujy[sel], mag[sel]

    if len(mjd) < 50:
        return None

    # Asymmetric IQR clipping
    mjd, ujy, dujy, mag = clip_iqr(mjd, ujy, dujy, mag=mag,
                                     pos_iqr=pos_iqr, neg_iqr=neg_iqr)

    if len(mjd) < 50:
        return None

    # Normalize flux to median = 1
    med_flux = np.median(ujy)
    if med_flux <= 0:
        return None
    flux = ujy / med_flux
    flux_err = dujy / med_flux

    # Magnitude stats
    good_mag = np.isfinite(mag)
    mag_median = float(np.median(mag[good_mag])) if good_mag.sum() > 10 else np.nan
    mad_val = float(np.median(np.abs(mag[good_mag] - mag_median))) if good_mag.sum() > 10 else np.nan

    return {
        "time": mjd,
        "flux": flux,
        "flux_err": flux_err,
        "n_obs": len(mjd),
        "mag_median": mag_median,
        "mad": mad_val,
    }
