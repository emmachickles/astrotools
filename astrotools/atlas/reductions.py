"""Per-source reductions on ATLAS forced-photometry light curves.

These helpers compose the primitives in ``lightcurves.py``, ``quality.py``,
and ``photometry.py`` into one-call workflows that are usable as-is by
downstream pipelines (Stage 3 photometric characterization, per-target
scatter monitoring, etc.).
"""

from __future__ import annotations

from typing import List, Dict, Any

import numpy as np
import pandas as pd

from ..stats import mad
from .lightcurves import load_lightcurve
from .quality import apply_quality_cuts

# Below this sample count the Spearman estimator on |ujy-median| vs chi_n
# is too noisy to act on — we emit NaN instead of a meaningless number.
_MIN_N_FOR_BLEND_FLAG = 30


def _compute_blend_flag(ujy, chi_n, med):
    """Spearman ρ(|ujy − median|, chi_n). A strong positive correlation
    indicates the PSF fit is systematically worse during flux excursions
    — the classic signature of a blended neighbor contaminating the
    forced-PSF aperture.

    Returns (rho, p_value, median_chi_n, frac_chi_n_gt_5). All NaN if
    there are too few finite samples.
    """
    ujy = np.asarray(ujy, dtype=float)
    chi_n = np.asarray(chi_n, dtype=float)
    finite = np.isfinite(ujy) & np.isfinite(chi_n)
    if int(finite.sum()) < _MIN_N_FOR_BLEND_FLAG:
        return float("nan"), float("nan"), float("nan"), float("nan")
    u = ujy[finite]
    c = chi_n[finite]
    median_chi_n = float(np.median(c))
    frac_gt_5 = float(np.mean(c > 5.0))
    # SciPy's Spearman is slow on huge arrays but fine at per-source scale.
    try:
        from scipy.stats import spearmanr
        rho, p = spearmanr(np.abs(u - med), c)
        return float(rho), float(p), median_chi_n, frac_gt_5
    except Exception:
        return float("nan"), float("nan"), median_chi_n, frac_gt_5


def per_source_mad(
    source_id,
    *,
    atlas_dir=None,
    min_epochs: int = 30,
) -> List[Dict[str, Any]]:
    """Compute per-filter MAD(uJy) for a single ATLAS source.

    Steps: load text LC with quality columns -> apply ATLAS quality cuts ->
    split by filter -> require ``n_kept >= min_epochs`` per filter ->
    report ``median(uJy)`` and ``MAD(uJy)`` for each surviving filter.

    Parameters
    ----------
    source_id : int | str | Path
        Gaia DR3 source id, or a path to an ATLAS text LC file.
    atlas_dir : str | Path | None
        ATLAS root override (passed through to ``load_lightcurve``).
    min_epochs : int, default 30
        Minimum surviving epochs per filter.

    Returns
    -------
    list of dict
        One dict per filter that passes. Empty list if the file is
        missing or no filter survives the minimum-epochs requirement.
        Each dict has keys: ``source_id``, ``filter``, ``n_kept``,
        ``n_cut``, ``median_uJy``, ``mad_uJy``, ``ra``, ``dec``.
    """
    lc = load_lightcurve(
        source_id,
        atlas_dir=atlas_dir,
        include_quality_cols=True,
        bjd=False,
    )
    if lc is None:
        return []

    df = pd.DataFrame({
        "ujy":     lc["flux"],
        "dujy":    lc["flux_err"],
        "filter":  lc["filter"],
        "err":     lc["err"],
        "x":       lc["x"],
        "y":       lc["y"],
        "maj":     lc["maj"],
        "min":     lc["min"],
        "apfit":   lc["apfit"],
        "mag5sig": lc["mag5sig"],
        "chi_n":   lc["chi_n"],
    })

    # Raw ATLAS data occasionally has non-finite ujy (rare but real).
    # Drop these before anything else so they can't pollute the
    # quality-cut masks or the final MAD.
    df = df[np.isfinite(df["ujy"])]

    mask, _ = apply_quality_cuts(df)
    df_kept = df[mask]
    df_cut = df[~mask]

    results: List[Dict[str, Any]] = []
    for filt in ("o", "c"):
        kept = df_kept[df_kept["filter"] == filt]
        cut = df_cut[df_cut["filter"] == filt]
        n_kept = len(kept)
        if n_kept < min_epochs:
            continue
        ujy = kept["ujy"].to_numpy(float)
        chi = kept["chi_n"].to_numpy(float)
        med_ujy = float(np.median(ujy))
        rho, p_val, med_chi, frac_chi_gt_5 = _compute_blend_flag(
            ujy, chi, med_ujy,
        )
        results.append({
            "source_id": int(source_id) if not isinstance(source_id, str)
                         or source_id.isdigit() else source_id,
            "filter": filt,
            "n_kept": n_kept,
            "n_cut": int(len(cut)),
            "median_uJy": med_ujy,
            "mad_uJy": mad(ujy),
            # Blend-contamination flags (chi_n preserved in the per-epoch
            # data; these are per-source summaries). A strong positive
            # ``blend_spearman_rho`` is the signature that the apparent
            # variability is a blended neighbor, not the WD.
            "median_chi_n": med_chi,
            "frac_chi_n_gt_5": frac_chi_gt_5,
            "blend_spearman_rho": rho,
            "blend_spearman_p": p_val,
            "ra": float(lc["ra"]),
            "dec": float(lc["dec"]),
        })
    return results
