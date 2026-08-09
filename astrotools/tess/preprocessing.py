"""TESS light-curve preprocessing: normalization, clipping, detrending."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits as pyfits


def load_crowding(crowding_dir: str | Path = "/data/gaia/tess_crowding") -> pd.DataFrame:
    """Load all crowdedness FITS files into a DataFrame keyed by TIC ID.

    Parameters
    ----------
    crowding_dir : str or Path
        Directory containing ``crowdedness_*.fits`` files.

    Returns
    -------
    pd.DataFrame
        Columns: ``ticid`` (int64), ``crowdedness`` (float64).
    """
    crowding_dir = Path(crowding_dir)
    frames = []
    for fpath in sorted(crowding_dir.glob("crowdedness_*.fits")):
        with pyfits.open(fpath) as hdul:
            data = hdul[1].data
            chunk = pd.DataFrame({
                "ticid": np.array(data["col1_1"], dtype="U").astype(np.int64),
                "crowdedness": np.array(data["crowdedness_C"], dtype=np.float64),
            })
            frames.append(chunk)
    if not frames:
        raise RuntimeError("No crowdedness files found")
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["ticid"], keep="first")
    print(f"  Loaded {len(df)} crowdedness entries")
    return df


def preprocess_tess_lc(
    tess_lc: dict,
    period_min: float = 0.0,
    sigma_clip: float = 3.0,
    clip_iters: int = 3,
    detrend_window_hrs: float = 0.0,
) -> dict | None:
    """Preprocess a raw TESS LC: per-segment normalize, clip, detrend.

    Parameters
    ----------
    tess_lc : dict with "segments" key (from load_tess_lc)
    period_min : known/BLS period in minutes (used to set detrend window)
    sigma_clip : number of sigma for iterative clipping (0 = no clip)
    clip_iters : number of sigma-clip iterations
    detrend_window_hrs : running-median window in hours for slow-trend removal.
        If 0, auto-set to max(2 h, 10 * period).

    Returns
    -------
    dict or None
        Keys: ``time``, ``flux``, ``flux_err`` (per-point weights),
        ``time_raw``, ``flux_raw`` (globally-normalized but unclipped).
    """
    segments = tess_lc["segments"]

    # --- Step 0: build raw (globally normalized) for the raw-LC panel ---
    all_t_raw = np.concatenate([s["time"] for s in segments])
    all_f_raw = np.concatenate([s["flux"] for s in segments])
    global_med = np.median(all_f_raw)
    if global_med <= 0:
        return None
    # Hard pre-clip: drop points with raw flux > 10x global median (cosmic
    # rays, scattered-light spikes) before normalizing.
    ok_raw = all_f_raw < 10.0 * global_med
    all_t_raw = all_t_raw[ok_raw]
    all_f_raw = all_f_raw[ok_raw]
    if len(all_t_raw) < 20:
        return None
    global_med = np.median(all_f_raw)
    all_f_raw = all_f_raw / global_med

    # --- Preprocessing per segment ---
    proc_t, proc_f, proc_w = [], [], []

    for seg in segments:
        t = seg["time"].copy()
        f = seg["flux"].copy().astype(float)

        # Split into sub-segments at gaps > 5x cadence
        dt = np.diff(t)
        cadence = np.median(dt)
        gap_idx = np.where(dt > 5 * cadence)[0]
        sub_slices = np.split(np.arange(len(t)), gap_idx + 1)

        for sl in sub_slices:
            if len(sl) < 20:
                continue
            st, sf = t[sl], f[sl]

            # 1. Per-sub-segment normalization
            seg_med = np.median(sf)
            if seg_med <= 0:
                continue
            sf = sf / seg_med

            # 2. Iterative sigma clip
            clip_mask = np.ones(len(sf), dtype=bool)
            for _ in range(clip_iters):
                vals = sf[clip_mask]
                if len(vals) < 10:
                    break
                mu = np.median(vals)
                sig = np.std(vals)
                if sig <= 0:
                    break
                clip_mask = np.abs(sf - mu) < sigma_clip * sig

            st, sf = st[clip_mask], sf[clip_mask]
            if len(st) < 20:
                continue

            # 3. Slow-trend removal (running median)
            if detrend_window_hrs > 0:
                win_hrs = detrend_window_hrs
            elif period_min > 0:
                win_hrs = max(2.0, 10.0 * period_min / 60.0)
            else:
                win_hrs = 6.0
            win_pts = max(3, int(win_hrs * 60 / (cadence * 24 * 60)))
            if win_pts % 2 == 0:
                win_pts += 1
            if win_pts < len(st):
                from scipy.ndimage import median_filter
                trend = median_filter(sf, size=win_pts, mode="reflect")
                # Avoid dividing by near-zero trend values
                trend[trend < 0.5] = 1.0
                sf = sf / trend
            else:
                # Window larger than data — just normalize to median
                m = np.median(sf)
                if m > 0:
                    sf = sf / m

            # 4. Hard flux bounds: discard remaining outliers after detrend
            flux_ok = (sf > 0.2) & (sf < 5.0)
            st, sf = st[flux_ok], sf[flux_ok]
            if len(st) < 20:
                continue

            # 5. Per-point weight = 1/variance (from local scatter)
            local_std = np.std(sf)
            if local_std > 0:
                w = np.full(len(sf), 1.0 / local_std**2)
            else:
                w = np.ones(len(sf))

            proc_t.append(st)
            proc_f.append(sf)
            proc_w.append(w)

    if not proc_t:
        return None

    t_out = np.concatenate(proc_t)
    f_out = np.concatenate(proc_f)
    w_out = np.concatenate(proc_w)
    # Convert weights to pseudo-errors for bin_phase_curve
    err_out = 1.0 / np.sqrt(w_out)

    return {
        "time": t_out,
        "flux": f_out,
        "flux_err": err_out,
        "time_raw": all_t_raw,
        "flux_raw": all_f_raw,
    }
