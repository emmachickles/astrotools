"""Small statistical helpers used across astrotools."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

#: Scale factor that converts the unscaled MAD to a Gaussian-equivalent σ.
MAD_TO_SIGMA = 1.4826


def mad(x, *, scale: float = 1.0) -> float:
    """Median absolute deviation of a 1D array.

    Parameters
    ----------
    x : array-like
        Input values. NaNs propagate.
    scale : float, default 1.0
        Multiplicative scale. Pass ``scale=MAD_TO_SIGMA`` (``1.4826``) for
        the Gaussian-σ equivalent.
    """
    x = np.asarray(x, dtype=float)
    return float(scale * np.median(np.abs(x - np.median(x))))


def running_percentile(
    x,
    y,
    *,
    percentile: float = 10.0,
    window: float,
    step: float | None = None,
    min_per_window: int = 20,
    x_range: Tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Compute a percentile of y over sliding windows in x.

    At each grid point (spaced by ``step``), includes all ``(x, y)``
    samples within ``±window/2`` of that grid point and records the
    requested percentile. Windows with fewer than ``min_per_window``
    samples return NaN so the caller can distinguish "bin empty" from
    "bin zero."

    The sliding-window formulation avoids arbitrary bin edges and lets
    resolution (``step``) be tuned independently of statistical support
    (``window``).

    Parameters
    ----------
    x, y : array-like
        1D arrays of equal length. Non-finite values in either are
        dropped up front.
    percentile : float, default 10
        Percentile to compute (0-100).
    window : float
        Full width of the sliding window in x-units.
    step : float | None
        Spacing between grid points. Defaults to ``window / 3`` (3× oversampling).
    min_per_window : int, default 20
        Minimum sample count required to report a value; otherwise NaN.
    x_range : (float, float) | None
        Restrict grid to this range. Defaults to ``(min(x), max(x))``.

    Returns
    -------
    DataFrame with columns ``x`` (grid point), ``n`` (sample count in window),
    and ``value`` (percentile, NaN if ``n < min_per_window``).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError(f"x and y shapes differ: {x.shape} vs {y.shape}")

    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if x.size == 0:
        return pd.DataFrame({"x": [], "n": [], "value": []})

    if step is None:
        step = window / 3.0

    if x_range is None:
        x_lo, x_hi = float(x.min()), float(x.max())
    else:
        x_lo, x_hi = float(x_range[0]), float(x_range[1])

    grid = np.arange(x_lo, x_hi + 0.5 * step, step)
    half = 0.5 * window

    # Sort once for O(log n) window lookup via searchsorted.
    order = np.argsort(x)
    xs, ys = x[order], y[order]

    values = np.full(len(grid), np.nan, dtype=float)
    counts = np.zeros(len(grid), dtype=int)
    for i, g in enumerate(grid):
        lo = np.searchsorted(xs, g - half, side="left")
        hi = np.searchsorted(xs, g + half, side="right")
        n = hi - lo
        counts[i] = n
        if n >= min_per_window:
            values[i] = float(np.percentile(ys[lo:hi], percentile))

    return pd.DataFrame({"x": grid, "n": counts, "value": values})
