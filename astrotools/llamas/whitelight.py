"""LLAMAS whitelight helpers — per-benchside offset-matched field reconstruction.

The pipeline whitelight (per-arm 80x80 image + per-fibre TAB of XDATA/YDATA/FLUX)
carries large static per-camera (benchside) offsets that make the raw image
blocky/banded. Matching each benchside to a common median flattens the field so
real sources stand out. Shared by MC2 and single-target analyses.

Requires the matching per-arm RSS (loaded RSSArm) to supply per-fibre BENCHSIDE
and to align the TAB↔RSS fibre order (the TAB has a few extra leading rows;
the offset is found by flux correlation).
"""
from __future__ import annotations

import numpy as np
from astropy.io import fits


def _tab(whitelight_path, arm):
    with fits.open(whitelight_path) as h:
        t = h[f"{arm.upper()}_TAB"].data
        return (t["XDATA"].astype(float), t["YDATA"].astype(float), t["FLUX"].astype(float))


def _tab_rss_offset(tab_flux, rss):
    """Leading-row offset aligning TAB[off:] to RSS fibre order (max flux correlation)."""
    rsum = np.nansum(rss.flux, axis=1)
    best, bc = 0, -2.0
    for off in range(6):
        n = min(len(tab_flux) - off, len(rsum))
        a, b = tab_flux[off:off + n], rsum[:n]
        g = np.isfinite(a) & np.isfinite(b)
        if g.sum() > 50:
            c = np.corrcoef(a[g], b[g])[0, 1]
            if c > bc:
                bc, best = c, off
    return best


def offset_matched_whitelight(whitelight_path, rss, arm=None, grid_n=200):
    """Per-benchside offset-matched whitelight for one exposure/arm.

    Returns a dict: x, y, flux_raw, flux_matched (per fibre, benchside median
    removed + common median restored), benchside, gx, gy, img (gridded matched
    image), img_raw (gridded raw), spread_pct (between-benchside offset as % of median).
    """
    arm = arm or rss.arm
    x, y, f = _tab(whitelight_path, arm)
    off = _tab_rss_offset(f, rss)
    n = min(len(x) - off, rss.n_fiber)
    x, y, f = x[off:off + n], y[off:off + n], f[off:off + n]
    bs = rss.benchside[:n]

    good = np.isfinite(f)
    gmed = np.nanmedian(f[good])
    fmatch = f.copy()
    bmeds = {}
    for b in np.unique(bs):
        m = (bs == b) & good
        if m.sum() > 5:
            bmeds[b] = np.nanmedian(f[m])
            fmatch[m] = f[m] - bmeds[b] + gmed
    spread = (max(bmeds.values()) - min(bmeds.values())) / gmed * 100 if bmeds else 0.0

    from scipy.interpolate import griddata
    gx, gy = np.mgrid[x.min():x.max():complex(grid_n), y.min():y.max():complex(grid_n)]
    floor = max(1.0, np.nanpercentile(f[good], 2))

    def grid(v):
        return griddata((x[good], y[good]), np.clip(v[good], floor, None), (gx, gy), method="linear")

    return dict(x=x, y=y, flux_raw=f, flux_matched=fmatch, benchside=bs,
                gx=gx, gy=gy, img=grid(fmatch), img_raw=grid(f),
                extent=[x.min(), x.max(), y.min(), y.max()], floor=floor, spread_pct=spread)
