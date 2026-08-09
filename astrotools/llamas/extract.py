"""Robust point-source extraction from LLAMAS RSS (faint targets, no fibre astrometry).

For a faint point source the "brightest fibre" is unreliable (per-exposure cosmic
rays / bad fibres, and a different fibre per arm). These helpers instead:
  * pick the fibre bright in EVERY exposure at a fixed pointing (cross-exposure),
  * match that sky position ACROSS ARMS via the whitelight (x, y),
  * coadd the source fibre over exposures.
Generalised from the 4U 1957+115 analysis; shared by the ATLAS/TESS panels etc.
"""
from __future__ import annotations

import numpy as np
from .whitelight import _tab, _tab_rss_offset


def robust_source_fiber(rsslist, n_top=1):
    """Fibre(s) bright in EVERY exposure (min-across-exposures ranking)."""
    nf = min(r.n_fiber for r in rsslist)
    persum = np.array([np.nansum(r.flux[:nf], axis=1) for r in rsslist])
    order = np.argsort(np.nanmin(persum, axis=0))[::-1]
    return int(order[0]) if n_top == 1 else [int(i) for i in order[:n_top]]


def source_fibers_all_arms(whitelight_path, sets, green_fiber):
    """Map a green source fibre to blue/red fibres at the same IFU (x, y).

    ``sets`` = {arm: [RSSArm, ...]} (>=1 exposure each). Returns
    ({arm: fibre}, (x, y)).
    """
    gx, gy, gf = _tab(whitelight_path, "green")
    goff = _tab_rss_offset(gf, sets["green"][0])
    sx, sy = gx[green_fiber + goff], gy[green_fiber + goff]
    fibers = {"green": green_fiber}
    for a in ("blue", "red"):
        if a not in sets or not sets[a]:
            continue
        x, y, f = _tab(whitelight_path, a)
        off = _tab_rss_offset(f, sets[a][0])
        j = int(np.nanargmin(np.hypot(x - sx, y - sy)))
        fibers[a] = j - off
    return fibers, (float(sx), float(sy))


def field_sources(rss, whitelight_path, arm=None, thresh_sigma=6.0, min_sep=2.0, max_sources=12):
    """Detect ALL point sources in the field (not just the target).

    Uses the per-benchside offset-matched whitelight: bright fibres above
    ``thresh_sigma`` robust sigma over the field background, greedily de-duplicated
    by spatial proximity (``min_sep`` in IFU units) so each star is one entry.
    Returns a list of dicts (fibre, x, y, flux, benchside), brightest first.
    """
    from .whitelight import offset_matched_whitelight
    arm = arm or rss.arm
    w = offset_matched_whitelight(whitelight_path, rss, arm=arm)
    x, y, f, bs = w["x"], w["y"], w["flux_matched"], w["benchside"]
    good = np.isfinite(f)
    bg = np.nanmedian(f[good])
    sig = 1.4826 * np.nanmedian(np.abs(f[good] - bg)) or 1.0
    cand = np.where(good & (f > bg + thresh_sigma * sig))[0]
    cand = cand[np.argsort(f[cand])[::-1]]
    picks = []
    for i in cand:
        if all(np.hypot(x[i] - p["x"], y[i] - p["y"]) > min_sep for p in picks):
            picks.append(dict(fiber=int(i), x=float(x[i]), y=float(y[i]),
                              flux=float(f[i]), benchside=bs[i]))
        if len(picks) >= max_sources:
            break
    return picks


def coadd_source(rsslist, fiber):
    """Coadd one fibre's flux over exposures (interpolated to the first's WAVE)."""
    ref = np.sort(rsslist[0].wave[fiber])
    acc = np.zeros_like(ref); n = 0
    for r in rsslist:
        w, fl = r.wave[fiber], r.flux[fiber]
        o = np.argsort(w); w, fl = w[o], fl[o]
        g = np.isfinite(w) & np.isfinite(fl)
        if g.sum() > 10:
            acc += np.interp(ref, w[g], fl[g], left=np.nan, right=np.nan); n += 1
    return ref, acc / max(n, 1)
