"""Field-level QA primitives for LLAMAS IFU pointings.

Program-agnostic building blocks shared by any LLAMAS reduction QA. Drivers
(which figures to make, for which programme) belong in the programme's own
repo; everything here is reusable.

Motivating history (2026-08-31 audit of the ATLAS follow-up fields):

  * ``robust_source_fiber`` ranks fibres by total summed flux with no
    astrometry, no sky subtraction, and no per-benchside correction. Because
    the benchside pedestals differ by tens of per cent, fibres on the
    high-pedestal benchsides win in *every* field. :func:`hot_fibre_mask`
    detects those recurrences empirically.
  * Total counts are dominated by narrow sky emission, so a sky fibre outranks
    a faint star. :func:`continuum_level` measures the sky-subtracted
    continuum instead, which is what actually distinguishes them.
  * The pipeline whitelight ``img`` is a ``griddata`` Delaunay interpolation of
    scattered fibre values; its triangulation facets read as structure that is
    not there. :func:`smoothed_field` uses normalized convolution, which
    respects the irregular sampling.
  * No WCS ships with the reduced products, but the RAW MEF headers do carry
    RA/DEC (:func:`field_radec`), so a pointing-level sky cutout
    (:func:`dss_cutout`) can at least show how crowded a field is.
"""
from __future__ import annotations

import os
from collections import Counter

import numpy as np

__all__ = ["SKY_WINDOWS", "continuum_level", "hot_fibre_mask",
           "smoothed_field", "dss_cutout", "field_radec"]

# Airglow features excluded when measuring a continuum level.
SKY_WINDOWS = [(5570, 5585), (6290, 6310), (6355, 6375), (5885, 5905)]

HIPS2FITS = "https://alasky.u-strasbg.fr/hips-image-services/hips2fits"


# ── per-fibre statistics ──────────────────────────────────────────────────
def continuum_level(wave, flux, lo=4700.0, hi=6900.0, sky_windows=None,
                    trim_pct=90.0, min_pix=100):
    """Robust continuum level of one fibre, in counts per pixel.

    ``flux`` must be the SKY-SUBTRACTED plane (``RSSArm.flux``), not
    ``RSSArm.counts``: the raw plane is dominated by sky continuum common to
    every fibre, which swamps a faint source and makes the statistic useless
    for ranking.

    Sky windows and the brightest ``100 - trim_pct`` per cent of pixels are
    dropped before taking the median, killing residual airglow and cosmics.
    Returns NaN if too few pixels survive.
    """
    wave = np.asarray(wave, float)
    flux = np.asarray(flux, float)
    m = np.isfinite(wave) & np.isfinite(flux) & (wave > lo) & (wave < hi)
    for a, b in (SKY_WINDOWS if sky_windows is None else sky_windows):
        m &= ~((wave > a) & (wave < b))
    if m.sum() < min_pix:
        return np.nan
    v = flux[m]
    return float(np.median(v[v <= np.percentile(v, trim_pct)]))


def hot_fibre_mask(field_rss, top_k=8, min_fields=2, n_exp=3):
    """Fibres that top the summed-flux ranking in several unrelated fields.

    A given fibre cannot hold a different science target in field after field,
    so any fibre recurring in the top ``top_k`` of ``min_fields`` or more
    pointings is instrumental (hot fibre, or simply a high-pedestal benchside).

    Parameters
    ----------
    field_rss : dict
        ``{field_name: [RSSArm, ...]}``. Only the first ``n_exp`` are used.

    Returns
    -------
    dict with ``hot`` (sorted fibre list), ``per_field`` (top-k per field) and
    ``counts`` (recurrence count per masked fibre).
    """
    tops = {}
    for name, rl in field_rss.items():
        rl = list(rl)[:n_exp]
        if not rl:
            continue
        nf = min(r.n_fiber for r in rl)
        persum = np.array([np.nansum(r.flux[:nf], axis=1) for r in rl])
        mn = np.nanmin(persum, axis=0)
        tops[name] = [int(i) for i in np.argsort(mn)[::-1][:top_k]]
    c = Counter()
    for v in tops.values():
        c.update(v)
    hot = sorted(f for f, n in c.items() if n >= min_fields)
    return dict(hot=hot, per_field=tops, top_k=top_k, min_fields=min_fields,
                counts={str(f): n for f, n in c.items() if n >= min_fields})


# ── field reconstruction ──────────────────────────────────────────────────
def smoothed_field(x, y, values, sigma=1.2, grid_n=200, min_weight=1e-3):
    """Gaussian-smoothed field map by NORMALIZED CONVOLUTION.

    Accumulates ``values`` and a hit-count onto a common grid, smooths both,
    and divides. This handles the irregular fibre sampling correctly and
    introduces no triangulation, unlike interpolating the scattered points.

    Intended as a VIEWING AID -- the eye integrates a smoothed map far better
    than a speckled scatter of ~2400 fibres, and sources a few counts per pixel
    above background are invisible in the latter. Show it alongside the raw
    per-fibre values, never instead of them.

    Returns ``(img, extent)`` with ``img`` indexed [ix, iy] and NaN where no
    fibre contributed.
    """
    from scipy.ndimage import gaussian_filter
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    v = np.asarray(values, float)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(v)
    if ok.sum() < 10:
        return None, None
    x, y, v = x[ok], y[ok], v[ok]
    x0, x1, y0, y1 = x.min(), x.max(), y.min(), y.max()
    cell = max(x1 - x0, y1 - y0) / (grid_n - 1)
    ix = np.clip(((x - x0) / cell).round().astype(int), 0, grid_n - 1)
    iy = np.clip(((y - y0) / cell).round().astype(int), 0, grid_n - 1)
    num = np.zeros((grid_n, grid_n))
    den = np.zeros((grid_n, grid_n))
    np.add.at(num, (ix, iy), v)
    np.add.at(den, (ix, iy), 1.0)
    sig_px = max(sigma / cell, 0.8)
    sn = gaussian_filter(num, sig_px)
    sd = gaussian_filter(den, sig_px)
    img = sn / np.maximum(sd, 1e-9)
    img[sd < min_weight] = np.nan
    return img, [x0, x1, y0, y1]


# ── sky context ───────────────────────────────────────────────────────────
def field_radec(mef_path):
    """Pointing (RA, Dec) in degrees from a raw LLAMAS MEF primary header.

    The reduced products carry no WCS, but the raw headers do carry the
    telescope pointing.
    """
    from astropy.io import fits
    try:
        h = fits.getheader(mef_path, 0)
    except Exception:
        return None, None
    ra, dec = h.get("RA"), h.get("DEC")
    if ra is None or dec is None:
        return None, None
    return float(ra), float(dec)


def dss_cutout(ra_deg, dec_deg, fov_arcsec=90.0, px=420, cache_dir=None,
               hips="CDS/P/DSS2/color", fmt="jpg"):
    """DSS (or any HiPS) cutout via CDS hips2fits, cached on disk.

    Uses plain ``urllib`` so it works without astroquery. Returns an image
    array suitable for ``imshow``, or None if the fetch fails (offline runs
    degrade to no panel rather than raising).
    """
    from urllib.parse import quote
    from urllib.request import urlopen
    import matplotlib.pyplot as plt

    cache_dir = cache_dir or os.path.expanduser("~/.cache/astrotools/hips")
    os.makedirs(cache_dir, exist_ok=True)
    tag = hips.replace("/", "_")
    p = os.path.join(
        cache_dir,
        f"{tag}_{ra_deg:.5f}{dec_deg:+.5f}_{fov_arcsec:.0f}as_{px}.{fmt}")
    if not os.path.isfile(p):
        url = (f"{HIPS2FITS}?hips={quote(hips, safe='')}"
               f"&ra={ra_deg:.6f}&dec={dec_deg:.6f}"
               f"&fov={fov_arcsec / 3600.0:.6f}"
               f"&width={px}&height={px}&format={fmt}")
        try:
            with urlopen(url, timeout=60) as r:
                data = r.read()
            if len(data) < 500:
                return None
            with open(p, "wb") as fh:
                fh.write(data)
        except Exception:
            return None
    try:
        return plt.imread(p)
    except Exception:
        return None
