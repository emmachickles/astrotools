"""Reduction QA panels for a LLAMAS point-source target.

Shows the pipeline flow for the source's benchside, in the light env (astropy +
astrotools; no heavy pickles): raw 2D detector -> pixel flat -> flat-corrected 2D
(raw / pixel-flat) -> white light (per-benchside offset-matched, source circled)
-> extracted raw-counts spectrum (blue/green/red).
"""
from __future__ import annotations

import glob
import os
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits

from .rss import load_rss_arm
from .extract import robust_source_fiber, source_fibers_all_arms
from .whitelight import offset_matched_whitelight

RAW = "/data/llamas/raw"


def _norm(a, lo=5, hi=99):
    v = a[np.isfinite(a)]
    return np.nanpercentile(v, lo), np.nanpercentile(v, hi)


def _raw_hdu(mef, bench, side, color):
    with fits.open(mef) as h:
        for i in range(1, len(h)):
            hd = h[i].header
            if (str(hd.get("COLOR", "")).lower() == color and str(hd.get("BENCH", "")) == str(bench)
                    and str(hd.get("SIDE", "")) == side and h[i].data is not None):
                return np.asarray(h[i].data, float)
    return None


def _pixmap_hdu(extdir, color, bench, side):
    pm = os.path.join(extdir, "flat", "pixel_maps.fits")
    if not os.path.exists(pm):
        return None
    want = f"{color}_{bench}_{side}".lower()
    with fits.open(pm) as h:
        for hdu in h[1:]:
            if str(hdu.header.get("EXTNAME", "")).lower() == want and hdu.data is not None:
                return np.asarray(hdu.data, float)
    return None


def qa_figure(green_rss, source_fiber=None, title=None, out=None):
    """QA panel for the exposure whose green RSS is ``green_rss``."""
    extdir = os.path.dirname(green_rss)
    bn = os.path.basename(green_rss)
    # Companion files are found by EXPOSURE PREFIX (LLAMAS_<date>_<time>) so this
    # works for both the original naming ("..._SCI22_mef_flat_corrected_extract_RSS_green")
    # and the rs-dev naming ("..._RSS_green").
    prefix = "_".join(bn.split("_")[:3])
    rawmef = (sorted(glob.glob(f"{RAW}/*/{prefix}*_mef.fits")) or [None])[0]
    # "..._whitelight.fits" (original) or "..._whitelight_fullpipeline.fits" (rs-dev)
    wl = sorted(glob.glob(f"{extdir}/{prefix}*whitelight*.fits"))
    wlpath = wl[0] if wl else green_rss.replace("_extract_RSS_green.fits", "") + "_whitelight.fits"

    rss = {a: load_rss_arm(green_rss.replace("_green.fits", f"_{a}.fits")) for a in ("blue", "green", "red")
           if os.path.exists(green_rss.replace("_green.fits", f"_{a}.fits"))}
    g = rss["green"]
    if source_fiber is None:
        # A single exposure's robust_source_fiber can latch onto a cosmic-ray/hot
        # fibre; the offset-matched whitelight peak is a clean spatial collapse.
        # For the *intended* target (not the brightest field source), pass source_fiber.
        try:
            _w0 = offset_matched_whitelight(wlpath, g, arm="green")
            source_fiber = int(np.nanargmax(np.nan_to_num(_w0["flux_matched"])))
        except Exception:
            source_fiber = robust_source_fiber([g])
    bs = g.benchside[source_fiber]; bench, side = bs[0], bs[1]
    try:
        fibers, (sx, sy) = source_fibers_all_arms(wlpath, {a: [rss[a]] for a in rss}, source_fiber)
    except Exception:
        fibers, (sx, sy) = {a: source_fiber for a in rss}, (None, None)

    raw2d = _raw_hdu(rawmef, bench, side, "green") if rawmef else None
    pix = _pixmap_hdu(extdir, "green", bench, side)
    corr = raw2d / np.where((pix == 0) | ~np.isfinite(pix), np.nan, pix) if (raw2d is not None and pix is not None) else None

    fig = plt.figure(figsize=(15, 7.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.25, 1])
    def imshow(ax, data, ttl, cmap="viridis", flat=False):
        ax.set_title(ttl, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
        if data is None:
            ax.text(0.5, 0.5, "n/a", ha="center", va="center", transform=ax.transAxes); ax.axis("off"); return
        v = data[np.isfinite(data)]
        if flat:
            # A pixel flat may be a genuine map OR an untouched placeholder. Distinguish
            # them by how many pixels actually differ from the median: a placeholder is
            # ~all exactly 1.0 (no stretch, log or otherwise, can reveal absent structure).
            med = np.nanmedian(v) if v.size else np.nan
            frac_dev = float(np.mean(np.abs(v - med) > 1e-6)) if v.size else 0.0
            if v.size == 0 or frac_dev < 0.05:
                ax.imshow(np.zeros_like(data), origin="lower", cmap=cmap, vmin=0, vmax=1)
                ax.text(0.5, 0.5,
                        f"PLACEHOLDER flat\nmedian = {med:.3f}\n"
                        f"only {100*frac_dev:.2f}% of pixels differ\n"
                        f"({len(np.unique(v))} unique values)\n"
                        f"-> no real correction applied",
                        ha="center", va="center", transform=ax.transAxes,
                        color="white", fontsize=8)
                return
            # genuine flat: stretch on the bulk of the distribution
            lo, hi = np.nanpercentile(v, [1, 99])
            if hi - lo < 1e-6:
                lo, hi = np.nanmin(v), np.nanmax(v)
        else:
            lo, hi = _norm(data)
        im = ax.imshow(data, origin="lower", cmap=cmap, vmin=lo, vmax=hi)
        if flat:
            from matplotlib import ticker
            cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.02,
                                    format=ticker.FormatStrFormatter("%.3f"))
            cb.ax.tick_params(labelsize=7)
            ax.set_xlabel(f"range {np.nanmin(v):.2f}-{np.nanmax(v):.2f}", fontsize=7)

    imshow(fig.add_subplot(gs[0, 0]), raw2d, f"1. Raw 2D (green {bs})")
    imshow(fig.add_subplot(gs[0, 1]), pix, f"2. Pixel flat ({bs})", cmap="magma", flat=True)
    imshow(fig.add_subplot(gs[0, 2]), corr, f"3. Flat-corrected (raw/flat, {bs})")
    axw = fig.add_subplot(gs[0, 3])
    try:
        w = offset_matched_whitelight(wlpath, g, arm="green")
        from matplotlib.colors import LogNorm
        vmax = np.nanpercentile(w["flux_matched"][np.isfinite(w["flux_matched"])], 99.5)
        axw.imshow(w["img"].T, origin="lower", extent=w["extent"], cmap="viridis",
                   norm=LogNorm(vmin=w["floor"], vmax=vmax))
        axw.plot(w["x"][source_fiber], w["y"][source_fiber], "o", mfc="none", mec="red", ms=11, mew=1.8)
        axw.set_title("4. White light (offset-matched, source ○)", fontsize=9)
    except Exception as e:
        axw.set_title("4. White light", fontsize=9); axw.text(0.5, 0.5, f"n/a\n{e}", ha="center", fontsize=6, transform=axw.transAxes)
    axw.set_xticks([]); axw.set_yticks([])

    axs = fig.add_subplot(gs[1, :])
    for a, col in (("blue", "tab:blue"), ("green", "tab:green"), ("red", "tab:red")):
        if a in rss:
            r = rss[a]; fib = fibers.get(a, source_fiber)
            w = r.wave[fib]; c = r.counts[fib] if r.counts is not None else r.flux[fib]
            o = np.argsort(w); m = np.isfinite(w[o]) & np.isfinite(c[o])
            axs.plot(w[o][m], c[o][m], lw=0.5, color=col)
    for name, l0 in (("Hγ", 4340.5), ("Hβ", 4861.3), ("He II 4686", 4685.7), ("Hα", 6562.8)):
        axs.axvline(l0, color="0.75", ls=":", lw=0.6)
    axs.set_xlim(3400, 9800); axs.set_xlabel("wavelength [Å]"); axs.set_ylabel("raw counts")
    axs.set_title("5. Extracted raw-counts spectrum (source fibre; no sky subtraction)", fontsize=9)

    fig.suptitle(title or f"{bn.replace('.fits', '')}  (source fibre {source_fiber}, benchside {bs})",
                 fontsize=11, y=1.0)
    plt.tight_layout()
    if out:
        plt.savefig(out, dpi=130, bbox_inches="tight"); print("wrote", out)
    return fig
