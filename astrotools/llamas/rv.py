"""Radial velocities from LLAMAS RSS, zero-pointed on the airglow [O I] lines.

Motivation: the pipeline transfers a *static* reference-arc wavelength solution
(arcTransfer) and applies at most an optional per-fiber sky-line xshift — it is
NOT tied to a same-night ThAr per exposure. So the absolute zero-point drifts
(flexure) by tens of km/s. We re-anchor each exposure on the airglow [O I]
5577.338 Å line (green arm), which sits at ~0 velocity in the topocentric frame,
then measure the stellar RV from broad He lines, then correct to the barycentre.

    v_helio = v_star(raw)  -  v_zeropoint([O I])  +  v_barycentric

Works on the brightest source fiber (airglow zero-point is per-fiber; coadding
fibers with different WAVE solutions smears the line). Light deps only
(numpy/scipy/astropy) — runs outside the heavy `llamas` env.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

C_KMS = 299792.458

# Las Campanas Observatory (Magellan Baade) — hardcoded to avoid the online
# site registry.
LCO_LON_DEG = -70.6926
LCO_LAT_DEG = -29.0146
LCO_HEIGHT_M = 2380.0

# Rest (air) wavelengths, Å.
OI_SKY = {"5577": 5577.338, "6300": 6300.304}
# VFTS 243 (O7 V) green-arm stellar RV lines. Hα excluded — LMC nebular fill-in.
STELLAR_LINES = {"HeII_5411": 5411.52, "HeI_5876": 5875.62}


def _gauss_line(x, amp, cen, sigma, slope, intercept):
    return amp * np.exp(-0.5 * ((x - cen) / sigma) ** 2) + slope * (x - cen) + intercept


def fit_line(wave, flux, line0, half_window=8.0, err=None, emission=None):
    """Fit a Gaussian+linear-continuum to one line; return (centroid, sigma_cen, fwhm_kms, ok).

    ``emission=None`` auto-detects sign from the data; True/False forces it.
    ``sigma_cen`` is the 1-sigma centroid uncertainty (km/s) from the covariance.
    """
    m = (wave > line0 - half_window) & (wave < line0 + half_window) & np.isfinite(flux)
    if m.sum() < 6:
        return None
    x, y = wave[m], flux[m]
    w = err[m] if err is not None else None
    cont = np.median(y)
    depth = y - cont
    if emission is None:
        emission = np.nanmax(depth) >= -np.nanmin(depth)
    # Seed the centroid at the observed extremum (broad O-star lines can sit
    # several Å off rest), and sigma at ~3 Å (vsini-broadened).
    ext = np.nanargmax(depth) if emission else np.nanargmin(depth)
    amp0 = depth[ext] or 1.0
    p0 = [amp0, x[ext], 3.0, 0.0, cont]
    try:
        popt, pcov = curve_fit(_gauss_line, x, y, p0=p0,
                               sigma=w, absolute_sigma=(w is not None), maxfev=20000)
    except (RuntimeError, ValueError):
        return None
    cen, sig = popt[1], abs(popt[2])
    cen_err = float(np.sqrt(pcov[1, 1])) if np.all(np.isfinite(pcov)) else np.nan
    # reject nonsense fits
    if not (line0 - half_window < cen < line0 + half_window) or sig <= 0 or sig > half_window:
        return None
    return dict(centroid=cen, cen_err_kms=C_KMS * cen_err / line0,
                fwhm_kms=C_KMS * 2.355 * sig / line0, amp=popt[0])


def oi_zeropoint(sky_wave, sky_flux, line="5577", err=None):
    """[O I] airglow zero-point velocity (km/s) from ONE fiber's sky spectrum.

    +v means the wave scale reads high; subtract from a stellar line velocity.
    """
    line0 = OI_SKY[line]
    fit = fit_line(sky_wave, sky_flux, line0, half_window=6.0, err=err, emission=True)
    if fit is None:
        return None
    return dict(v_kms=C_KMS * (fit["centroid"] - line0) / line0,
                v_err_kms=fit["cen_err_kms"], centroid=fit["centroid"], line=line)


def oi_zeropoint_global(rss, line="5577", min_amp=40.0, max_abs_v=250.0,
                        only_benchside=None):
    """Robust [O I] zero-point (km/s) = median over fibers with a real sky model.

    The pipeline zeroes SKY on the brightest (source) fibers, so the zero-point
    must come from the sky fibers. The airglow line is at ~0 topocentric velocity,
    so the median measured [O I] velocity across sky fibers is the wavelength
    zero-point (flexure). Pass ``only_benchside`` (e.g. '4B') to restrict to one
    detector — flexure varies per benchside, so the source's own benchside is the
    most accurate zero-point.
    """
    line0 = OI_SKY[line]
    vs = []
    for i in range(rss.n_fiber):
        if only_benchside is not None and rss.benchside is not None \
                and rss.benchside[i] != only_benchside:
            continue
        w, sk = rss.wave[i], rss.sky[i]
        m = (w > line0 - 6) & (w < line0 + 6) & np.isfinite(sk)
        if m.sum() < 5 or np.nanmax(sk[m]) < min_amp:   # no airglow (source fiber)
            continue
        fit = fit_line(w, sk, line0, half_window=6.0, emission=True)
        if fit is None:
            continue
        v = C_KMS * (fit["centroid"] - line0) / line0
        if abs(v) < max_abs_v:
            vs.append(v)
    if len(vs) < 5:
        return None
    vs = np.array(vs)
    med = float(np.median(vs))
    mad = float(1.4826 * np.median(np.abs(vs - med)))
    return dict(v_kms=med, v_std_kms=mad, v_err_kms=mad / np.sqrt(len(vs)),
                n_fibers=len(vs), line=line, benchside=only_benchside)


def barycentric_kms(ra_deg, dec_deg, mjd_utc):
    """Barycentric velocity correction (km/s) to ADD to a topocentric RV, at LCO."""
    from astropy.coordinates import SkyCoord, EarthLocation
    from astropy.time import Time
    import astropy.units as u
    loc = EarthLocation.from_geodetic(lon=LCO_LON_DEG * u.deg, lat=LCO_LAT_DEG * u.deg,
                                      height=LCO_HEIGHT_M * u.m)
    sc = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg)
    t = Time(mjd_utc, format="mjd", scale="utc", location=loc)
    return float(sc.radial_velocity_correction("barycentric", obstime=t)
                 .to(u.km / u.s).value)


def measure_epoch_rv(rss, fiber=None, oi_line="5577", stellar_lines=STELLAR_LINES):
    """Measure the heliocentric stellar RV for one RSS arm (brightest fiber).

    v_helio = mean(v_star_line) - v_[OI] + v_bary. Returns per-line detail + summary.
    """
    from .rss import source_fibers
    if fiber is None:
        fiber = int(source_fibers(rss, 1)[0])
    w = rss.wave[fiber]
    fl = rss.flux[fiber]
    er = rss.error[fiber] if rss.error is not None else None
    order = np.argsort(w)
    w = w[order]; fl = fl[order]
    er = er[order] if er is not None else None

    # Zero-point from the sky fibers on the SOURCE's benchside (flexure is
    # per-detector); fall back to the global median if too few sky fibers there.
    zp = None
    if rss.sky is not None:
        bs = rss.benchside[fiber] if rss.benchside is not None else None
        if bs is not None:
            zp = oi_zeropoint_global(rss, line=oi_line, only_benchside=bs)
        if zp is None:
            zp = oi_zeropoint_global(rss, line=oi_line)
    lines = {}
    for name, l0 in stellar_lines.items():
        fit = fit_line(w, fl, l0, half_window=14.0, err=er, emission=False)
        if fit is None:
            continue
        # quality cuts: reject implausible widths / poorly-constrained centroids
        if not (80.0 < fit["fwhm_kms"] < 550.0) or fit["cen_err_kms"] > 40.0:
            continue
        lines[name] = dict(v_raw_kms=C_KMS * (fit["centroid"] - l0) / l0,
                           v_err_kms=fit["cen_err_kms"], fwhm_kms=fit["fwhm_kms"])
    hdr = rss.header
    ra = float(hdr.get("RA")); dec = float(hdr.get("DEC"))
    mjd = float(hdr.get("MJD-OBS", hdr.get("MJD")))
    vbary = barycentric_kms(ra, dec, mjd)

    v_zp = zp["v_kms"] if zp else 0.0
    if lines:
        vraw = np.array([d["v_raw_kms"] for d in lines.values()])
        werr = np.array([1.0 / max(d["v_err_kms"], 1.0) ** 2 for d in lines.values()])
        v_star_topo = float(np.sum(vraw * werr) / np.sum(werr)) - v_zp
        v_helio = v_star_topo + vbary
    else:
        v_star_topo = v_helio = np.nan

    return dict(fiber=fiber, mjd=mjd, arm=rss.arm,
                oi_zeropoint=zp, lines=lines,
                v_zeropoint_kms=v_zp, v_bary_kms=vbary,
                v_star_topo_kms=v_star_topo, v_helio_kms=v_helio)
