"""Local-disk ZTF matchfile pipeline.

Ported from ``~/projects/ztf-ssl-transformer/scripts/ztf_tools.py`` (which
descends from Burdge's Bulk_LS pipeline).  The matchfiles live at::

    /mnt/hypernova/ztf/matchfiles/<field4>/data_<field4>_<ccd2>_<quad>_<filt>.h5

and are HDF5 files with one source per row keyed by Pan-STARRS / Gaia ID.
Compared with the IRSA `nph_light_curves` cone-search:

* No network round-trip — much faster
* Times are converted to BJD_TCB (proper barycentric, dynamical-time
  scale) using ``astropy.Time.light_travel_time`` at Palomar
* Sensible quality cuts: per-epoch flag == 0, IQR outlier rejection,
  flux-error rejection, NaN drop

Public API:
- ``get_lightcurve(ra, dec, ps_id=None, filters='gri')`` — one-call
  pipeline that returns ``{filter: {'time': ..., 'flux': ..., 'flux_err': ...}}``
- ``find_ps_id(ra, dec)`` — look up Pan-STARRS / Gaia ID at a position
- ``MATCHFILE_DIR`` — default location, override-able

If the HDF5 files are missing (e.g. running off-host), the functions raise
``FileNotFoundError`` and the caller can fall back to
``astrotools.ztf.download_lightcurve`` (the IRSA route).
"""

from __future__ import annotations

import os

import numpy as np

from .fields import get_field_id

MATCHFILE_DIR = "/mnt/hypernova/ztf/matchfiles"

# Filter conventions used in the matchfile filename suffix
FILTER_SUFFIX = {"g": "zg", "r": "zr", "i": "zi"}


def _getobj(ps_id: int, fname: str):
    """Extract a single source's raw lightcurve from one HDF5 matchfile.

    Returns ``(times_jd, flux, flux_err, flag, pid, flux_ref)`` or ``None``
    if the source isn't present.
    """
    import h5py

    f = h5py.File(fname, "r")
    sources = np.array(f["data"]["sources"]["gaia_id"])
    idx = np.where(sources == ps_id)
    if len(idx[0]) == 0:
        f.close()
        return None

    flux_ref = 10 ** (-0.4 * f["data"]["sources"][idx]["mag_ref"])
    exposures = f["data"]["exposures"]
    times = exposures["jd"]
    pid = exposures["pid"]

    n_exp = len(times)
    index = np.linspace(0, n_exp - 1, n_exp) + idx[0] * n_exp
    index = index.flatten().astype(int)

    sourcedata = f["data"]["sourcedata"]
    data = sourcedata[index]
    flux = data["flux"]
    flux_err = data["flux_err"]
    flag = data["flag"]
    f.close()
    return times, flux, flux_err, flag, pid, flux_ref


def _bjd_convert(times_mjd, ra, dec, telescope: str = "Palomar"):
    """Convert MJD timestamps (UTC at observatory) to BJD_TCB."""
    from astropy.time import Time
    from astropy.coordinates import EarthLocation, SkyCoord
    import astropy.units as u

    t = Time(times_mjd, format="mjd", scale="utc")
    t2 = t.tcb
    c = SkyCoord(ra, dec, unit="deg")
    obs = EarthLocation.of_site(telescope)
    delta = t2.light_travel_time(c, kind="barycentric", location=obs)
    return t2 + delta


def _clip_iqr(t, y, dy, n_iqr: float = 10.0):
    """Drop points beyond ``n_iqr * IQR`` from the median flux."""
    med = np.median(y)
    q75, q25 = np.percentile(y, [75, 25])
    iqr = q75 - q25
    keep = (y > med - n_iqr * iqr) & (y < med + n_iqr * iqr)
    return t[keep], y[keep], dy[keep]


def _clip_flux_err(t, y, dy, n_sigma: float = 3.0):
    """Drop points whose flux errors are > ``n_sigma`` above the median err."""
    med_err = np.median(dy)
    std_err = np.std(dy)
    keep = dy < med_err + n_sigma * std_err
    return t[keep], y[keep], dy[keep]


def _extract_filter(ps_id: int, field_ccd_quads, filt_suffix: str,
                    matchfile_dir: str = MATCHFILE_DIR):
    """Pull and combine matchfile rows for one filter across all (field, ccd,
    quad) tuples covering the source.  Apply per-epoch flag + outlier cuts.

    Returns ``(t_mjd, flux, flux_err)`` or ``None`` if no usable data.
    """
    times_acc, flux_acc, ferr_acc, flag_acc, ref_fluxes = [], [], [], [], []

    for field, ccd, quad in field_ccd_quads:
        fname = (f"{matchfile_dir}/{field:04d}/"
                 f"data_{field:04d}_{ccd:02d}_{quad:1d}_{filt_suffix}.h5")
        if not os.path.exists(fname):
            continue
        try:
            res = _getobj(ps_id, fname)
        except Exception:
            continue
        if res is None:
            continue
        bjd, flux, ferr, flag, pid, flux_ref = res
        good = ~np.isnan(flux)
        if len(flag_acc) == 0:
            flag_acc = flag[good]
            times_acc = bjd[good]
            ferr_acc = ferr[good]
            flux_acc = flux[good]
            ref_fluxes.append(flux_ref)
        else:
            flag_acc = np.hstack((flag_acc, flag[good]))
            times_acc = np.hstack((times_acc, bjd[good]))
            flux_acc = np.hstack((flux_acc, flux[good]))
            ferr_acc = np.hstack((ferr_acc, ferr[good]))

    if len(times_acc) == 0:
        return None

    t = np.array(times_acc) - 2400000.5  # JD → MJD
    y = np.array(flux_acc) + np.max(ref_fluxes)  # offset back to absolute flux
    dy = np.array(ferr_acc)
    fl = np.array(flag_acc)

    ok = fl == 0
    t, y, dy = t[ok], y[ok], dy[ok]
    ok = ~np.isnan(y)
    t, y, dy = t[ok], y[ok], dy[ok]
    if len(t) < 3:
        return None
    t, y, dy = _clip_iqr(t, y, dy)
    if len(t) < 3:
        return None
    t, y, dy = _clip_flux_err(t, y, dy)
    if len(t) < 3:
        return None
    return t, y, dy


def find_ps_id(ra: float, dec: float,
               matchfile_dir: str = MATCHFILE_DIR) -> tuple[int, float]:
    """Find the Pan-STARRS / Gaia ID of the nearest source to ``(ra, dec)``.

    Searches the r-band matchfile first (most likely to exist), then g, then i.
    Returns ``(ps_id, offset_arcsec)``.
    """
    import h5py

    field_ccd_quads = get_field_id(ra, dec)
    if not field_ccd_quads:
        raise ValueError(f"No ZTF field covers (ra={ra}, dec={dec})")

    for suffix in ["zr", "zg", "zi"]:
        for field, ccd, quad in field_ccd_quads:
            fname = (f"{matchfile_dir}/{int(field):04d}/"
                     f"data_{int(field):04d}_{int(ccd):02d}_{int(quad):1d}_{suffix}.h5")
            if not os.path.exists(fname):
                continue
            try:
                f = h5py.File(fname, "r")
                src_ra = np.array(f["data"]["sources"]["ra"])
                src_dec = np.array(f["data"]["sources"]["decl"])
                cos_dec = np.cos(np.deg2rad(dec))
                dist = np.sqrt(((src_ra - ra) * cos_dec) ** 2 + (src_dec - dec) ** 2)
                nearest = int(np.argmin(dist))
                ps_id = int(f["data"]["sources"][nearest]["gaia_id"])
                offset = float(dist[nearest] * 3600.0)
                f.close()
                return ps_id, offset
            except Exception:
                continue
    raise FileNotFoundError(
        f"No matchfile found for (ra={ra}, dec={dec}) in {matchfile_dir}")


def read_matchfile_lcs_batched(
    field: int,
    ccd: int,
    quad: int,
    ra_targets,
    dec_targets,
    filters: str = "gr",
    match_radius_arcsec: float = 3.0,
    matchfile_dir: str = MATCHFILE_DIR,
    apply_quality_cuts: bool = True,
) -> dict:
    """Batched read of raw lightcurves for many targets in one (field, ccd, quad).

    Each filter's matchfile is opened **once**, rather than once per source.
    This is the right primitive for bulk pipelines (SSL inference, demo
    data prep, ranking pipelines) — much faster than calling
    :func:`get_lightcurve` in a loop for thousands of targets that fall
    in the same matchfile.

    Parameters
    ----------
    field, ccd, quad : int
        ZTF (field, ccd, quad) identifying the matchfile triplet.
    ra_targets, dec_targets : array-like of float
        Sky positions of the targets to extract (degrees, ICRS).
    filters : str
        Subset of ``'gri'`` to attempt.  Filters whose matchfile is absent
        are silently skipped.
    match_radius_arcsec : float
        Maximum cross-match radius from each target to a matchfile source.
    matchfile_dir : str
        Root directory of the matchfile tree.
    apply_quality_cuts : bool
        If True, drop epochs with ``flag != 0`` or non-finite calibrated
        flux / flux_err.  Independent of any further outlier clipping.

    Returns
    -------
    dict
        ``{target_idx: {filter_letter: {"time": bjd, "flux": cal_flux,
        "flux_err": flux_err, "ps_id": int}}}`` keyed by positional index
        into the ``ra_targets`` array.  Targets with no match in any
        filter are absent from the dict.
    """
    import h5py

    ra_targets = np.asarray(ra_targets, dtype=np.float64)
    dec_targets = np.asarray(dec_targets, dtype=np.float64)
    n_targets = len(ra_targets)
    radius_deg2 = (match_radius_arcsec / 3600.0) ** 2

    out: dict = {}

    for f_letter in filters:
        if f_letter not in FILTER_SUFFIX:
            continue
        suffix = FILTER_SUFFIX[f_letter]
        path = (f"{matchfile_dir}/{field:04d}/"
                f"data_{field:04d}_{ccd:02d}_{quad:1d}_{suffix}.h5")
        if not os.path.exists(path):
            continue

        try:
            f = h5py.File(path, "r")
        except Exception:
            continue
        try:
            try:
                sources = f["data"]["sources"]
                src_ra = sources["ra"][:].astype(np.float64)
                src_dec = sources["decl"][:].astype(np.float64)
                mag_ref_all = sources["mag_ref"][:].astype(np.float64)
                gaia_id_all = sources["gaia_id"][:]
                bjd = f["data"]["exposures"]["bjd"][:].astype(np.float64)
                n_exp = len(bjd)
                sourcedata = f["data"]["sourcedata"]
            except Exception:
                # Corrupt/unreadable header for this matchfile — skip the band.
                continue

            for ti in range(n_targets):
                rt = float(ra_targets[ti])
                dt = float(dec_targets[ti])
                cos_dec = float(np.cos(np.deg2rad(dt)))
                d2 = ((src_ra - rt) * cos_dec) ** 2 + (src_dec - dt) ** 2
                si = int(np.argmin(d2))
                if d2[si] > radius_deg2:
                    continue

                try:
                    rows = np.arange(n_exp, dtype=np.int64) + si * n_exp
                    sd = sourcedata[rows]
                    diff_flux = sd["flux"].astype(np.float64)
                    diff_ferr = sd["flux_err"].astype(np.float64)
                    flag = sd["flag"]
                except Exception:
                    # Corrupt sourcedata block for this row — skip this target.
                    continue

                ref_flux = 10.0 ** (-0.4 * float(mag_ref_all[si]))
                cal_flux = diff_flux + ref_flux

                if apply_quality_cuts:
                    keep = (
                        (flag == 0)
                        & np.isfinite(cal_flux)
                        & np.isfinite(diff_ferr)
                        & (cal_flux > 0)
                    )
                else:
                    keep = np.ones(len(cal_flux), dtype=bool)

                if keep.sum() < 1:
                    continue

                lc = {
                    "time": bjd[keep],
                    "flux": cal_flux[keep],
                    "flux_err": diff_ferr[keep],
                    "ps_id": int(gaia_id_all[si]),
                }
                out.setdefault(ti, {})[f_letter] = lc
        finally:
            try:
                f.close()
            except Exception:
                pass

    return out


def get_lightcurve(
    ra: float | None = None,
    dec: float | None = None,
    ps_id: int | None = None,
    filters: str = "gri",
    matchfile_dir: str = MATCHFILE_DIR,
) -> dict:
    """One-call ZTF lightcurve pipeline using on-disk matchfiles.

    Parameters
    ----------
    ra, dec : float
        Source position in degrees (ICRS).  Required.
    ps_id : int, optional
        Pan-STARRS / Gaia matchfile ID.  If omitted, looked up via
        ``find_ps_id`` (nearest source in the matchfile to (ra, dec)).
    filters : str
        Which ZTF filters to extract; subset of ``'gri'``.
    matchfile_dir : str
        Path to the matchfile root directory.

    Returns
    -------
    dict
        ``{filter: {'time': BJD_TCB days, 'flux': flux, 'flux_err': err}}``
        for filters that had data.  Empty dict if the source has no
        matchfile coverage.
    """
    if ra is None or dec is None:
        raise ValueError("ra and dec are required")

    field_ccd_quads = get_field_id(ra, dec)
    if not field_ccd_quads:
        return {}

    if ps_id is None:
        ps_id, _ = find_ps_id(ra, dec, matchfile_dir=matchfile_dir)

    lcs: dict = {}
    for f_letter in filters:
        if f_letter not in FILTER_SUFFIX:
            continue
        suffix = FILTER_SUFFIX[f_letter]
        result = _extract_filter(ps_id, field_ccd_quads, suffix, matchfile_dir)
        if result is None:
            continue
        t_mjd, y, dy = result
        bjd = _bjd_convert(t_mjd, ra, dec)
        lcs[f_letter] = {
            "time": bjd.value,
            "flux": y,
            "flux_err": dy,
            "ps_id": ps_id,
        }
    return lcs
