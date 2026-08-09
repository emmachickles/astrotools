"""ZTF DR light-curve downloader (IRSA `nph_light_curves` API).

The IRSA ZTF lightcurve endpoint returns time-tagged photometry for
sources in the public ZTF DR catalogues:

    https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves
        ?POS=CIRCLE+<RA>+<DEC>+<RADIUS_DEG>
        &BAD_CATFLAGS_MASK=32768
        &FORMAT=ipac_table

Returned columns include hjd, mag, magerr, catflags, filtercode (zg, zr,
zi), oid, etc.  Multiple objids can land in the cone — the helper here
returns *all* of them and lets the caller filter by ``oid`` if needed.

We cache the raw IPAC tables under ``$HOME/.astrotools/cache/ztf/`` so
repeated queries don't beat on IRSA.
"""

from __future__ import annotations

import os
import urllib.request
import urllib.parse
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from astropy.io import ascii
from astropy.table import Table

ZTF_LC_URL = "https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves"
DEFAULT_CACHE = os.path.expanduser("~/.astrotools/cache/ztf")
DEFAULT_RADIUS_ARCSEC = 2.0  # cone radius


def _cache_path(ra: float, dec: float, radius_arcsec: float, cache_dir: str) -> str:
    name = f"ztf_lc_{ra:.5f}_{dec:+.5f}_r{radius_arcsec:.1f}.tbl"
    return os.path.join(cache_dir, name)


def download_lightcurve(
    ra: float,
    dec: float,
    radius_arcsec: float = DEFAULT_RADIUS_ARCSEC,
    cache_dir: str | None = None,
    refresh: bool = False,
    bad_catflags_mask: int = 32768,
    timeout: float = 60.0,
) -> Table:
    """Download a ZTF DR light curve from IRSA for a single source position.

    Parameters
    ----------
    ra, dec : float
        Position in degrees (ICRS).
    radius_arcsec : float
        Cone radius in arcseconds.  Default 2"; broaden if catalog
        association is uncertain.
    cache_dir : str, optional
        On-disk cache directory.  Defaults to ``~/.astrotools/cache/ztf``.
    refresh : bool
        If True, force a re-download even if the cache file exists.
    bad_catflags_mask : int
        IRSA flag mask for bad catalogue rows (default 32768; see
        https://irsa.ipac.caltech.edu/data/ZTF/docs/ZSDS_Catalogs.pdf).
    timeout : float
        HTTP timeout in seconds.

    Returns
    -------
    astropy.table.Table
        IPAC-format lightcurve table with columns:
        ``oid``, ``hjd``, ``mag``, ``magerr``, ``catflags``, ``filtercode``,
        ``ra``, ``dec``, etc.
    """
    cache_dir = cache_dir or DEFAULT_CACHE
    os.makedirs(cache_dir, exist_ok=True)
    path = _cache_path(ra, dec, radius_arcsec, cache_dir)

    if (not refresh) and os.path.isfile(path) and os.path.getsize(path) > 100:
        return ascii.read(path, format="ipac")

    radius_deg = radius_arcsec / 3600.0
    qs = urllib.parse.urlencode({
        "POS": f"CIRCLE {ra:.6f} {dec:+.6f} {radius_deg:.6f}",
        "BAD_CATFLAGS_MASK": bad_catflags_mask,
        "FORMAT": "ipac_table",
    })
    url = f"{ZTF_LC_URL}?{qs}"

    with urllib.request.urlopen(url, timeout=timeout) as r:
        body = r.read().decode("utf-8", errors="replace")

    with open(path, "w") as f:
        f.write(body)

    return ascii.read(path, format="ipac")


@dataclass
class ZTFFilteredLC:
    """One ZTF filter's light curve, cleaned of obvious bad rows."""
    filter: str          # 'zg' / 'zr' / 'zi'
    hjd: np.ndarray      # heliocentric JD
    mag: np.ndarray
    magerr: np.ndarray
    oid: np.ndarray | None = None


def split_by_filter(
    table: Table,
    oid: int | None = None,
    drop_catflags: bool = True,
) -> dict[str, ZTFFilteredLC]:
    """Split an IRSA ZTF lightcurve into per-filter arrays.

    Parameters
    ----------
    table : astropy.table.Table
        Table returned by ``download_lightcurve``.
    oid : int, optional
        If given, restrict to rows with this ``oid``.  Useful when the
        cone search returned multiple sources.
    drop_catflags : bool
        If True, drop rows where ``catflags != 0``.

    Returns
    -------
    dict
        ``{filter_name: ZTFFilteredLC}`` for filters present in the data.
    """
    if oid is not None and "oid" in table.colnames:
        table = table[table["oid"] == oid]
    if drop_catflags and "catflags" in table.colnames:
        table = table[table["catflags"] == 0]

    out = {}
    if "filtercode" not in table.colnames:
        return out
    for f in np.unique(table["filtercode"]):
        sel = table["filtercode"] == f
        sub = table[sel]
        out[str(f)] = ZTFFilteredLC(
            filter=str(f),
            hjd=np.asarray(sub["hjd"], dtype=float),
            mag=np.asarray(sub["mag"], dtype=float),
            magerr=np.asarray(sub["magerr"], dtype=float),
            oid=np.asarray(sub["oid"]) if "oid" in sub.colnames else None,
        )
    return out


def phase_fold(
    time: np.ndarray,
    period: float,
    t_zero: float = 0.0,
) -> np.ndarray:
    """Phase-fold a time array given period (same units as time).

    Returns an array of phases in [0, 1).
    """
    return np.mod((np.asarray(time, dtype=float) - t_zero) / period, 1.0)


def list_unique_oids(table: Table) -> list[tuple[int, int]]:
    """Return [(oid, n_rows), ...] sorted by row count, descending.

    Useful when the cone search returns multiple ZTF sources and you
    need to pick the brightest / most-observed counterpart.
    """
    if "oid" not in table.colnames:
        return []
    oids, counts = np.unique(table["oid"], return_counts=True)
    pairs = [(int(o), int(c)) for o, c in zip(oids, counts)]
    return sorted(pairs, key=lambda x: -x[1])
