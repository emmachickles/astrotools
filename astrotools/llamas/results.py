"""One machine-readable table of LLAMAS target results.

The problem this solves: conclusions were scattered across notebooks, standalone
repos and loose scripts, so "which targets are verified?" meant opening and
reading each one. Here it is a query.

One row per (target, night, arm). Analyses APPEND to the table via
:func:`upsert`, keyed on those three columns, so re-running a notebook updates
its own rows and leaves everything else alone.

    from astrotools.llamas import results as R
    df = R.load()
    R.summary(df)
    R.upsert([dict(target="ATLASJ0519", night="2026-01-14", arm="green", ...)])

Verdict vocabulary -- keep it small and mean it:
    verified        fibre confirmed astrometrically AND signal detected
    non-detection   fibre confirmed astrometrically, no signal above noise
    continuum-only  continuum detected, target lines are not
    unverified      no astrometric fibre check yet; any prior number is a claim,
                    not a measurement
    superseded      a previously reported result now known to be the wrong fibre
"""
from __future__ import annotations

import os
import csv

DEFAULT_CSV = os.path.expanduser("~/projects/llamas/results.csv")

KEY = ("target", "night", "arm")

FIELDS = [
    "target", "night", "programme", "arm",
    "n_exp", "exptime_s",
    "fibre", "benchside", "sep_arcsec", "wcs_method", "wcs_rms_arcsec",
    "continuum_cts", "snr",
    "verdict", "source", "notes",
]

VERDICTS = ("verified", "non-detection", "continuum-only", "unverified", "superseded")


def load(csv_path: str = DEFAULT_CSV):
    """Load as a DataFrame; empty (with the right columns) if absent."""
    import pandas as pd
    if not os.path.exists(csv_path):
        return pd.DataFrame(columns=FIELDS)
    return pd.read_csv(csv_path)


def upsert(rows, csv_path: str = DEFAULT_CSV):
    """Insert or replace rows, keyed on (target, night, arm). Returns the table."""
    import pandas as pd
    rows = [rows] if isinstance(rows, dict) else list(rows)
    for r in rows:
        bad = set(r) - set(FIELDS)
        if bad:
            raise ValueError(f"unknown column(s): {sorted(bad)}")
        v = r.get("verdict")
        if v is not None and v not in VERDICTS:
            raise ValueError(f"verdict {v!r} not in {VERDICTS}")
    new = pd.DataFrame(rows)
    df = load(csv_path)

    def _key(frame):
        # An empty arm ("" for a target with no per-arm data) reads back from CSV
        # as NaN, so a naive astype(str) compares "" against "nan" and the row is
        # appended instead of replaced -- silently duplicating on every re-run.
        k = frame.reindex(columns=list(KEY)).copy()
        for c in KEY:
            k[c] = k[c].fillna("").astype(str).str.strip()
        return pd.MultiIndex.from_frame(k)

    if len(df):
        df = df[~_key(df).isin(_key(new))]
    df = pd.concat([df, new], ignore_index=True)[FIELDS]
    df = df.sort_values(["target", "night", "arm"], na_position="first")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False)
    return df


def summary(df=None):
    """Per-target verdict, collapsed across arms."""
    import pandas as pd
    df = load() if df is None else df
    if not len(df):
        return pd.DataFrame()
    order = {v: i for i, v in enumerate(VERDICTS)}
    g = (df.assign(_o=df.verdict.map(order))
           .sort_values("_o")
           .groupby(["target", "night"], as_index=False)
           .first()[["target", "night", "programme", "verdict", "fibre",
                     "benchside", "sep_arcsec", "source"]])
    return g


def detections(df=None):
    """Just the rows that are actual detections."""
    df = load() if df is None else df
    return df[df.verdict.isin(("verified", "continuum-only"))]

# ------------------------------------------------------- the single measurement
SKY_LINES = (5577.34, 5889.95, 5895.92, 6300.30, 6363.78)
#: wavelength window used to define "continuum", per arm
ARM_WINDOW = {"blue": (3900, 4900), "green": (5100, 6400), "red": (7100, 8300)}


def continuum_per_fibre(flux, wave, window, sky_lines=SKY_LINES, mask_halfwidth=8.0):
    """Robust continuum per fibre: median over ``window``, airglow masked."""
    import numpy as np
    m = (wave > window[0]) & (wave < window[1])
    for l0 in sky_lines:
        m &= np.abs(wave - l0) > mask_halfwidth
    return np.nanmedian(np.where(m, flux, np.nan), axis=1)


def measure_target(target, night, programme, gaia, pattern, exptime_s,
                   arms=("blue", "green", "red"), source="", notes_by_arm=None):
    """Measure one target's continuum and S/N per arm, ready for :func:`upsert`.

    ONE definition of every column, called by both ``scripts/build_results.py``
    and the notebooks, so a number cannot depend on which one produced it.

    ``pattern`` is a glob with a literal ``{arm}``, e.g.
    ``"/data/llamas/wcs_patched/J0519_*_RSS_{arm}.fits"``. The fibre is chosen by
    proximity to ``gaia`` -- never by brightness.
    """
    import glob
    import numpy as np
    from astropy.io import fits
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    tgt = SkyCoord(*gaia, unit="deg")
    notes_by_arm = notes_by_arm or {}
    rows = []
    for arm in arms:
        fs = sorted(glob.glob(pattern.format(arm=arm)))
        if not fs:
            continue
        with fits.open(fs[0]) as h:
            fm = h["FIBERMAP"].data
            ra = np.asarray(fm["RA"], float)
            dec = np.asarray(fm["DEC"], float)
            bench = np.array(fm["BENCHSIDE"])
            names = [x.name for x in h]
            fwh = h["FIBERWCS"].header if "FIBERWCS" in names else {}
        if not np.isfinite(ra).any():
            continue
        sep = tgt.separation(SkyCoord(ra * u.deg, dec * u.deg)).arcsec
        k = int(np.nanargmin(sep))

        acc, n = None, 0
        for p in fs:
            with fits.open(p) as h:
                names = [x.name for x in h]
                plane = "SKYSUB" if "SKYSUB" in names else "FLUX"
                fl = h[plane].data.astype(float)
                wv = h["WAVE"].data.astype(float)
            c = continuum_per_fibre(fl, wv, ARM_WINDOW[arm])
            acc = c if acc is None else acc + c
            n += 1
        C = acc / n
        fin = np.isfinite(C)
        med = np.nanmedian(C[fin])
        noise = 1.4826 * np.nanmedian(np.abs(C[fin] - med))
        snr = (C[k] - med) / noise if noise > 0 else float("nan")

        rms = fwh.get("WCSRMS")
        rows.append(dict(
            target=target, night=night, programme=programme, arm=arm,
            n_exp=n, exptime_s=exptime_s,
            fibre=k, benchside=str(bench[k]), sep_arcsec=round(float(sep[k]), 2),
            wcs_method=str(fwh.get("WCSMETH", "rough-header")),
            wcs_rms_arcsec=(round(float(rms), 3)
                            if rms not in (None, -1.0) else ""),
            continuum_cts=round(float(C[k]), 2), snr=round(float(snr), 1),
            verdict="", source=source, notes=notes_by_arm.get(arm, "")))
    return rows
