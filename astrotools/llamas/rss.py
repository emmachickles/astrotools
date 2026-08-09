"""LLAMAS row-stacked-spectrum (RSS) loaders and point-source extraction.

The ``llamas_pyjamas`` pipeline writes one RSS file per arm,
``..._RSS_{blue,green,red}.fits`` (and ``_FF`` fibre-flat-corrected variants),
as a multi-extension FITS with these image HDUs, each shaped
**(N_fiber, N_pix)**:

    FLUX    sky-subtracted source flux  (= COUNTS - SKY when SKYSUB=True)
    ERROR   1-sigma per pixel
    COUNTS  raw extracted counts, pre-sky-subtraction  (sky still IN)
    SKY     sky model per fiber        (where the airglow [O I] lines live)
    MASK    data-quality (0 = good)
    WAVE    wavelength solution, Å     (per-fiber; arc-transferred)
    FWHM    spectral FWHM, pixels
    FIBERMAP  bin table: FIBER_ID, BENCHSIDE, FIBER_TYPE, RA, DEC

(Contract verified against a real 2025-12-13 VFTS 243 green RSS: shape
(2389, 2048). Flux BUNIT is a placeholder — the RSS is throughput-normalised
counts, NOT flux-calibrated; irrelevant for radial velocities.)

For a point source we sum the brightest few fibers of FLUX (already
sky-subtracted) and carry the matching SKY sum so the caller can zero-point
the wavelength scale on the airglow lines in the *same* fibers/frame.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from astropy.io import fits

# Nominal per-arm wavelength coverage (from the pipeline's arc solution ranges,
# Arc/arcLlamas.py). 5577 & 6300 [O I] airglow lines both fall in GREEN.
ARM_LIM_AA = {
    "blue":  (3200.0, 4947.0),
    "green": (4570.0, 7100.0),
    "red":   (6570.0, 10038.0),
}


@dataclass
class RSSArm:
    """One arm of an LLAMAS RSS file. All images are (N_fiber, N_pix)."""
    arm: str
    wave: np.ndarray     # (N_fiber, N_pix), Å
    flux: np.ndarray     # (N_fiber, N_pix), sky-subtracted
    error: np.ndarray    # (N_fiber, N_pix)
    counts: np.ndarray   # (N_fiber, N_pix), raw (sky in) — None if absent
    sky: np.ndarray      # (N_fiber, N_pix), sky model  — None if absent
    mask: np.ndarray     # (N_fiber, N_pix), 0 = good
    fwhm: np.ndarray     # (N_fiber, N_pix)
    benchside: np.ndarray  # (N_fiber,) e.g. '4B' — detector, for per-benchside flexure
    header: fits.Header  # primary header
    path: str

    @property
    def n_fiber(self) -> int:
        return self.flux.shape[0]


def _guess_arm(path: str, header: fits.Header) -> str:
    for v in (header.get("CHANNEL", ""), header.get("COLOR", "")):
        s = str(v).lower()
        for c in ARM_LIM_AA:
            if c in s:
                return c
    base = os.path.basename(path).lower()
    for c in ARM_LIM_AA:
        if f"_{c}" in base:
            return c
    return "?"


def load_rss_arm(path: str, arm: str | None = None) -> RSSArm:
    """Load one arm of an RSS file. COUNTS/SKY are optional (None if absent)."""
    with fits.open(path, memmap=False) as h:
        names = {hdu.name for hdu in h}

        def img(name):
            return h[name].data.astype(float) if name in names else None

        # The rs-dev branch renames the sky-subtracted plane FLUX -> SKYSUB
        # (and reorders the HDUs); accept either so both reductions load.
        flux = img("FLUX")
        if flux is None:
            flux = img("SKYSUB")
        wave = img("WAVE")
        header = h[0].header.copy()
        benchside = None
        if "FIBERMAP" in names and "BENCHSIDE" in h["FIBERMAP"].data.columns.names:
            benchside = np.char.strip(h["FIBERMAP"].data["BENCHSIDE"].astype(str))
        rss = RSSArm(
            arm=arm or _guess_arm(path, header),
            wave=wave,
            flux=flux,
            error=img("ERROR"),
            counts=img("COUNTS"),
            sky=img("SKY"),
            mask=(h["MASK"].data.astype(int) if "MASK" in names else None),
            fwhm=img("FWHM"),
            benchside=benchside,
            header=header,
            path=path,
        )
    return rss


def source_fibers(rss: RSSArm, n_top: int = 3) -> np.ndarray:
    """Indices of the brightest fibers by summed (sky-subtracted) FLUX."""
    total = np.nansum(rss.flux, axis=1)          # sum over wavelength, per fiber
    return np.argsort(total)[::-1][:n_top]


def _coadd_on_reference(rss: RSSArm, idx: np.ndarray, data: np.ndarray) -> np.ndarray:
    """Sum ``data`` over fibers ``idx``, interpolating each onto idx[0]'s WAVE."""
    ref = rss.wave[idx[0]]
    out = np.zeros_like(ref, dtype=float)
    for i in idx:
        w = rss.wave[i]
        good = np.isfinite(w) & np.isfinite(data[i])
        if good.sum() < 10:
            continue
        out += np.interp(ref, w[good], data[i][good], left=np.nan, right=np.nan)
    return out


def source_spectrum(rss: RSSArm, n_top: int = 3) -> dict:
    """Point-source 1D spectrum: sum the brightest ``n_top`` fibers.

    Returns a dict on the brightest fiber's wavelength grid:
      wave  (Å), flux (sky-subtracted), error, sky (summed sky model over the
      same fibers — use this to measure the airglow [O I] zero-point), fibers.
    FLUX is already sky-subtracted by the pipeline, so no sky subtraction here.
    """
    idx = source_fibers(rss, n_top=n_top)
    ref = rss.wave[idx[0]]
    flux = _coadd_on_reference(rss, idx, rss.flux)
    err = np.sqrt(_coadd_on_reference(rss, idx, rss.error ** 2))
    sky = _coadd_on_reference(rss, idx, rss.sky) if rss.sky is not None else None
    order = np.argsort(ref)
    return dict(
        wave=ref[order], flux=flux[order], error=err[order],
        sky=(sky[order] if sky is not None else None),
        fibers=idx,
    )
