"""Koester (2010) DA white-dwarf model atmospheres.

The grid is hosted at the Spanish Virtual Observatory (SVO):

    https://svo2.cab.inta-csic.es/theory/newov2/index.php?models=koester2

SVO description (verbatim):
    "These models are for white dwarfs of spectral type DA with pure hydrogen
    atmospheres. They use LTE, hydrostatic equilibrium and plane-parallel,
    one-dimensional structure. Basic methods and data are described in
    Koester (2010, Mem.S.A.It. Vol. 81, 921). [...] Original models have been
    transformed to air wavelengths and rescaled to 4π·Eddington flux in
    erg/cm^2/s/Å."

`4·π·H_λ = F_λ^surf` (the astrophysical surface flux). For ETC and synthetic
photometry we only need the *shape* and *relative* scaling — the loader
therefore returns the SVO flux as-is, and the helper
`koester_flambda_at_g` rescales the spectrum to a target apparent AB g-band
magnitude.

On-disk layout (under ``data_dir``, default ``/data/models/Koester_DA``):

    index.json                              Mapping grid (Teff, logg) -> svo_fid
    koester_da_T07000_logg800.dat           ASCII, 2 columns: wave_AA  flux_flam
    koester_da_T13000_logg800.dat
    ...

Filename convention: Teff in K with a 5-character zero-padded integer,
logg as 100·logg in a 3-character zero-padded integer (e.g. logg=8.00 → 800,
logg=8.25 → 825).
"""

from __future__ import annotations

import io
import json
import os
import re
import warnings
from dataclasses import dataclass
from typing import Iterable
from urllib.request import urlopen
from urllib.parse import urlencode

import numpy as np
import astropy.units as u
import astropy.constants as const

DEFAULT_KOESTER_DIR = "/data/models/Koester_DA"
SVO_BASE = "https://svo2.cab.inta-csic.es/theory/newov2/ssap.php"
SVO_MODEL = "koester2"

# SDSS / Pan-STARRS g pivot wavelength used for AB-mag rescaling.
G_PIVOT_NM = 481.0


def _filename(teff: float, logg: float) -> str:
    """Canonical filename for a (Teff, logg) point."""
    return f"koester_da_T{int(round(teff)):05d}_logg{int(round(logg * 100)):03d}.dat"


def _parse_filename(fname: str):
    m = re.match(r"koester_da_T(\d+)_logg(\d+)\.dat$", fname)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)) / 100.0


def _data_dir(data_dir: str | None) -> str:
    if data_dir:
        return data_dir
    return os.environ.get("ASTROTOOLS_KOESTER_DIR", DEFAULT_KOESTER_DIR)


def _index_path(data_dir: str) -> str:
    return os.path.join(data_dir, "index.json")


# ---------------------------------------------------------------------------
# SVO fetch helpers
# ---------------------------------------------------------------------------


def _fetch_svo_metadata():
    """Return the full Koester2 grid metadata table.

    The SVO SSAP service responds to a parameterless query with a VOTable
    listing every spectrum's fid, Teff, logg, and download URL.
    """
    url = f"{SVO_BASE}?{urlencode({'model': SVO_MODEL})}"
    with urlopen(url, timeout=60) as r:
        text = r.read().decode("utf-8", errors="replace")

    # Parse the TR/TD rows. The data table fields are documented above each
    # FIELD tag in the VOTable; we extract the FIELD order, then iterate the
    # rows.
    field_pattern = re.compile(r'<FIELD ID="([^"]+)"', re.IGNORECASE)
    fields = field_pattern.findall(text)
    # Take only fields up to the first TABLEDATA (avoids per-spectrum FIELDs)
    if "DATA" in text:
        head, _, _ = text.partition("<DATA>")
        fields = field_pattern.findall(head)

    # Find each <TR>...</TR> in the (single) TABLEDATA block.
    tabledata = re.search(r"<TABLEDATA>(.*?)</TABLEDATA>", text, re.S)
    rows = []
    if tabledata is not None:
        for tr in re.findall(r"<TR>(.*?)</TR>", tabledata.group(1), re.S):
            tds = re.findall(r"<TD[^>]*>(.*?)</TD>", tr, re.S)
            tds = [t.strip() for t in tds]
            if len(tds) < len(fields):
                continue
            row = dict(zip(fields, tds))
            rows.append(row)

    return rows


def build_grid_index(data_dir: str | None = None, force: bool = False) -> dict:
    """Download (or load cached) Koester2 grid index from SVO.

    Returns a dict keyed by ``f"{teff}_{logg}"`` with values ``int`` fid.
    """
    data_dir = _data_dir(data_dir)
    os.makedirs(data_dir, exist_ok=True)
    cache = _index_path(data_dir)
    if os.path.isfile(cache) and not force:
        with open(cache) as f:
            return json.load(f)

    rows = _fetch_svo_metadata()
    index = {}
    for r in rows:
        try:
            teff = float(r.get("teff", "nan"))
            logg = float(r.get("logg", "nan"))
        except (TypeError, ValueError):
            continue
        url = r.get("Access.Reference") or r.get("url", "")
        m = re.search(r"fid=(\d+)", url)
        if not m:
            continue
        fid = int(m.group(1))
        key = f"{int(round(teff))}_{logg:.2f}"
        index[key] = fid

    with open(cache, "w") as f:
        json.dump(index, f, indent=2, sort_keys=True)
    return index


def _download_one(fid: int) -> tuple[np.ndarray, np.ndarray]:
    """Fetch a single Koester spectrum from SVO; return (wave_AA, flux_flam)."""
    url = f"{SVO_BASE}?{urlencode({'model': SVO_MODEL, 'fid': fid})}"
    with urlopen(url, timeout=60) as r:
        text = r.read().decode("utf-8", errors="replace")

    tabledata = re.search(r"<TABLEDATA>(.*?)</TABLEDATA>", text, re.S)
    if tabledata is None:
        raise RuntimeError(f"SVO returned no TABLEDATA for fid={fid}")
    waves, fluxes = [], []
    for tr in re.findall(r"<TR>(.*?)</TR>", tabledata.group(1), re.S):
        tds = re.findall(r"<TD[^>]*>(.*?)</TD>", tr, re.S)
        if len(tds) < 2:
            continue
        waves.append(float(tds[0]))
        fluxes.append(float(tds[1]))
    return np.asarray(waves), np.asarray(fluxes)


def download_koester(
    teff_logg_pairs: Iterable[tuple[float, float]],
    data_dir: str | None = None,
    overwrite: bool = False,
):
    """Download Koester DA spectra for the requested (Teff, logg) points.

    Each spectrum is written as a 2-column ASCII file (wavelength in Å,
    flux in erg/cm^2/s/Å, surface astrophysical flux per SVO convention).

    The grid index (Teff, logg) → SVO fid is cached at
    ``data_dir/index.json``.
    """
    data_dir = _data_dir(data_dir)
    os.makedirs(data_dir, exist_ok=True)
    index = build_grid_index(data_dir=data_dir)

    written = []
    for teff, logg in teff_logg_pairs:
        key = f"{int(round(teff))}_{logg:.2f}"
        fid = index.get(key)
        if fid is None:
            warnings.warn(f"Koester2: no grid point for Teff={teff}, logg={logg}")
            continue
        out = os.path.join(data_dir, _filename(teff, logg))
        if os.path.isfile(out) and not overwrite:
            written.append(out)
            continue
        wave_aa, flux = _download_one(fid)
        # Save with a one-line header documenting source and units.
        np.savetxt(
            out,
            np.column_stack([wave_aa, flux]),
            header=(
                f"Koester (2010) DA white dwarf, Teff={teff:.0f} K, logg={logg:.2f}\n"
                f"SVO koester2 fid={fid}; air wavelengths in Angstrom\n"
                f"flux is 4*pi*Eddington_flux = surface astrophysical flux (erg/cm^2/s/A)\n"
                f"wave_AA  flux_flam_surface"
            ),
            fmt=("%10.3f", "%.6e"),
        )
        written.append(out)
    return written


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


@dataclass
class KoesterModel:
    teff: float          # K
    logg: float          # log10(cm s^-2)
    wave_aa: np.ndarray  # Angstrom (air)
    flux_flam: np.ndarray  # erg / cm^2 / s / A (surface, per SVO convention)
    path: str

    def to_observed_flam(self, g_AB: float, wave_nm: np.ndarray | None = None):
        """Rescale to a target AB g-band magnitude, return f_lambda (erg/s/cm^2/A).

        If `wave_nm` is given, interpolate onto that grid (input is in nm).
        """
        return koester_flambda_at_g(self.wave_aa, self.flux_flam, g_AB, wave_nm)


def _maybe_download(teff: float, logg: float, data_dir: str) -> str:
    path = os.path.join(data_dir, _filename(teff, logg))
    if os.path.isfile(path):
        return path
    download_koester([(teff, logg)], data_dir=data_dir)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Koester DA model not available for Teff={teff} K, logg={logg} "
            f"(grid point may not exist on SVO)."
        )
    return path


def load_koester(
    teff: float,
    logg: float = 8.0,
    data_dir: str | None = None,
    auto_download: bool = True,
) -> KoesterModel:
    """Load a Koester DA spectrum at the requested (Teff, logg).

    By default this looks for an exact grid point; if not present locally,
    the function will attempt to download it from SVO.
    """
    data_dir = _data_dir(data_dir)
    if auto_download:
        path = _maybe_download(teff, logg, data_dir)
    else:
        path = os.path.join(data_dir, _filename(teff, logg))
        if not os.path.isfile(path):
            raise FileNotFoundError(path)

    wave_aa, flux = np.loadtxt(path, unpack=True)
    return KoesterModel(
        teff=float(teff),
        logg=float(logg),
        wave_aa=wave_aa,
        flux_flam=flux,
        path=path,
    )


def list_available(data_dir: str | None = None):
    """List the (Teff, logg) grid points present locally."""
    data_dir = _data_dir(data_dir)
    if not os.path.isdir(data_dir):
        return []
    out = []
    for fn in sorted(os.listdir(data_dir)):
        parsed = _parse_filename(fn)
        if parsed is not None:
            out.append(parsed)
    return out


# ---------------------------------------------------------------------------
# Magnitude rescaling
# ---------------------------------------------------------------------------


def koester_flambda_at_g(
    wave_in,
    flux_in,
    g_AB: float,
    wave_nm: np.ndarray | None = None,
    g_pivot_nm: float = G_PIVOT_NM,
):
    """Rescale a Koester (or any) f_lambda spectrum to a target AB g magnitude.

    Parameters
    ----------
    wave_in : array (Å)
        Input wavelength grid.
    flux_in : array (erg/cm^2/s/Å)
        Input flux density at each wave_in. The absolute scale is irrelevant —
        only the *shape* matters; the function rescales by the pivot.
    g_AB : float
        Target apparent AB g-band magnitude.
    wave_nm : array (nm), optional
        If given, interpolate the rescaled spectrum onto this grid (nm).
    g_pivot_nm : float
        SDSS / Pan-STARRS g effective wavelength used as the rescaling
        pivot. Default 481 nm.

    Returns
    -------
    flux_out : array (erg/cm^2/s/Å)
        Same length as `wave_nm` if provided, else `wave_in`.
    """
    wave_aa = np.asarray(wave_in)
    flux = np.asarray(flux_in)

    # Target f_lambda at the pivot wavelength.
    g_pivot_aa = g_pivot_nm * 10.0
    Fnu_g = (
        10 ** (-0.4 * (g_AB + 48.6))
        * u.erg / u.s / u.cm ** 2 / u.Hz
    )
    Flam_g_target = (Fnu_g * const.c / (g_pivot_nm * u.nm) ** 2).to(
        u.erg / u.s / u.cm ** 2 / u.AA
    ).value

    # Input f_lambda at the pivot wavelength.
    flam_at_pivot = float(np.interp(g_pivot_aa, wave_aa, flux))
    if not np.isfinite(flam_at_pivot) or flam_at_pivot <= 0:
        raise ValueError(
            f"Koester model has non-positive flux at {g_pivot_nm} nm; "
            "cannot rescale to AB magnitude."
        )

    scale = Flam_g_target / flam_at_pivot
    flux_scaled = flux * scale

    if wave_nm is None:
        return flux_scaled

    # Interpolate onto requested nm grid (input is Å).
    wave_target_aa = np.asarray(wave_nm) * 10.0
    return np.interp(wave_target_aa, wave_aa, flux_scaled, left=0.0, right=0.0)


def koester_flambda_for_target(
    teff: float,
    logg: float,
    g_AB: float,
    wave_nm: np.ndarray | None = None,
    data_dir: str | None = None,
    auto_download: bool = True,
):
    """Convenience wrapper: load Koester (Teff, logg), rescale to AB g."""
    model = load_koester(teff, logg, data_dir=data_dir, auto_download=auto_download)
    return model.to_observed_flam(g_AB, wave_nm=wave_nm)
