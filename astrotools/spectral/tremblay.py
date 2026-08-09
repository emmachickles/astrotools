"""Tremblay & Bergeron NLTE DA white-dwarf model atmospheres.

Companion to ``astrotools.spectral.koester``.  These models live locally
(no SVO download), at::

    /data/models/Tremblay_Atmospheres/DA/NLTE_H_{teff}_{g_cgs}_{tag}.txt

where ``g_cgs`` is the surface gravity in cm/s^2 in scientific notation
(e.g. ``1.000E+08`` for logg = 8.0, ``3.162E+08`` for logg = 8.5).

File format: two columns,

    wavelength (Angstrom)    H_nu (erg / cm^2 / s / Hz)   <-- Eddington flux

The astrotools.spectral.model_atmospheres module already loads the
*full* grid for fitting; this module gives a single-point loader and the
F_lambda rescaling needed for ETC photon-budget work.  It mirrors the
Koester API so callers can swap templates with one import change.

Compared with the SVO Koester2 grid (≈ 7 Å sampling), the Tremblay grid
is sampled at ≲ 0.5 Å near Balmer lines and resolves line cores
properly, which matters for any RV-information-content calculation
(Bouchy et al.\ 2001).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import astropy.constants as const
import astropy.units as u

from .koester import koester_flambda_at_g  # generic rescaler

DEFAULT_TREMBLAY_DIR = "/data/models/Tremblay_Atmospheres/DA"


def _data_dir(data_dir: str | None) -> str:
    if data_dir:
        return data_dir
    return os.environ.get("ASTROTOOLS_TREMBLAY_DIR", DEFAULT_TREMBLAY_DIR)


def _filename(teff: float, logg: float) -> str:
    """Tremblay filename convention: NLTE_H_{Teff}.0_{g_cgs}_0.txt."""
    g_cgs = 10 ** logg
    return f"NLTE_H_{teff:.1f}_{g_cgs:.3E}_0.txt"


@dataclass
class TremblayModel:
    teff: float           # K
    logg: float           # log10(cm s^-2)
    wave_aa: np.ndarray   # Angstrom
    flux_flam: np.ndarray  # erg / cm^2 / s / A (surface astrophysical F_lambda)
    path: str

    def to_observed_flam(self, g_AB: float, wave_nm: np.ndarray | None = None):
        return koester_flambda_at_g(self.wave_aa, self.flux_flam, g_AB, wave_nm)


def load_tremblay(
    teff: float,
    logg: float = 8.0,
    data_dir: str | None = None,
) -> TremblayModel:
    """Load a single Tremblay DA model at the requested (Teff, logg).

    Returns a TremblayModel with wave in Å and surface F_lambda in
    erg/cm^2/s/Å.  The on-disk format is H_nu in erg/cm^2/s/Hz; we
    convert via F_lambda = pi * H_nu * c / lambda^2.
    """
    data_dir = _data_dir(data_dir)
    path = os.path.join(data_dir, _filename(teff, logg))
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Tremblay DA model not found at {path}. Available logg values "
            "are 7.0 (1e7), 7.5 (3.162e7), 8.0 (1e8), 8.5 (3.162e8), "
            "9.0 (1e9); Teff steps of 250 K from 5000 to 80000 K."
        )

    wave_aa, h_nu = np.loadtxt(path, unpack=True)

    # Convert Eddington flux density H_nu (erg/cm^2/s/Hz) to surface
    # astrophysical flux density F_lambda (erg/cm^2/s/A).  The relation is
    # F_nu = pi * H_nu (first-moment Eddington flux), and
    # F_lambda = F_nu * c / lambda^2.
    c_cgs = const.c.cgs.value
    # convert wave from Angstrom to cm
    wave_cm = wave_aa * 1e-8
    f_lam_per_cm = np.pi * h_nu * c_cgs / wave_cm ** 2  # erg/cm^2/s/cm
    flux_flam = f_lam_per_cm * 1e-8  # erg/cm^2/s/A

    return TremblayModel(
        teff=float(teff),
        logg=float(logg),
        wave_aa=wave_aa,
        flux_flam=flux_flam,
        path=path,
    )


def tremblay_flambda_for_target(
    teff: float,
    logg: float,
    g_AB: float,
    wave_nm: np.ndarray | None = None,
    data_dir: str | None = None,
):
    """Convenience wrapper: load Tremblay (Teff, logg), rescale to AB g."""
    m = load_tremblay(teff, logg, data_dir=data_dir)
    return m.to_observed_flam(g_AB, wave_nm=wave_nm)
