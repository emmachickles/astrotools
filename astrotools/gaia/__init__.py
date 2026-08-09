"""Gaia catalog helpers (survey-agnostic).

Currently exposes:

- ``get_gaia_neighbors(ra, dec, radius_arcsec)`` — cone search against the
  local Gaia EDR3 dec-slice files.
- ``compute_gaia_blend_flag(ra, dec, target_G, radius_arcsec)`` — spatial
  contamination metric computed from Gaia neighbors within a circular
  aperture of radius *radius_arcsec*. Independent of the target's light
  curve; depends only on the Gaia source environment and the target's G.
"""

from .crowding import (
    compute_gaia_blend_flag,
    get_gaia_neighbors,
)

__all__ = [
    "compute_gaia_blend_flag",
    "get_gaia_neighbors",
]
