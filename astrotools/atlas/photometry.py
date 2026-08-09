"""ATLAS flux <-> AB magnitude conversions.

ATLAS reports flux in microJanskys. The AB magnitude zero-point is 23.9:

    m = 23.9 - 2.5 * log10(uJy)

For negative fluxes (a legitimate, statistically-meaningful value in
difference-imaging mode), ATLAS emits a magnitude with a flipped sign as
a sentinel. These helpers honour that convention so round-tripping
``ujy_to_mag(mag_to_ujy(m)) == m`` holds for both positive and negative
fluxes.
"""

from __future__ import annotations

import numpy as np

#: ATLAS AB zero point in uJy space.
ATLAS_ZP_MAG = 23.9


def ujy_to_mag(ujy):
    """Convert ATLAS flux (uJy) to AB magnitude.

    Preserves ATLAS's sign convention: negative flux -> negated magnitude.
    Zero flux returns NaN.
    """
    ujy = np.asarray(ujy, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        m_pos = ATLAS_ZP_MAG - 2.5 * np.log10(np.abs(ujy))
    out = np.where(ujy < 0, -m_pos, m_pos)
    out = np.where(ujy == 0, np.nan, out)
    return out


def mag_to_ujy(mag):
    """Convert AB magnitude to ATLAS flux (uJy).

    Inverse of :func:`ujy_to_mag`: a negative magnitude is interpreted as
    the ATLAS sentinel for negative flux and mapped to ``-|uJy|``.
    """
    mag = np.asarray(mag, dtype=float)
    u = 10.0 ** ((ATLAS_ZP_MAG - np.abs(mag)) / 2.5)
    return np.where(mag < 0, -u, u)


def ujy_to_upperlimit_mag(dujy, sigma: float = 3.0):
    """N-sigma AB upper-limit magnitude from a uJy uncertainty.

    Per the ATLAS docs::

        m_Nσ > 23.9 - 2.5 * log10(N * duJy)

    This is the recommended faint-end metric: it is well-defined whenever
    ``duJy > 0``, regardless of the sign of the flux itself.
    """
    dujy = np.asarray(dujy, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return ATLAS_ZP_MAG - 2.5 * np.log10(sigma * dujy)
