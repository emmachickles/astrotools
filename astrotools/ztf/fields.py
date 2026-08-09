"""ZTF field geometry: which (field, ccd, quad) tuples cover a given (RA, Dec).

Ported from ``~/projects/ztf-ssl-transformer/scripts/ztf_tools.py`` (which
in turn descends from ``utils.py`` written by Kevin Burdge / Emma
Chickles for the original Bulk_LS pipeline).  The CCD-corner table is
the definitive ZTF camera footprint.

The field list (``ZTF_Fields.txt``) is bundled at
``astrotools/ztf/ZTF_Fields.txt`` and loaded once at module import.
"""

from __future__ import annotations

import os

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
ZTF_FIELDS_PATH = os.path.join(_HERE, "ZTF_Fields.txt")


# CCD corner coordinates (degrees, ZTF camera frame). 16 CCDs × 4 corners = 64 entries.
_CCD_X = [
    -3.646513, -3.647394, -1.920848, -1.920383, -1.790386, -1.790817,
    -0.064115, -0.064099,  0.062113,  0.062129,  1.788830,  1.788400,
     1.918441,  1.918905,  3.645452,  3.644571, -3.646416, -3.646708,
    -1.919998, -1.919844, -1.789454, -1.789597, -0.062733, -0.062727,
     0.061814,  0.061819,  1.788683,  1.788540,  1.918871,  1.919025,
     3.645736,  3.645443, -3.646562, -3.646270, -1.919698, -1.919852,
    -1.789413, -1.789270, -0.062544, -0.062549,  0.062876,  0.062871,
     1.789598,  1.789741,  1.919874,  1.919720,  3.646292,  3.646584,
    -3.645853, -3.644972, -1.918842, -1.919306, -1.789367, -1.788937,
    -0.062651, -0.062666,  0.063143,  0.063128,  1.789415,  1.789845,
     1.919878,  1.919413,  3.645543,  3.646424,
]
_CCD_Y = [
    -3.727898, -2.001758, -2.004785, -3.731333, -3.729368, -2.002803,
    -2.003812, -3.730512, -3.730976, -2.004276, -2.003269, -3.729834,
    -3.731505, -2.004957, -2.001932, -3.728073, -1.816060, -0.089749,
    -0.090622, -1.817335, -1.816611, -0.089881, -0.090172, -1.817035,
    -1.817472, -0.090609, -0.090319, -1.817048, -1.817584, -0.090871,
    -0.089998, -1.816309,  0.090679,  1.816989,  1.818266,  0.091552,
     0.091155,  1.817884,  1.818309,  0.091446,  0.090876,  1.817739,
     1.817315,  0.090586,  0.091290,  1.818003,  1.816728,  0.090417,
     2.002667,  3.728808,  3.732241,  2.005694,  2.003694,  3.730258,
     3.731401,  2.004701,  2.003834,  3.730533,  3.729391,  2.002826,
     2.004674,  3.731221,  3.727789,  2.001648,
]


def _ang_dist(ra1, dec1, ra2, dec2):
    """Angular distance (degrees) between two points, all inputs in radians."""
    adist = (np.sin(dec1) * np.sin(dec2)
             + np.cos(dec1) * np.cos(dec2) * np.cos(ra2 - ra1))
    return np.arccos(np.clip(adist, -1, 1)) * 180.0 / np.pi


def _fit_line(x, x0, y0, x1, y1):
    return (y1 - y0) * (x - x0) / (x1 - x0) + y0


def _ortographic_projection(ra, dec, ra0, dec0):
    """Project (ra, dec) into camera-plane coords centred on (ra0, dec0)."""
    x = -np.cos(dec) * np.sin(ra - ra0)
    y = np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)
    return x * 180.0 / np.pi, y * 180.0 / np.pi


def _inside_polygon(xp, yp):
    """Return (ccd, quad) if (xp, yp) falls inside a ZTF CCD, else (None, None)."""
    x, y = _CCD_X, _CCD_Y
    for i in range(16):
        idx = 4 * i
        y_test_1 = _fit_line(xp, x[idx], y[idx], x[idx + 3], y[idx + 3])
        y_test_2 = _fit_line(xp, x[idx + 1], y[idx + 1], x[idx + 2], y[idx + 2])
        if yp < y_test_1 or yp > y_test_2:
            continue
        x_test_1 = _fit_line(yp, y[idx], x[idx], y[idx + 1], x[idx + 1])
        x_test_2 = _fit_line(yp, y[idx + 3], x[idx + 3], y[idx + 2], x[idx + 2])
        if xp < x_test_1 or xp > x_test_2:
            continue
        ccd = i + 1
        y_test = _fit_line(
            xp, 0.5 * (x[idx + 2] + x[idx + 3]), 0.5 * (y[idx + 2] + y[idx + 3]),
            0.5 * (x[idx] + x[idx + 1]), 0.5 * (y[idx] + y[idx + 1]),
        )
        x_test = _fit_line(
            yp, 0.5 * (y[idx] + y[idx + 3]), 0.5 * (x[idx] + x[idx + 3]),
            0.5 * (y[idx + 1] + y[idx + 2]), 0.5 * (x[idx + 1] + x[idx + 2]),
        )
        if yp < y_test:
            quad = 4 if xp < x_test else 3
        else:
            quad = 1 if xp < x_test else 2
        return ccd, quad
    return None, None


def read_fields(path: str | None = None):
    """Load ZTF field definitions into ``(fieldno, ra, dec)`` arrays.

    The default file is the bundled ``ZTF_Fields.txt`` in this package.
    """
    path = path or ZTF_FIELDS_PATH
    fieldno, ra, dec = np.loadtxt(
        path, unpack=True, usecols=(0, 1, 2), dtype="int,float,float")
    return fieldno, ra, dec


# Load fields once at import time so callers don't have to
_fieldno, _field_ra, _field_dec = read_fields()


def get_field_id(ra_deg: float, dec_deg: float
                 ) -> list[tuple[int, int, int]]:
    """Return all ``(field, ccd, quad)`` tuples covering ``(ra, dec)``.

    Multiple fields can cover one position because of ZTF's overlapping
    survey strategy.
    """
    deg = np.pi / 180.0
    ra = ra_deg * deg
    dec = dec_deg * deg
    ra_arr = _field_ra * deg
    dec_arr = _field_dec * deg

    ADIST_MAX = 5.66  # ZTF camera diagonal half-size in degrees
    res: list[tuple[int, int, int]] = []
    for i in range(len(ra_arr)):
        adist = _ang_dist(ra, dec, ra_arr[i], dec_arr[i])
        if adist >= ADIST_MAX:
            continue
        x, y = _ortographic_projection(ra, dec, ra_arr[i], dec_arr[i])
        ccd, quad = _inside_polygon(x, y)
        if ccd is not None and quad is not None:
            res.append((int(_fieldno[i]), ccd, quad))
    return res
