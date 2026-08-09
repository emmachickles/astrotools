"""ATLAS per-row quality cuts.

Implements the "common-sense" filter recommended by the ATLAS forced-
photometry team (see the Q&A section of the ATLAS forced-photometry docs).
Most measurements removed by these cuts are actually fine, but the
remaining data are a more conservative sample that eliminates nearly all
non-statistical bad points (saturation, masked pixels, clouds, moonlight,
failed astrometric/photometric fits, etc.).

The default recipe applies every cut that is applicable to the private
Gaia-WD dataset format (WD_COLS). The ATLAS recipe also includes
``sky > 17``, but the ``sky`` column is absent from Gaia-WD files, so
that cut is omitted from the default recipe.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, List, Tuple

import pandas as pd


@dataclass
class CutResult:
    """Per-cut attrition record."""

    label: str
    n_before: int
    n_after: int

    @property
    def n_removed(self) -> int:
        return self.n_before - self.n_after


#: Each cut is (label, mask-callable). The callable takes the full
#: DataFrame and returns a boolean Series. Using callables (not
#: ``df.eval`` strings) avoids conflicts with Python builtins like
#: ``min`` which collide with ATLAS column names.
_DEFAULT_RECIPE: List[Tuple[str, Callable[[pd.DataFrame], pd.Series]]] = [
    ("duJy < 10000",       lambda d: d["dujy"] < 10000),
    ("err == 0",           lambda d: d["err"] == 0),
    ("100 < x < 10460",    lambda d: (d["x"] > 100) & (d["x"] < 10460)),
    ("100 < y < 10460",    lambda d: (d["y"] > 100) & (d["y"] < 10460)),
    ("1.6 < maj < 5",      lambda d: (d["maj"] > 1.6) & (d["maj"] < 5)),
    ("1.6 < min < 5",      lambda d: (d["min"] > 1.6) & (d["min"] < 5)),
    ("-1 < apfit < -0.1",  lambda d: (d["apfit"] > -1) & (d["apfit"] < -0.1)),
    ("mag5sig > 17",       lambda d: d["mag5sig"] > 17),
    ("filter in {o, c}",   lambda d: d["filter"].isin(["o", "c"])),
    # NOTE: ``chi_n < 5`` is intentionally NOT a cut. High chi_n is the
    # signature of a blended neighbor contaminating the PSF fit, which is
    # reported as a per-source flag (``blend_spearman_rho``) rather than
    # filtered at the per-epoch level. Keeping high-chi_n epochs preserves
    # the flux data that downstream periodicity searches can still use.
]


def apply_quality_cuts(
    df: pd.DataFrame,
    *,
    recipe: Iterable[Tuple[str, Callable[[pd.DataFrame], pd.Series]]] | None = None,
) -> Tuple[pd.Series, List[CutResult]]:
    """Apply ATLAS per-row quality cuts and return (mask, attrition).

    Parameters
    ----------
    df : DataFrame
        Must contain columns ``dujy``, ``err``, ``x``, ``y``, ``maj``,
        ``min``, ``apfit``, ``mag5sig``, ``filter``.
    recipe : iterable of (label, mask-callable), optional
        Override the default cuts. Each callable receives the full
        DataFrame and must return a boolean Series index-aligned to it.
        Cuts are applied left-to-right so attrition is measured
        sequentially. If None, uses the ATLAS default recipe.

    Returns
    -------
    mask : pd.Series[bool]
        Index-aligned to df; True = kept.
    attrition : list[CutResult]
        One entry per cut, in order, with before/after row counts.
    """
    if recipe is None:
        recipe = _DEFAULT_RECIPE

    mask = pd.Series(True, index=df.index)
    attrition: List[CutResult] = []

    for label, fn in recipe:
        before = int(mask.sum())
        mask = mask & fn(df)
        after = int(mask.sum())
        attrition.append(CutResult(label, before, after))

    return mask, attrition


def format_attrition(attrition: Iterable[CutResult], *, indent: str = "    ") -> str:
    """Render an attrition list as an aligned multiline string for logging."""
    lines = []
    for r in attrition:
        lines.append(
            f"{indent}{r.label:<22s}  {r.n_before:>5d} -> {r.n_after:<5d}"
            f"  (-{r.n_removed})"
        )
    return "\n".join(lines)
