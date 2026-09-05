"""Inventory of LLAMAS calibration frames on disk, with quality metrics.

Answers, without re-opening a few hundred FITS files every time:

  * what calibration frames exist on this machine, for which night?
  * which LDLS flat should I use, per arm, for a given night?
  * which arc? is there a twilight (sky) flat at all? a flux standard?

Why this exists
---------------
The pipeline's own QA gate (``llamas_pyjamas/QA/qa_engine.py``) reports useful
per-camera numbers, but its PASS/WARN *verdict* cannot pick a frame for you: on
LLAMAS the verdict is dominated by the two permanently dead blue cameras (1A/4A)
tripping ``edge_background_level``, so a 98%-saturated flat and a clean one both
come back WARN. Selection therefore needs the measured values plus an explicit
rule, which is what :func:`best_calibrations` applies.

Selection rule (from ``astrotools.llamas.flatqa`` and confirmed on 2025-12-14,
where a 21%/54%-saturated flat was used by mistake and broke fibre tracing):

  * reject an arm if more than ``SAT_MAX_PCT`` of pixels sit at/above 64000 --
    saturated fibre cores blend together and break trace peak-finding;
  * among the survivors take the highest p99.5. p99.5 is a fibre-core proxy; the
    median is dominated by the dark gaps *between* fibres and is not useful.

Layout note: night directories are named in LOCAL time while the frames inside
carry UT timestamps, and the 2025-07 commissioning nights nest their frames in
subdirectories. The scan is therefore recursive and keys on header content.

Typical use
-----------
    from astrotools.llamas import calinventory as ci
    inv  = ci.load()                       # cached CSV, built on first call
    ci.best_calibrations(inv, "2026-01-14")
    ci.summary(inv)

Rebuild after new data arrives:
    python -m astrotools.llamas.calinventory --refresh
"""
from __future__ import annotations

import os
import glob
import csv

import numpy as np

# ---------------------------------------------------------------- configuration
RAW_ROOT = "/data/llamas/raw"
#: Default cache location. Deliberately on /home (git-tracked, backed up) rather
#: than /data, which is RAID0 with no redundancy.
DEFAULT_CSV = os.path.expanduser(
    "~/projects/llamas-2026A-ztf-ultracompacts/reductions/calibration_inventory.csv")

SAT_LEVEL = 64000.0     #: ADU at/above which a pixel counts as saturated
SAT_MAX_PCT = 0.5       #: reject an arm above this saturated-pixel percentage
FAINT_MIN_P995 = 3000.0 #: reject an arm whose fibre cores are fainter than this
ARMS = ("blue", "green", "red")

FIELDS = ["path", "night", "object", "kind", "exptime", "readmode", "dateobs",
          "n_cameras", "blue_p995", "blue_sat", "green_p995", "green_sat",
          "red_p995", "red_sat"]


def classify(obj: str) -> str:
    """Coarse frame type from the OBJECT keyword (which is not standardised)."""
    o = (obj or "").strip().lower()
    if not o or o == "none":
        return "unknown"
    if "bias" in o:
        return "bias"
    if "dark" in o:
        return "dark"
    if "skyflat" in o or "twilight" in o:
        return "skyflat"
    if "flat" in o or "ldls" in o:
        return "flat"
    if "arc" in o or "thar" in o:
        return "arc"
    if o == "sky":
        return "sky"
    # spectrophotometric standards seen in these runs
    if any(o.startswith(p) for p in ("ltt", "gd", "feige", "hz", "eg", "g191")):
        return "standard"
    return "science"


def _arm_levels(path):
    """Per-arm (p99.5, saturated %) over the live cameras of one MEF.

    p99.5 is taken as the *minimum* across that arm's cameras (the worst camera
    sets whether tracing will work) and saturation as the maximum.
    """
    from astropy.io import fits
    out = {}
    n_cam = 0
    try:
        # memmap=False is REQUIRED: these MEFs carry BZERO/BSCALE, and astropy
        # refuses to memory-map scaled images ("Cannot load a memory-mapped
        # image"). With memmap=True every measurement silently comes back empty.
        with fits.open(path, memmap=False) as h:
            for i in range(1, len(h)):
                hd = h[i].header
                c = str(hd.get("COLOR", "")).lower()
                if c not in ARMS or h[i].data is None:
                    continue
                d = np.asarray(h[i].data, float)
                if not np.any(d):
                    continue                       # dead / all-zero camera
                n_cam += 1
                p = float(np.nanpercentile(d, 99.5))
                s = 100.0 * float(np.mean(d >= SAT_LEVEL))
                cur = out.get(c)
                out[c] = (min(cur[0], p), max(cur[1], s)) if cur else (p, s)
    except Exception as e:
        # Do NOT fail silently: an unreadable frame that returns empty metrics
        # looks identical to a frame with no usable cameras, and that hid a
        # memmap bug once already.
        print(f"    ! could not measure {os.path.basename(path)}: "
              f"{type(e).__name__}: {e}")
        return {}, 0
    return out, n_cam


def scan(root: str = RAW_ROOT, deep_kinds=("flat", "skyflat", "arc"), verbose=True):
    """Walk ``root`` recursively and return a list of per-frame dicts.

    Pixel statistics are measured only for ``deep_kinds`` (opening every science
    frame would be slow and pointless); other frames are catalogued from headers.
    """
    from astropy.io import fits
    rows = []
    files = sorted(glob.glob(os.path.join(root, "**", "*.fits"), recursive=True))
    files = [f for f in files if "trimmed" not in os.path.basename(f)]
    if verbose:
        print(f"scanning {len(files)} FITS files under {root}")
    for n, f in enumerate(files, 1):
        try:
            hd = fits.getheader(f, 0)
        except Exception:
            continue
        obj = str(hd.get("OBJECT", "")).strip()
        kind = classify(obj)
        rel = os.path.relpath(f, root)
        night = rel.split(os.sep)[0]
        row = dict(path=f, night=night, object=obj, kind=kind,
                   exptime=hd.get("EXPTIME", hd.get("REXPTIME")),
                   readmode=hd.get("READ-MDE", hd.get("READMDE")),
                   dateobs=hd.get("DATE-OBS", hd.get("TEL DATE-OBS")),
                   n_cameras=None)
        for a in ARMS:
            row[f"{a}_p995"] = None
            row[f"{a}_sat"] = None
        if kind in deep_kinds:
            lv, ncam = _arm_levels(f)
            row["n_cameras"] = ncam
            for a, (p, s) in lv.items():
                row[f"{a}_p995"] = round(p, 1)
                row[f"{a}_sat"] = round(s, 3)
        rows.append(row)
        if verbose and n % 100 == 0:
            print(f"  {n}/{len(files)}")
    return rows


def write(rows, out_csv: str = DEFAULT_CSV):
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return out_csv


def load(csv_path: str = DEFAULT_CSV, refresh: bool = False):
    """Load the inventory as a DataFrame, building it on first use."""
    import pandas as pd
    if refresh or not os.path.exists(csv_path):
        write(scan(), csv_path)
    return pd.read_csv(csv_path)


def best_calibrations(inv, night: str, kind: str = "flat"):
    """Best frame per arm for ``night``: brightest that is not saturated.

    Returns ``{arm: dict(path, p995, sat, object)}``; an arm is absent if no
    frame satisfies the saturation and faintness rules.
    """
    sub = inv[(inv.night == night) & (inv.kind == kind)]
    out = {}
    for a in ARMS:
        p, s = f"{a}_p995", f"{a}_sat"
        ok = sub[sub[p].notna() & sub[s].notna()
                 & (sub[s] < SAT_MAX_PCT) & (sub[p] >= FAINT_MIN_P995)]
        if not len(ok):
            continue
        r = ok.loc[ok[p].idxmax()]
        out[a] = dict(path=r.path, object=r.object,
                      p995=float(r[p]), sat=float(r[s]))
    return out


def summary(inv):
    """Per-night counts by frame kind — what calibrations exist where."""
    return (inv.pivot_table(index="night", columns="kind", values="path",
                            aggfunc="count", fill_value=0))


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=RAW_ROOT)
    ap.add_argument("--out", default=DEFAULT_CSV)
    ap.add_argument("--refresh", action="store_true",
                    help="rescan even if the CSV exists")
    a = ap.parse_args(argv)
    if a.refresh or not os.path.exists(a.out):
        write(scan(a.root), a.out)
        print(f"wrote {a.out}")
    inv = load(a.out)
    print("\n=== frames by night and kind ===")
    print(summary(inv).to_string())
    print("\n=== recommended flats per night (brightest unsaturated) ===")
    for night in sorted(inv.night.unique()):
        best = best_calibrations(inv, night, "flat")
        if not best:
            print(f"{night}: no acceptable flats")
            continue
        print(f"{night}:")
        for arm, d in best.items():
            print(f"   {arm:6s} {os.path.basename(d['path']):46s} "
                  f"p99.5={d['p995']:8.0f} sat={d['sat']:5.2f}%  [{d['object']}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
