"""Flat-frame QA for LLAMAS trace generation.

Trace generation locates each fiber's peak across the detector *on the flat
exposure*, so the flat must be (1) unsaturated — saturated fiber cores blend and
break peak-finding — and (2) bright enough that fiber cores sit well above read
noise.  This module measures both, per channel (blue/green/red), straight from
the raw MEF, and picks the best flat per channel for a night.

It deliberately depends only on astropy/numpy (NOT llamas-pyjamas), so it runs
in the light analysis env and can be pointed at a whole night cheaply — it reads
sub-sampled pixels and writes nothing.

CLI:  python -m astrotools.llamas.flatqa /data/llamas/raw/2025-12-13
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field

import numpy as np
from astropy.io import fits

# Near-full-well proxy for the 16-bit LLAMAS detectors.  A flat with any
# appreciable fraction of pixels at/above this in a channel is unusable for
# tracing in that channel.
SAT_LEVEL = 64000.0
SAT_FRAC_MAX = 0.005      # >0.5% of pixels saturated -> reject channel
FAINT_P995 = 3000.0       # fiber-core proxy (99.5th pct) below this -> too faint
CHANNELS = ("blue", "green", "red")


def _channel_of(hdr: fits.Header) -> str:
    """Identify blue/green/red from whatever camera keyword the MEF carries."""
    for key in ("CAM_NAME", "COLOR", "CHANNEL", "CAMNAME", "EXTNAME"):
        v = str(hdr.get(key, "")).lower()
        for c in CHANNELS:
            if c in v:
                return c
    return "?"


@dataclass
class ChannelQA:
    channel: str
    n_cam: int                 # number of real camera extensions found
    p50: float                 # median (incl. inter-fiber gaps)
    p995: float                # ~fiber-core level
    vmax: float
    sat_frac: float            # fraction of pixels >= SAT_LEVEL
    verdict: str               # "OK" / "SATURATED" / "faint" / "missing"


@dataclass
class FlatQA:
    path: str
    time: str
    channels: dict = field(default_factory=dict)   # channel -> ChannelQA

    def ok(self, channel: str) -> bool:
        c = self.channels.get(channel)
        return c is not None and c.verdict == "OK"


def assess_flat(path: str, subsample: int = 3) -> FlatQA:
    """Per-channel saturation/signal QA for one flat MEF (read-only)."""
    time = os.path.basename(path).split("_")[2][:8] if "_" in os.path.basename(path) else ""
    buckets: dict[str, list[np.ndarray]] = {}
    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul[1:]:
            if hdu.data is None:
                continue
            d = hdu.data[::subsample, ::subsample].astype(np.float32)
            if d.size < 100 or np.nanmax(d) < 50:    # placeholder / empty
                continue
            buckets.setdefault(_channel_of(hdu.header), []).append(d.ravel())

    qa = FlatQA(path=path, time=time)
    for c in CHANNELS:
        if c not in buckets:
            qa.channels[c] = ChannelQA(c, 0, np.nan, np.nan, np.nan, np.nan, "missing")
            continue
        arr = np.concatenate(buckets[c])
        p50 = float(np.percentile(arr, 50))
        p995 = float(np.percentile(arr, 99.5))
        vmax = float(arr.max())
        sat = float(np.mean(arr >= SAT_LEVEL))
        if sat > SAT_FRAC_MAX or vmax >= 65535:
            verdict = "SATURATED"
        elif p995 < FAINT_P995:
            verdict = "faint"
        else:
            verdict = "OK"
        qa.channels[c] = ChannelQA(c, len(buckets[c]), p50, p995, vmax, sat, verdict)
    return qa


def assess_night(night_dir: str, object_name: str = "skyflat") -> list[FlatQA]:
    """Assess every MEF in ``night_dir`` whose header OBJECT matches ``object_name``.

    Pass ``object_name=None`` to assess all ``*_mef.fits`` regardless of OBJECT.
    """
    out = []
    for f in sorted(glob.glob(os.path.join(night_dir, "*_mef.fits"))):
        if object_name is not None:
            obj = str(fits.getheader(f, 0).get("OBJECT", "")).strip().lower()
            if obj != object_name.lower():
                continue
        out.append(assess_flat(f))
    return out


def pick_flats(results: list[FlatQA]) -> dict[str, str | None]:
    """Best flat per channel: among channel-OK flats, the one with highest p995.

    Returns {channel: path or None}.  None means no acceptable flat for that
    channel (caller should fall back to mastercalib traces).
    """
    picks: dict[str, str | None] = {}
    for c in CHANNELS:
        ok = [r for r in results if r.ok(c)]
        picks[c] = max(ok, key=lambda r: r.channels[c].p995).path if ok else None
    return picks


def _fmt(results: list[FlatQA]) -> str:
    lines = [f"{'time':10s} {'chan':5s} {'ncam':4s} {'p50':>7s} {'p99.5':>8s} {'max':>7s} {'sat%':>6s}  verdict"]
    for r in results:
        for c in CHANNELS:
            q = r.channels[c]
            if q.verdict == "missing":
                lines.append(f"{r.time:10s} {c:5s}  --   (missing)")
            else:
                lines.append(f"{r.time:10s} {c:5s} {q.n_cam:4d} {q.p50:7.0f} {q.p995:8.0f} "
                             f"{q.vmax:7.0f} {100*q.sat_frac:6.2f}  {q.verdict}")
    return "\n".join(lines)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description="LLAMAS flat QA for trace generation")
    p.add_argument("night_dir")
    p.add_argument("--object", default="skyflat",
                   help="header OBJECT to match (default: skyflat; use 'all' for any)")
    args = p.parse_args(argv)
    obj = None if args.object == "all" else args.object
    res = assess_night(args.night_dir, object_name=obj)
    if not res:
        print(f"No flats (OBJECT={args.object!r}) found in {args.night_dir}")
        return 1
    print(_fmt(res))
    print("\nBest flat per channel (highest unsaturated fiber-core signal):")
    for c, path in pick_flats(res).items():
        print(f"  {c:5s} -> {os.path.basename(path) if path else 'NONE (use mastercalib traces)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
