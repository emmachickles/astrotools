"""Phase-resolved spectroscopy of accreting binaries.

Instrument-agnostic. Give it a list of 1-D spectra with timestamps, an ephemeris,
and a rest wavelength; it produces the standard diagnostics:

  * :func:`orbital_phase`          -- phase from a linear or quadratic ephemeris
  * :func:`to_velocity`            -- wavelength -> velocity about a rest line
  * :func:`trailed_spectrogram`    -- the phase-velocity image (the S-wave plot)
  * :func:`rv_by_phase`            -- centroid radial velocity per phase bin
  * :func:`fit_rv_sine`            -- K, gamma, phase offset
  * :func:`doppler_backprojection` -- rough Doppler tomogram (filtered back-projection)
  * :func:`phase_smear`            -- how much orbit one exposure smears over
  * :func:`snr_per_phase_bin`      -- feasibility check BEFORE trusting any of the above

Conventions
-----------
Phase 0 is the ephemeris zero point (usually inferior conjunction of the accretor,
or mid-eclipse -- whatever ``t0`` means for that object). Velocity is positive
redshift. For the tomogram the standard accreting-binary convention is used:

    v_r(phi) = gamma - v_x cos(2 pi phi) + v_y sin(2 pi phi)

so v_x points from accretor to donor and v_y along the donor's orbital motion.
A ballistic stream / hot spot appears as an S-wave in the trail and as a
localised spot in the tomogram.

Caution
-------
A trailed spectrogram of pure noise looks convincingly like an S-wave to the eye.
Always run :func:`snr_per_phase_bin` first, and compare against a phase-scrambled
control (:func:`scramble_control`) before believing structure.
"""
from __future__ import annotations

import numpy as np

C_KMS = 299792.458


# ----------------------------------------------------------------- ephemeris
def orbital_phase(mjd, t0_mjd, period_days, pdot=None):
    """Orbital phase in [0,1).

    ``pdot`` is dP/dt (dimensionless, s/s). For a system with measurable pdot the
    quadratic term matters for ABSOLUTE phase over long baselines even when it is
    irrelevant within one night: the accumulated shift is
    ``0.5 * pdot * n**2 * P`` for ``n`` elapsed cycles, which for
    pdot = -1.6e-12 and n = 7e5 is about -200 s -- a 0.4 cycle error. Relative
    phase within a short run is unaffected.
    """
    mjd = np.asarray(mjd, float)
    n = (mjd - t0_mjd) / period_days
    if pdot:
        n = n - 0.5 * pdot * n ** 2
    return np.mod(n, 1.0)


def phase_smear(exptime_s, period_s):
    """Fraction of an orbit covered by one exposure (phase resolution limit)."""
    return float(exptime_s) / float(period_s)


# ----------------------------------------------------------------- velocity
def to_velocity(wave, line0):
    """Velocity (km/s) relative to rest wavelength ``line0`` (same units as wave)."""
    wave = np.asarray(wave, float)
    return C_KMS * (wave - line0) / line0


def _continuum(v, f, vlim, exclude=None):
    """Straight-line continuum fit outside ``exclude`` km/s of line centre."""
    m = np.isfinite(f) & (v > vlim[0]) & (v < vlim[1])
    if exclude is not None:
        m &= np.abs(v) > exclude
    if m.sum() < 5:
        return np.zeros_like(v)
    c = np.polyfit(v[m], f[m], 1)
    return np.polyval(c, v)


# ----------------------------------------------------------------- trail
def trailed_spectrogram(waves, fluxes, phases, line0, vlim=(-2000, 2000),
                        nv=120, nphase=10, normalise=True, exclude=None):
    """Bin spectra onto a (phase, velocity) grid about ``line0``.

    ``waves``/``fluxes`` are sequences of 1-D arrays (one per exposure), ``phases``
    the orbital phase of each. Returns ``(phase_centres, v_grid, image, counts)``;
    ``image`` is continuum-subtracted if ``normalise``, and NaN where a phase bin
    got no data.
    """
    v_grid = np.linspace(vlim[0], vlim[1], nv)
    edges = np.linspace(0.0, 1.0, nphase + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    acc = np.zeros((nphase, nv))
    cnt = np.zeros((nphase, nv))
    for w, f, ph in zip(waves, fluxes, phases):
        v = to_velocity(w, line0)
        y = np.asarray(f, float)
        if normalise:
            y = y - _continuum(v, y, vlim, exclude)
        k = min(int(ph * nphase), nphase - 1)
        good = np.isfinite(v) & np.isfinite(y)
        if good.sum() < 5:
            continue
        interp = np.interp(v_grid, v[good], y[good], left=np.nan, right=np.nan)
        ok = np.isfinite(interp)
        acc[k, ok] += interp[ok]
        cnt[k, ok] += 1
    img = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    return centres, v_grid, img, cnt


def scramble_control(waves, fluxes, phases, line0, seed_offsets=None, **kw):
    """Same trail with phases shuffled -- what noise alone produces.

    ``seed_offsets`` is a list of phase offsets to apply (deterministic; pass e.g.
    ``[0.13, 0.41, 0.77]``). Any structure surviving here is not orbital.
    """
    outs = []
    for off in (seed_offsets or [0.37]):
        ph = np.mod(np.asarray(phases, float) + off * np.arange(len(phases)), 1.0)
        outs.append(trailed_spectrogram(waves, fluxes, ph, line0, **kw)[2])
    return outs


# ----------------------------------------------------------------- RV
def rv_by_phase(centres, v_grid, img, vsearch=1500.0, emission=True, win=400.0):
    """Centroid velocity per phase bin.

    Two-step, and the second step matters: locate the peak within ``vsearch``,
    then centroid only within ``win`` km/s of it. A single centroid over the whole
    search window is diluted toward zero by continuum and noise pixels -- on a
    synthetic K = 320 km/s S-wave that error recovered K = 98 km/s.
    """
    rv = np.full(len(centres), np.nan)
    m = np.abs(v_grid) <= vsearch
    vv = v_grid[m]
    for i in range(len(centres)):
        y = img[i, m].astype(float).copy()
        if not np.isfinite(y).any():
            continue
        if not emission:
            y = -y
        y = y - np.nanmedian(y)                      # local baseline
        if not np.isfinite(y).any():
            continue
        j = int(np.nanargmax(y))                     # step 1: peak
        near = np.abs(vv - vv[j]) <= win             # step 2: local centroid
        w = np.where(np.isfinite(y) & near, np.clip(y, 0, None), 0.0)
        if w.sum() <= 0:
            rv[i] = float(vv[j])
            continue
        rv[i] = float(np.sum(vv * w) / np.sum(w))
    return rv


def fit_rv_sine(phase, rv, p0=None):
    """Least-squares ``rv = gamma - K sin(2 pi (phase - phi0))``.

    Returns ``dict(K, gamma, phi0, rms)``. Uses only finite points.
    """
    from scipy.optimize import curve_fit
    phase = np.asarray(phase, float)
    rv = np.asarray(rv, float)
    m = np.isfinite(phase) & np.isfinite(rv)
    if m.sum() < 4:
        return dict(K=np.nan, gamma=np.nan, phi0=np.nan, rms=np.nan, n=int(m.sum()))

    def model(p, K, gamma, phi0):
        return gamma - K * np.sin(2 * np.pi * (p - phi0))

    if p0 is None:
        p0 = [np.nanstd(rv[m]) * 1.4 or 100.0, np.nanmean(rv[m]), 0.0]
    try:
        pp, _ = curve_fit(model, phase[m], rv[m], p0=p0, maxfev=20000)
    except Exception:
        return dict(K=np.nan, gamma=np.nan, phi0=np.nan, rms=np.nan, n=int(m.sum()))
    res = rv[m] - model(phase[m], *pp)
    return dict(K=abs(float(pp[0])), gamma=float(pp[1]),
                phi0=float(np.mod(pp[2], 1.0)), rms=float(np.std(res)), n=int(m.sum()))


# ----------------------------------------------------------------- tomogram
def doppler_backprojection(centres, v_grid, img, npix=80, vmax=None, gamma=0.0):
    """Rough Doppler tomogram by filtered back-projection.

    For each (v_x, v_y) pixel, average the trail along its predicted radial
    velocity ``gamma - v_x cos(2 pi phi) + v_y sin(2 pi phi)``. This is the
    unregularised back-projection, not a maximum-entropy reconstruction: it is
    adequate for locating a bright spot and no more.
    """
    vmax = vmax or float(np.nanmax(np.abs(v_grid)))
    ax = np.linspace(-vmax, vmax, npix)
    VX, VY = np.meshgrid(ax, ax, indexing="xy")
    out = np.zeros_like(VX)
    hit = np.zeros_like(VX)
    for i, ph in enumerate(centres):
        row = img[i]
        if not np.isfinite(row).any():
            continue
        vr = gamma - VX * np.cos(2 * np.pi * ph) + VY * np.sin(2 * np.pi * ph)
        vals = np.interp(vr, v_grid, np.nan_to_num(row), left=np.nan, right=np.nan)
        ok = np.isfinite(vals)
        out[ok] += vals[ok]
        hit[ok] += 1
    return ax, np.where(hit > 0, out / np.maximum(hit, 1), np.nan)


# ----------------------------------------------------------------- feasibility
def snr_per_phase_bin(fluxes, line_snr_coadd, nphase):
    """Expected per-bin line S/N given the coadded detection significance.

    Splitting N exposures into ``nphase`` bins costs sqrt(nphase) in S/N. Run this
    BEFORE interpreting a trail: if the answer is below ~3 the trail is noise.
    """
    return float(line_snr_coadd) / np.sqrt(float(nphase))


def required_exptime(line_snr_coadd, exptime_used_s, target_snr_per_bin, nphase):
    """Total on-source seconds needed for ``target_snr_per_bin`` in each of ``nphase`` bins."""
    have = snr_per_phase_bin([], line_snr_coadd, nphase)
    if have <= 0:
        return np.inf
    return float(exptime_used_s) * (float(target_snr_per_bin) / have) ** 2

def rv_by_crosscorr(waves, fluxes, line0, template_w=None, template_f=None,
                    vlim=(-1500, 1500), nv=301, fit_halfwidth=350.0,
                    exclude=None, n_iter=3):
    """Radial velocity per spectrum by cross-correlation against a template.

    More robust than a centroid on a broad, noisy line: it uses the whole profile
    rather than the flux-weighted mean, which on real data is worth roughly a
    factor of two in precision. If no template is given, the mean of the input
    spectra is used (self-template -- fine for a relative RV curve, and it makes
    the systemic velocity meaningless by construction).

    Returns ``(rv, err)`` arrays. ``err`` comes from the curvature of a parabola
    fitted to the CCF peak, which is an internal precision, not an absolute one.

    TRAP, hit on real LLAMAS data 2026-09-13. If the spectra share a strong STATIC
    instrumental pattern -- as LLAMAS fibres do, via the additive per-camera floor
    -- the CCF locks onto that pattern instead of the line and returns near-zero
    shifts with implausibly small scatter. On J1013 it gave 8.7 km/s of scatter
    where photon noise alone requires ~240. Synthetic injection tests do not catch
    this, because synthetic data have no such pattern. Sanity-check every run: the
    measured scatter must be consistent with the formal errors and with
    FWHM / (2.355 * per-spectrum S/N). If it is far smaller, prefer a direct
    per-spectrum line fit, which cannot lock onto a flat pedestal.
    """
    import numpy as np
    grid = np.linspace(vlim[0], vlim[1], nv)
    prof = []
    for w, f in zip(waves, fluxes):
        v = to_velocity(np.asarray(w, float), line0)
        y = np.asarray(f, float)
        # `exclude` MUST cover the line: on a broad profile the continuum fit
        # otherwise runs through the line and subtracts it away. Omitting this
        # recovered K = 1 km/s from an injected K = 300.
        y = y - _continuum(v, y, vlim, exclude)
        g = np.isfinite(v) & np.isfinite(y)
        prof.append(np.interp(grid, v[g], y[g], left=np.nan, right=np.nan))
    prof = np.array(prof)

    if template_w is None:
        tmpl = np.nanmean(prof, axis=0)
    else:
        tv = to_velocity(np.asarray(template_w, float), line0)
        ty = np.asarray(template_f, float)
        ty = ty - _continuum(tv, ty, vlim, exclude)
        g = np.isfinite(tv) & np.isfinite(ty)
        tmpl = np.interp(grid, tv[g], ty[g], left=np.nan, right=np.nan)
    tmpl = np.nan_to_num(tmpl - np.nanmedian(tmpl))

    dv = grid[1] - grid[0]
    rv = np.full(len(prof), np.nan)
    err = np.full(len(prof), np.nan)

    def _measure(tmpl_):
        out_rv = np.full(len(prof), np.nan)
        out_er = np.full(len(prof), np.nan)
        for i, y in enumerate(prof):
            y = np.nan_to_num(y - np.nanmedian(y))
            cc = np.correlate(y, tmpl_, mode="same")
            lags = (np.arange(cc.size) - cc.size // 2) * dv
            k = int(np.nanargmax(np.where(np.abs(lags) <= fit_halfwidth, cc, -np.inf)))
            if k <= 0 or k >= cc.size - 1:
                continue
            y0, y1, y2 = cc[k - 1], cc[k], cc[k + 1]
            den = (y0 - 2 * y1 + y2)
            shift = 0.5 * (y0 - y2) / den if den != 0 else 0.0
            out_rv[i] = lags[k] + shift * dv
            off = np.abs(lags) > 2 * fit_halfwidth
            sig = np.nanstd(cc[off]) if off.sum() > 10 else np.nan
            curv = -den / dv ** 2
            out_er[i] = np.sqrt(abs(sig / curv)) if (np.isfinite(sig) and curv > 0) else np.nan
        return out_rv, out_er

    # Iterate: a self-template built from spectra that are MOVING is smeared, and
    # cross-correlating against a smeared template biases the amplitude toward
    # zero (injected K = 300 came back as 104). Shifting each spectrum to rest and
    # restacking sharpens the template and removes most of that bias.
    for _ in range(max(1, int(n_iter))):
        rv, err = _measure(tmpl)
        if n_iter <= 1:
            break
        shifted = []
        for i, y in enumerate(prof):
            if not np.isfinite(rv[i]):
                continue
            shifted.append(np.interp(grid, grid - rv[i], np.nan_to_num(y),
                                     left=np.nan, right=np.nan))
        if len(shifted) < 3:
            break
        new_t = np.nanmean(np.array(shifted), axis=0)
        tmpl = np.nan_to_num(new_t - np.nanmedian(new_t))
    return rv, err


def _unused_legacy_loop(prof, tmpl, grid, dv, fit_halfwidth):
    rv = np.full(len(prof), np.nan); err = np.full(len(prof), np.nan)
    for i, y in enumerate(prof):
        y = np.nan_to_num(y - np.nanmedian(y))
        cc = np.correlate(y, tmpl, mode="same")
        lags = (np.arange(cc.size) - cc.size // 2) * dv
        m = np.abs(lags) <= fit_halfwidth + abs(vlim[0]) * 0
        k = int(np.nanargmax(np.where(np.abs(lags) <= fit_halfwidth, cc, -np.inf)))
        if k <= 0 or k >= cc.size - 1:
            continue
        # parabola through the three points about the peak
        y0, y1, y2 = cc[k - 1], cc[k], cc[k + 1]
        den = (y0 - 2 * y1 + y2)
        shift = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        rv[i] = lags[k] + shift * dv
        # noise on the CCF away from the peak sets the peak-location error
        off = np.abs(lags) > 2 * fit_halfwidth
        sig = np.nanstd(cc[off]) if off.sum() > 10 else np.nan
        curv = -den / dv ** 2
        err[i] = np.sqrt(abs(sig / curv)) if (np.isfinite(sig) and curv > 0) else np.nan
    return rv, err
