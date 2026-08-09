# GPU-Accelerated TESS Light Curve Extraction

## Overview

The `astrotools.tess.gpu` module provides GPU-accelerated forced aperture photometry for extracting light curves from TESS full-frame images (FFIs). It uses CuPy for GPU computation and falls back automatically to NumPy when no CUDA device is available. The pipeline processes an entire sector/camera/CCD combination end-to-end: source matching, aperture precomputation, batched photometry, contamination analysis, best-aperture selection, and output serialization.

## Architecture

```
astrotools/tess/gpu/
├── _backend.py      # CuPy/NumPy abstraction layer
├── photometry.py    # Aperture index precomputation and photometry kernels
├── crowding.py      # Contamination and blending analysis
└── pipeline.py      # High-level sector extraction orchestrator
```

### Backend Abstraction (`_backend.py`)

The backend module provides four utilities that insulate the rest of the code from the CuPy/NumPy distinction:

| Function | Purpose |
|---|---|
| `gpu_available()` | Returns `True` if CuPy is installed and a CUDA device is detected |
| `get_array_module(device)` | Returns `(xp, actual_device)` — either `(cupy, "gpu")` or `(numpy, "cpu")` |
| `to_device(array, xp)` | Transfers a NumPy array to the target backend |
| `to_numpy(array)` | Transfers any array back to CPU |

Requesting `device="gpu"` when no GPU is present silently falls back to CPU.

### GPU Compatibility (`astrotools/gpu_compat.py`)

A separate `patch_pycuda()` function handles the case where the installed CUDA toolkit (e.g. nvcc 12.2) does not yet know about the GPU architecture (e.g. `sm_120` on Blackwell / RTX 5070). The patch forces compilation to PTX via `compute_89` and lets the runtime driver JIT-compile to the actual hardware.

## Pipeline Stages

The main entry point is `extract_sector_gpu()`. The idea is straightforward: for every star in a catalog, sum up the pixel values inside a small circle (the aperture) in each FFI, subtract the sky background estimated from a surrounding ring (the annulus), and record the result as one flux measurement. Repeat for hundreds of FFI frames and you have a light curve. The GPU acceleration comes from doing this for all stars simultaneously.

See `examples/gpu_tess_pipeline_visualization.ipynb` for interactive figures of each stage.

### Stage 1 -- Where are the stars? (Source matching)

The pipeline opens the first FFI to get its WCS (the mapping between sky coordinates and pixel coordinates). Every catalog source is projected onto the 2048x2048 pixel grid, and only sources that land on the CCD are kept.

### Stage 2 -- Build the lookup tables (Aperture index precomputation)

This is the key trick that makes the pipeline fast.

**The problem**: In traditional photometry you loop over every star, figure out which pixels fall inside its aperture, and sum them. With 100,000+ stars and 1,000+ frames, that is a lot of repeated geometry.

**The solution**: Because TESS pointing is very stable (< 0.1 pixel drift), the same pixels belong to the same star's aperture in every frame. So we figure out the pixel membership **once** and store it as a lookup table. Then extracting photometry from any frame is just an array indexing operation -- exactly the kind of work GPUs are designed for.

Concretely, for each star and each aperture radius, we store:

- **Which pixels**: a list of flat pixel indices (e.g., pixel 4197, 4198, 4199, ...).
- **How much of each pixel**: a weight between 0 and 1 for pixels on the aperture edge (sub-pixel precision).
- **Which entries are valid**: a mask that flags out-of-bounds pixels (stars near the CCD edge).

The same thing is done for the background annulus (the ring around the star used to estimate the sky level). These lookup tables are stored as `ApertureIndexSet` objects and transferred to the GPU once.

Default aperture radii: 0.5, 1.0, 1.5, 2.0, 2.5 pixels. Default annulus rings: (2.5-4.0), (3.0-5.0), (4.0-6.0) pixels. Every combination is tested (5 x 3 = 15 configurations) and the best one per star is chosen later.

### Stage 3 -- Who are the neighbors? (Contamination analysis)

TESS has large pixels (21 arcsec), so nearby stars often overlap. Before extracting photometry, the pipeline estimates how much light from neighboring stars contaminates each aperture:

1. Find all neighbors within 10 pixels using a spatial tree.
2. Weight each neighbor's contribution by its brightness (from catalog magnitudes) and distance (using a Gaussian PSF model).
3. Compute the contamination ratio: (neighbor light) / (total light). A value near 0 means the star is isolated; near 1 means it is heavily blended.

Stars above a configurable threshold (default 0.5) are flagged.

### Stage 4 -- Measure the flux (Batched photometry)

FFIs are processed in batches (default 32 frames at a time). While the GPU is working on the current batch, the next batch is being read from disk in a background thread (double-buffered I/O).

For each batch of frames:
1. Flatten each 2048x2048 image into a 1-D array of ~4 million pixels.
2. Transfer the batch to GPU memory.
3. For every aperture/annulus configuration: use the precomputed lookup tables to gather the relevant pixels for all stars at once, compute the weighted sum (aperture flux) and the median of the annulus pixels (background), and subtract: **net flux = aperture sum - background x aperture area**.

If the GPU runs out of memory, the pipeline automatically falls back to CPU for the affected batch.

### Stage 5 -- Pick the best aperture

Different stars need different aperture sizes. Faint stars do better with small apertures (less background noise), while bright stars do better with large apertures (capture more of the PSF wings). After all frames are processed, the pipeline picks the aperture configuration that gives the **lowest scatter** (MAD / median) independently for each star.

### Stage 6 -- Estimate uncertainties

Flux errors are computed from the CCD noise model (Poisson photon noise + background noise + read noise):

```
sigma = sqrt( |flux|/gain  +  area * (|background|/gain + read_noise^2) )
```

### Stage 7 -- Save results

Output numpy arrays follow the naming pattern `s{sector}_cam{camera}_ccd{ccd}_gpu_*.npy`:

| Suffix | Content |
|---|---|
| `_ts.npy` | Time stamps (BTJD) |
| `_lc.npy` | Best-aperture light curves, shape `(n_sources, n_frames)` |
| `_err.npy` | Flux uncertainties |
| `_id.npy` | Source identifiers |
| `_co.npy` | Sky coordinates (RA, Dec) |
| `_contam.npy` | Contamination ratios per source |
| `_blend.npy` | Blending flags (True = heavily contaminated) |
| `_best_ap.npy` | Which aperture config was best for each source |

## Usage

### Basic Extraction

```python
from astrotools.tess.gpu import extract_sector_gpu
from astrotools.tess import load_catalog

catalog_coords, catalog_ids = load_catalog("catalog.csv")

output_path = extract_sector_gpu(
    sector=56,
    camera=1,
    ccd=1,
    catalog_coords=catalog_coords,
    catalog_ids=catalog_ids,
    catalog_mags=catalog_mags,
    ffi_dir="/data/tess/s0056/cam1-ccd1",
    output_dir="/data/tess/s0056/s0056-lc",
    device="gpu",
)
```

### CPU-Only Mode

```python
output_path = extract_sector_gpu(
    ...,
    device="cpu",
)
```

### Custom Aperture Configuration

```python
output_path = extract_sector_gpu(
    ...,
    aperture_radii=[1.0, 1.5, 2.0],
    annulus_configs=[(2.0, 3.5), (3.0, 5.0)],
    batch_size=16,           # fewer frames per batch (less GPU memory)
    max_sources_per_chunk=50_000,  # smaller source chunks
)
```

## Post-Extraction Preprocessing

After extraction, light curves can be loaded and preprocessed using the CPU-based utilities:

```python
from astrotools.tess import load_tess_lc, preprocess_tess_lc

raw_lc = load_tess_lc(tic_id=123456789)
processed = preprocess_tess_lc(raw_lc, period_min=5.2, sigma_clip=3.0)
```

The preprocessing pipeline (`preprocess_tess_lc`) performs per-segment:
1. **Gap splitting**: Sub-segments separated at gaps > 5× the cadence.
2. **Normalization**: Each sub-segment divided by its median flux.
3. **Iterative sigma clipping**: Configurable sigma threshold and iteration count.
4. **Slow-trend removal**: Running median filter (auto-scaled to 10× the known period or 6 hours default).
5. **Hard flux bounds**: Discard remaining outliers outside [0.2, 5.0] relative flux.
6. **Per-point weighting**: Inverse-variance weights from local scatter.

## How CuPy is used

### What is CuPy?

[CuPy](https://cupy.dev/) is a NumPy-compatible array library that runs on
NVIDIA GPUs via CUDA. It mirrors the NumPy API almost exactly -- `cupy.sum()`,
`cupy.nanmedian()`, `cupy.where()`, etc. all work the same way -- but the
arrays live in GPU memory and the operations run on GPU cores. This means the
pipeline code does not contain any hand-written CUDA kernels; it is ordinary
array code that happens to execute on the GPU.

### The `xp` pattern

The entire pipeline is written against a variable called `xp` (short for "array
module"), which is either `numpy` or `cupy` depending on what hardware is
available. At startup the pipeline calls:

```python
xp, actual_device = get_array_module(device="gpu")
# xp = cupy  if a GPU is found
# xp = numpy if not (silent fallback)
```

From that point on, every array operation uses `xp` instead of `np`:

```python
# This line is identical whether xp is numpy or cupy:
ap_flux = xp.sum(ap_vals * ap_weights * ap_mask, axis=1)
```

Because CuPy's API matches NumPy's, the same code path handles both CPU and GPU
execution with no branching or duplication.

### Data flow: CPU ↔ GPU transfers

The pipeline minimizes data transfers between CPU and GPU memory, since these
are a common bottleneck. The transfer pattern is:

1. **Once at startup**: the precomputed aperture index arrays (`indices`,
   `weights`, `mask`, `area`) are transferred to GPU memory with `to_device()`
   and stay there for the entire run. For 100,000 sources with a radius-2.5
   aperture, this is roughly 100K × 30 pixels × 4 bytes ≈ 12 MB per config --
   easily fits in GPU memory.

2. **Once per batch**: a batch of flattened FFI images (e.g. 32 frames ×
   2048 × 2048 × 4 bytes ≈ 512 MB) is transferred to the GPU.

3. **Once per batch**: the resulting flux and background arrays are transferred
   back to CPU with `to_numpy()` and accumulated into the output arrays.

```
CPU                                GPU
───────────────                    ───────────────
Aperture indices ──── to_device ──→ (stays resident)
                                    │
FFI batch (32 frames) ─ to_device ─→ images_dev
                                    │
                                    ├─ ap_vals = images_dev[:, ap_indices]
                                    ├─ ap_flux = xp.sum(ap_vals * weights, axis=2)
                                    ├─ ann_vals = images_dev[:, ann_indices]
                                    ├─ bg = xp.nanmedian(ann_vals, axis=2)
                                    ├─ flux = ap_flux - bg * area
                                    │
flux, bg arrays ←── to_numpy ──────┘
```

### Why GPUs help here

The photometry extraction is a **gather** operation: for each of N sources,
read M pixel values from a large image array, multiply by weights, and sum.
This is:

- **Embarrassingly parallel**: every source is independent of every other.
- **Memory-bound**: the bottleneck is reading pixel values from memory, not
  arithmetic. GPUs have 10–50× higher memory bandwidth than CPUs
  (e.g. 1 TB/s on an RTX 4090 vs ~50 GB/s on a modern CPU).
- **Uniform work per thread**: every source does the same number of operations,
  so GPU threads stay busy without load-imbalance stalls.

On a typical TESS CCD with ~100,000 sources, the GPU processes all sources in
a single vectorized call. On CPU the same NumPy code works but takes longer
because the parallelism is limited to CPU SIMD width (AVX-512 = 16 floats) vs
thousands of GPU threads.

### The linear-algebra picture: SpMM vs gather

A useful way to think about what the GPU is doing is as a **sparse
matrix-matrix multiply** (SpMM):

```
I  = image batch              (Npix, Nframes)   e.g. (4 194 304, 32)
A  = aperture weight matrix   (Nstar, Npix)     e.g. (100 000, 4 194 304)

F_ap = A @ I                  (Nstar, Nframes)  ← all aperture fluxes in one multiply
```

Each row of **A** is mostly zeros -- a star with a radius-2.5 aperture only
touches ~30 out of 4 million pixels -- so **A** is extremely sparse
(~0.0007% non-zero). The product `A @ I` gives the weighted aperture sum for
every star in every frame simultaneously.

The code does not literally build a sparse matrix and call cuSPARSE. Instead it
implements the same operation as a **gather + element-wise multiply + sum**:

```python
# images_flat:    (Nframes, Npix)     — batch of flattened FFIs on GPU
# ap_indices:     (Nstar, max_ap_pix) — precomputed flat pixel indices
# ap_weights:     (Nstar, max_ap_pix) — precomputed fractional weights
# ap_mask:        (Nstar, max_ap_pix) — valid-pixel mask

# Step 1: gather — pull out each star's pixels from every frame
ap_vals = images_flat[:, ap_indices]          # (Nframes, Nstar, max_ap_pix)

# Step 2: weighted sum — multiply by weights and sum over pixels
ap_flux = xp.sum(ap_vals * ap_weights * ap_mask, axis=2)  # (Nframes, Nstar)
```

This is mathematically identical to `F = A @ I^T`, but implemented via fancy
indexing rather than a sparse matrix format. Why?

- **Structured sparsity**: every row of **A** has exactly the same number of
  non-zeros (`max_ap_pix`), so fancy indexing produces a regular 3-D array with
  no padding overhead. A general sparse format (CSR, COO) would add indirection
  and irregularity that the GPU handles less efficiently.
- **No format conversion**: the precomputed `ApertureIndexSet` arrays *are*
  the sparse matrix in "gathered" form. No need to build and manage a separate
  CSR/COO structure.
- **CuPy does the rest**: CuPy translates the fancy index
  `images_flat[:, ap_indices]` into a GPU gather kernel automatically. The
  element-wise multiply and `sum(axis=2)` fuse into standard CuPy reduction
  kernels. No hand-written CUDA is needed.

The same gather pattern is used for the annulus background, except the reduction
is `nanmedian` instead of a weighted sum (which is why it falls back to a
per-frame loop -- median requires sorting, which is more memory-intensive than
a sum).

### What runs on CPU vs GPU

| Stage | Device | Why |
|---|---|---|
| Source matching (WCS projection) | CPU | Astropy WCS is CPU-only; done once |
| Aperture index precomputation | CPU | Integer geometry; done once, then transferred |
| Contamination analysis (KD-tree) | CPU | `scipy.spatial.cKDTree` is CPU-only; done once |
| **Batched photometry (gather + sum)** | **GPU** | **The hot loop -- processes all frames × all sources** |
| Background estimation (nanmedian) | GPU | Per-frame median over annulus pixels |
| Best aperture selection | CPU | Done once after all frames are processed |
| Error estimation | CPU | Simple vectorized math; done once |

The only stage that truly benefits from GPU acceleration is the batched
photometry (Stage 4), which is also the stage that dominates runtime. The
one-time CPU stages (matching, index precomputation, contamination) are fast
enough that they are not worth porting to GPU.

### OOM (out-of-memory) resilience

GPU memory is limited (e.g. 12 GB on an RTX 4070, 24 GB on an RTX 4090).
The pipeline handles this in two ways:

- **Source chunking**: if the number of sources exceeds `max_sources_per_chunk`
  (default 100,000), the aperture indices are sliced and processed in chunks.
- **Automatic CPU fallback**: if a `cupy.cuda.memory.OutOfMemoryError` is
  raised during `to_device()` or `gpu_batch_photometry()`, the pipeline catches
  it, logs a warning, and re-runs the affected batch or chunk using NumPy on
  CPU. The rest of the extraction continues on GPU.

This means the pipeline will always complete, even if the GPU is too small for
the data -- it just runs slower for the overflowed batches.

## Dependencies

**Required**: `numpy`, `astropy`, `scipy`

**GPU acceleration**: `cupy` (with CUDA toolkit)

**Optional**: `photutils` (for non-GPU aperture photometry), `pycuda` (with `gpu_compat.patch_pycuda()` for newer GPU architectures)
