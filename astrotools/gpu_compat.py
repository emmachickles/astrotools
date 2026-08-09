"""GPU compatibility patches (pycuda, CUDA toolkit mismatches)."""

from __future__ import annotations

_pycuda_patched = False


def patch_pycuda() -> None:
    """Patch pycuda.compiler.compile for GPUs newer than the CUDA toolkit.

    nvcc 12.2 doesn't know sm_120 (Blackwell / RTX 5070); this forces
    compilation to PTX via ``compute_89`` and lets the runtime driver JIT
    to the actual hardware.  The patch is idempotent — calling it more than
    once is safe.
    """
    global _pycuda_patched
    if _pycuda_patched:
        return

    import pycuda.compiler as _pycuda_compiler

    _orig_compile = _pycuda_compiler.compile

    def _patched_compile(source, nvcc="nvcc", options=None, keep=False,
                         no_extern_c=False, arch=None, code=None,
                         cache_dir=None, include_dirs=None, target="cubin"):
        if arch is None:
            arch, code, target = "compute_89", "compute_89", "ptx"
        return _orig_compile(source, nvcc, options, keep, no_extern_c,
                             arch, code, cache_dir, include_dirs, target)

    _pycuda_compiler.compile = _patched_compile
    _pycuda_patched = True
