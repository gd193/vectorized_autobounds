"""Correctly-specified CUDA/host libm functions that Warp does not expose."""

from functools import cache

import warp as wp


@cache
def transcendentals(dtype: type) -> tuple:
    """(log1p, expm1) for float32/float64: CUDA libm on device, builtins on host."""
    if dtype not in (wp.float32, wp.float64):
        raise ValueError("Transcendentals require float32/float64")
    suffix = "f" if dtype == wp.float32 else ""

    @wp.func_native(f"""
        #ifdef __CUDA_ARCH__
        return log1p{suffix}(x);
        #else
        return __builtin_log1p{suffix}(x);
        #endif
        """)
    def log1p(x: dtype) -> dtype: ...

    @wp.func_native(f"""
        #ifdef __CUDA_ARCH__
        return expm1{suffix}(x);
        #else
        return __builtin_expm1{suffix}(x);
        #endif
        """)
    def expm1(x: dtype) -> dtype: ...

    return log1p, expm1
