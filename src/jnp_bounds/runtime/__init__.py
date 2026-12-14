"""Compilation, auditing, and XLA FFI for native kernels."""

from .cache import cache_dir
from .compiler import compile_cpu, compile_cuda, compile_cuda_ptx
from .ffi import KernelSpec, ensure_registered, invoke_kernel
from .ptx_audit import (
    assert_fp32_clean,
    audit_ptx,
)

__all__ = [
    "KernelSpec",
    "assert_fp32_clean",
    "audit_ptx",
    "cache_dir",
    "compile_cpu",
    "compile_cuda",
    "compile_cuda_ptx",
    "ensure_registered",
    "invoke_kernel",
]
