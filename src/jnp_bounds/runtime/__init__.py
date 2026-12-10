"""Compilation, auditing, and XLA FFI for native kernels."""

from .cache import cache_dir
from .compiler import CompiledArtifact, compile_cpu, compile_cuda, compile_cuda_ptx
from .ffi import KernelSpec, ensure_registered, invoke_kernel
from .ptx_audit import (
    OccupancyEstimate,
    PtxAuditReport,
    PtxInstructionMix,
    SassStats,
    assert_fp32_clean,
    audit_ptx,
    estimate_occupancy,
)

__all__ = [
    "CompiledArtifact",
    "KernelSpec",
    "OccupancyEstimate",
    "PtxAuditReport",
    "PtxInstructionMix",
    "SassStats",
    "assert_fp32_clean",
    "audit_ptx",
    "cache_dir",
    "compile_cpu",
    "compile_cuda",
    "compile_cuda_ptx",
    "ensure_registered",
    "estimate_occupancy",
    "invoke_kernel",
]
