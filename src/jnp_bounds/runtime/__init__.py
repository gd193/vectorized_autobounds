"""Compilation, auditing, and XLA FFI for native kernels."""

from .cache import cache_dir
from .compiler import CompiledArtifact, compile_cpu, compile_cuda, compile_cuda_ptx
from .ffi import KernelSpec, ensure_registered, invoke_kernel
from .ptx_audit import (
    MaxRegSweepEntry,
    NcuProfileReport,
    OccupancyEstimate,
    PtxAuditReport,
    PtxInstructionMix,
    SassStats,
    assert_fp32_clean,
    audit_ptx,
    estimate_occupancy,
    profile_ncu,
    sweep_maxrregcount,
)

__all__ = [
    "CompiledArtifact",
    "KernelSpec",
    "MaxRegSweepEntry",
    "NcuProfileReport",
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
    "profile_ncu",
    "sweep_maxrregcount",
]
