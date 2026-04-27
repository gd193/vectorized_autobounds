"""Fused multi-layer TinyNN kernel — entire D-layer MLP forward in one Warp kernel.

ISOLATION: this module is independent of tinynn_dense_single.py. The
existing per-layer FFI path stays untouched; this is an opt-in alternative
selected via `use_fused=True` on the public taylor_bounds_mlp entry.

Scope (intentionally narrow for first implementation):
  * d_hidden = 32 only (smem fits comfortably; broader widths planned later)
  * matmul_kind ∈ {"fp16_tc", "bf16x9_ozaki"}
  * activation = swish, max_degree = 2 (matches existing compose contract)

Smem layout (per block, d_hidden=32, batch_per_block=32):
  z_real     [4 × 32 × 32 fp32]     = 16 KB    ← activations resident across layers
  z_lo       [6 × 32 × 32 fp32]     = 24 KB
  z_hi       [6 × 32 × 32 fp32]     = 24 KB
  smem_W     [varies by kind]        ≈ 4-12 KB
  smem_absW  [varies by kind]        ≈ 4-12 KB
  smem_bias  [32 fp32]               = 0.125 KB
  smem_x     [staging]               ≈ 2-6 KB
                                     ─────
  total                              ≈ 70-90 KB  (fits sm_120 100 KB cap)

Implementation phases (each gated on bit-equality vs the per-layer pipeline):
  Phase 0  (this commit) — scaffolding: file + builder shell + dispatch route.
              Delegates to the existing per-layer FFI under the hood, so the
              new path is observably identical to the old one. Validates the
              wiring; no perf change.
  Phase 1  — smem-pointer dense PTX: dense kernel reads/writes smem activation
              buffers instead of FFI input arrays. Single-layer fused kernel.
  Phase 2  — inline compose body in the fused kernel using @wp.func reuse from
              compose_polynomials/fused_elementwise_compose_degree2.py.
  Phase 3  — multi-layer loop over depth-2 hidden layers; weights streamed
              per-iter.
  Phase 4  — bf16x9 path support (mirrors existing absW/W tile-staging).

Each phase is a separate commit with its own bit-equality gate at d_hidden=32,
depth ∈ {3, 9}, batch ∈ {32, 1024}, both kinds.
"""
from __future__ import annotations

# Phase 0: scaffolding only. The actual fused kernel build is filled in
# across subsequent phases. For now, the public builder simply forwards
# to the per-layer FFI builder so the dispatch path can be exercised.

# Hardwired contract for now — broader support per phase plan.
SUPPORTED_D_HIDDEN_FUSED = (32,)


def is_fused_supported(d_hidden: int, matmul_kind: str) -> bool:
    """Returns True if the fused kernel supports this (d_hidden, kind) combo.

    Used by the pipeline dispatch to decide whether to fall back to the
    per-layer path. Initial scope: d_hidden=32, both kinds.
    """
    return d_hidden in SUPPORTED_D_HIDDEN_FUSED and matmul_kind in ("fp16_tc", "bf16x9_ozaki")
