"""Pipeline orchestration for the fused-MLP path.

Sibling to tinynn_pipeline_jit.py — same external API surface, but routes
to the single-launch fused kernel instead of the per-layer FFI loop.
ISOLATION: this module never modifies tinynn_pipeline_jit.py's behavior.
The two paths can be benchmarked side-by-side via the use_fused flag on
taylor_bounds_mlp.

Phase 0 (this commit): the fused entry forwards to the existing per-layer
pipeline. This proves the dispatch routing without changing observable
behavior. Subsequent phases swap the implementation for the real fused
kernel while keeping the API stable.
"""
from __future__ import annotations

from typing import Any
import jax.numpy as jnp
import numpy as np

from jnp_bounds.types import MixedIntervalPolynomial
from jnp_bounds.interval_arithmetic import Interval

# Reuse weight prep + per-layer pipeline (Phase 0 forwards to it)
from jnp_bounds.warp_kernels.fused_neural_field_tc.tinynn_pipeline_jit import (
    TinyNNJitWeights,
    prepare_weights_tinynn_jit,
    fused_taylor_bounds_tinynn_jit,
    fused_taylor_bounds_tinynn_jit_runtime_params,
    D_HIDDEN as _DEFAULT_D_HIDDEN,
)
from jnp_bounds.warp_kernels.fused_neural_field_tc.tinynn_fused_mlp import (
    is_fused_supported,
)


def fused_taylor_bounds_tinynn_jit_fused(
    w: TinyNNJitWeights,
    x0,
    trust_region: Interval,
    batch_size: int,
    depth: int,
    activation: str = "swish",
    eps_widening_bits=None,
    matmul_kind: str = "bf16x9_ozaki",
    d_hidden: int = _DEFAULT_D_HIDDEN,
    absW_in_smem: bool = True,
    W_in_smem: bool = True,
) -> MixedIntervalPolynomial:
    """Single-launch fused-MLP forward.  Same return shape as the per-layer path.

    Phase 0: forwards to fused_taylor_bounds_tinynn_jit (the per-layer path).
    Phase 1+ will swap in a real fused kernel for supported configs and
    fall back to the per-layer path for unsupported ones.

    Args:
      Same as fused_taylor_bounds_tinynn_jit. The (absW_in_smem, W_in_smem)
      flags are accepted for API symmetry and used by the per-layer path
      when this falls back; the fused kernel may or may not honor them
      depending on its internal smem strategy (still TBD).
    """
    if not is_fused_supported(d_hidden, matmul_kind):
        # Fallback: route to existing per-layer path. This keeps callers
        # working at any (d_hidden, kind) the per-layer path supports.
        return fused_taylor_bounds_tinynn_jit(
            w, x0, trust_region, batch_size, depth,
            activation=activation, eps_widening_bits=eps_widening_bits,
            matmul_kind=matmul_kind, d_hidden=d_hidden,
            absW_in_smem=absW_in_smem, W_in_smem=W_in_smem,
        )
    # Phase 0: forward to per-layer path even for supported configs (same
    # observable behavior; routes through this function so callers exercising
    # use_fused=True get a working path while the kernel is being built).
    return fused_taylor_bounds_tinynn_jit(
        w, x0, trust_region, batch_size, depth,
        activation=activation, eps_widening_bits=eps_widening_bits,
        matmul_kind=matmul_kind, d_hidden=d_hidden,
        absW_in_smem=absW_in_smem, W_in_smem=W_in_smem,
    )


def fused_taylor_bounds_tinynn_jit_fused_runtime_params(
    params,
    x0,
    trust_region: Interval,
    batch_size: int,
    depth: int,
    activation: str = "swish",
    eps_widening_bits=None,
    matmul_kind: str = "bf16x9_ozaki",
    d_hidden: int = _DEFAULT_D_HIDDEN,
    absW_in_smem: bool = True,
    W_in_smem: bool = True,
) -> MixedIntervalPolynomial:
    """Runtime-params variant of ``fused_taylor_bounds_tinynn_jit_fused``.

    Phase 0: forwards to the per-layer runtime-params entry. Phase 1+
    will route to a real fused kernel for supported configs.
    """
    return fused_taylor_bounds_tinynn_jit_runtime_params(
        params, x0, trust_region, batch_size, depth,
        activation=activation, eps_widening_bits=eps_widening_bits,
        matmul_kind=matmul_kind, d_hidden=d_hidden,
        absW_in_smem=absW_in_smem, W_in_smem=W_in_smem,
    )
