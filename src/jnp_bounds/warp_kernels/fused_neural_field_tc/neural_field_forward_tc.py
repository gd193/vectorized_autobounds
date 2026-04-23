"""Full 4-layer forward pass using TC K_B' for hidden-hidden transitions.

Architecture (hardcoded):
    x ∈ R^3  → W1/b1 → swish → W2/b2 → swish → W3/b3 → swish → W4/b4 → y ∈ R^d_out
    d_hidden=64 for layers 1-3;  W4 reduces to arbitrary d_out (= 1 for
    our neural-field smoke).

Layer plan:

    Layer 1 (K_A' analog, d_in=3 → d_hidden=64):
        JAX einsum for affine (tensor cores offer nothing at d_in=3),
        then the existing Warp ``fused_elementwise_compose_inner_deg1``
        kernel for Group-A compose.

    Layers 2, 3 (K_B' at d_hidden=64):
        TC kernel ``_k_b_prime_tc_d64`` for the affine, then the existing
        Warp ``fused_elementwise_compose_degree2`` kernel for Group-B
        compose (in-place).

    Layer 4 (K_C' analog, d_hidden=64 → d_out=1):
        JAX affine on (c, hw) → (lo, hi).  No compose (identity activation
        on the output).

The pipeline moves between JAX and Warp arrays via DLPack; all kernel
launches are on the same CUDA stream.

Public entry:

    fused_taylor_bounds_neural_field_tc(params, x0, trust_region,
                                         batch_size, activation="swish",
                                         jnp_dtype=jnp.float32, dim=3)

Returns the final ``MixedIntervalPolynomial``.
"""

from functools import lru_cache
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import warp as wp

from jnp_bounds.elementwise_functions import FUNCTION_NAME_MAP
from jnp_bounds.interval_arithmetic import Interval
from jnp_bounds.types import MixedIntervalPolynomial
from jnp_bounds.utils.dim_degree_coefficients import (
    dim_degree_to_coeff_len_cache,
    dim_degree_to_exponents_cache,
)

from jnp_bounds.warp_kernels.fused_neural_field_tc._k_b_prime_tc_d64 import (
    launch_k_b_prime_tc_d64,
    D_IN as D_HIDDEN,
    NUM_REAL,
    NUM_INTV,
)
from jnp_bounds.warp_kernels.compose_polynomials.fused_elementwise_compose_degree2 import (
    kernel_fused_elementwise_compose_degree2,
)
from jnp_bounds.warp_kernels.compose_polynomials.fused_compose_inner_deg1 import (
    kernel_fused_elementwise_compose_inner_deg1,
)


# ─── cached kernel builders ────────────────────────────────────────

@lru_cache(maxsize=None)
def _cached_compose_group_a(batch: int, d_hidden: int, function_name: str):
    """Group-A compose kernel (inner_deg=1 → outer_deg=2)."""
    return kernel_fused_elementwise_compose_inner_deg1(
        data_shape=(batch, d_hidden),
        jnp_dtype=jnp.float32,
        dim=3,
        function_index=FUNCTION_NAME_MAP[function_name],
        outer_degree=2,
        return_jax_ffi_flag=False,
    )


@lru_cache(maxsize=None)
def _cached_compose_group_b(batch: int, d_hidden: int, function_name: str):
    """Group-B compose kernel (inner=outer=2)."""
    return kernel_fused_elementwise_compose_degree2(
        data_shape=(batch, d_hidden),
        jnp_dtype=jnp.float32,
        dim=3,
        function_index=FUNCTION_NAME_MAP[function_name],
        return_jax_ffi_flag=False,
    )


# ─── identity enclosure (layer-1 input) ──────────────────────────────

def _identity_enclosure_real_coeffs(
    x0: np.ndarray, batch: int, dim: int
) -> np.ndarray:
    """Build the degree-1 identity enclosure's real-coeffs tensor.

    Shape: (num_real = 1 + dim, batch, dim). Storage layout: row 0 is
    x0 broadcast; rows 1..dim are the reverse-linear identity rows
    (row 1 = indicator for δ_dim, ..., row dim = indicator for δ_1).
    """
    identity = np.asarray(
        dim_degree_to_exponents_cache.static[(dim, 1)][0][1:], np.float32
    )  # (dim, dim)
    x0_slot = x0[None, :, :]                              # (1, B, dim)
    id_slot = np.broadcast_to(
        identity[:, None, :], (dim, batch, dim)
    )                                                     # (dim, B, dim)
    return np.concatenate([x0_slot, id_slot], axis=0)     # (1+dim, B, dim)


# ─── Public entry ────────────────────────────────────────────────────

class TCPipelineBuffers(NamedTuple):
    """Pre-allocated buffers for one (batch_size, d_hidden, d_out) shape.

    Re-use across repeated forward passes to avoid allocation overhead.
    """
    z1_real: Any   # (NUM_REAL, B, d_hidden) fp32
    z1_lo:   Any
    z1_hi:   Any
    z2_real: Any
    z2_lo:   Any
    z2_hi:   Any
    z3_real: Any
    z3_lo:   Any
    z3_hi:   Any


def _alloc_buffers(batch: int, d_hidden: int) -> TCPipelineBuffers:
    def mk(shape):
        return wp.zeros(shape, dtype=wp.float32)
    r_shape = (NUM_REAL, batch, d_hidden)
    i_shape = (NUM_INTV, batch, d_hidden)
    return TCPipelineBuffers(
        mk(r_shape), mk(i_shape), mk(i_shape),
        mk(r_shape), mk(i_shape), mk(i_shape),
        mk(r_shape), mk(i_shape), mk(i_shape),
    )


class TCLayerWeights(NamedTuple):
    """Per-layer kernel-ready weight arrays (pre-cast for TC layers)."""
    # Layer 1 (JAX)
    W1_j: Any  # (d_hidden, dim) fp32
    b1_j: Any  # (d_hidden,) fp32
    # Layer 2, 3 (Warp, fp16 for TC matmul)
    W2_wp:    Any  # (d_hidden, d_hidden) fp16
    absW2_wp: Any
    b2_wp:    Any  # fp32
    W3_wp:    Any
    absW3_wp: Any
    b3_wp:    Any
    # Layer 4 (JAX)
    W4_j:    Any  # (d_out, d_hidden) fp32
    absW4_j: Any
    b4_j:    Any


def prepare_weights(params: NamedTuple) -> TCLayerWeights:
    """Convert a Flax-style params NamedTuple into pipeline-ready arrays.

    Called once per model. The fp16 casts for W2/W3 and the |W| precomputes
    are done here.

    params is expected to have attributes: w1, b1, w2, b2, w3, b3, w4, b4.
    Shape convention (Flax kernel shape):
        wN : (d_in_layer_N, d_out_layer_N)
        bN : (d_out_layer_N,)  or (d_out_layer_N, 1) — flattened if needed.
    """
    def _flatten(b):
        b = np.asarray(b, dtype=np.float32)
        return b.reshape(-1)

    w1 = np.asarray(params.w1, dtype=np.float32)
    b1 = _flatten(params.b1)
    # Kernel contract: W shape (d_hidden, dim) for "W @ x + b" in layer 1.
    # Flax's Dense stores weights as (d_in, d_out); transpose for einsum.
    W1_j = jnp.asarray(w1.T if w1.shape[0] == 3 else w1)  # (d_hidden, dim)
    b1_j = jnp.asarray(b1)

    w2 = np.asarray(params.w2, dtype=np.float32)
    # TC kernel contract: W shape (d_out, d_in)
    W2 = w2.T if w2.shape[0] != D_HIDDEN else w2
    W2_wp    = wp.array(W2.astype(np.float16), dtype=wp.float16)
    absW2_wp = wp.array(np.abs(W2).astype(np.float16), dtype=wp.float16)
    b2_wp    = wp.array(_flatten(params.b2), dtype=wp.float32)

    w3 = np.asarray(params.w3, dtype=np.float32)
    W3 = w3.T if w3.shape[0] != D_HIDDEN else w3
    W3_wp    = wp.array(W3.astype(np.float16), dtype=wp.float16)
    absW3_wp = wp.array(np.abs(W3).astype(np.float16), dtype=wp.float16)
    b3_wp    = wp.array(_flatten(params.b3), dtype=wp.float32)

    w4 = np.asarray(params.w4, dtype=np.float32)
    # Layer 4: JAX einsum "kbi,ij->kbj". Want shape (d_hidden, d_out).
    W4 = w4 if w4.shape[0] == D_HIDDEN else w4.T
    W4_j    = jnp.asarray(W4)
    absW4_j = jnp.asarray(np.abs(W4))
    b4_j    = jnp.asarray(_flatten(params.b4))

    return TCLayerWeights(
        W1_j=W1_j, b1_j=b1_j,
        W2_wp=W2_wp, absW2_wp=absW2_wp, b2_wp=b2_wp,
        W3_wp=W3_wp, absW3_wp=absW3_wp, b3_wp=b3_wp,
        W4_j=W4_j, absW4_j=absW4_j, b4_j=b4_j,
    )


def fused_taylor_bounds_neural_field_tc(
    w: TCLayerWeights,
    x0: np.ndarray,
    trust_region: Interval,
    batch_size: int,
    buffers: TCPipelineBuffers | None = None,
    activation: str = "swish",
    dim: int = 3,
) -> MixedIntervalPolynomial:
    """Compute degree-2 Taylor bounds for a 3→64→64→64→d_out swish MLP.

    Args:
        w:            TCLayerWeights from ``prepare_weights(params)``.
        x0:           (batch_size, dim) numpy or JAX array.
        trust_region: Interval with (dim,) lower/upper.
        batch_size:   Number of samples per forward pass.
        buffers:      Optional pre-allocated ``TCPipelineBuffers``.
        activation:   Name in FUNCTION_NAME_MAP (default "swish").
        dim:          Input dimension (= 3).

    Returns:
        MixedIntervalPolynomial at shape (num_real, B, d_out) /
        (num_intv, B, d_out) where d_out is read from W4.
    """
    assert dim == 3, "hardcoded for dim=3"
    d_out = int(w.W4_j.shape[1])

    # ── Layer 1: JAX affine W1 @ x_id + b1, then Warp Group-A compose
    x_id = _identity_enclosure_real_coeffs(
        np.asarray(x0, dtype=np.float32), batch_size, dim,
    )  # (4, B, 3) fp32

    # einsum: (4, B, 3) @ (d_hidden, dim).T = (4, B, d_hidden)
    # Equivalent: y[k, b, j] = Σ_i x_id[k, b, i] * W1_j[j, i]
    y1_real_j = jnp.einsum("kbi,ji->kbj", jnp.asarray(x_id), w.W1_j)
    y1_real_j = y1_real_j.at[0].add(w.b1_j[None, :])
    jax.block_until_ready(y1_real_j)

    # DLPack hand-off to Warp for the compose step.
    y1_real_wp = wp.from_dlpack(y1_real_j)

    # Output buffers for Group-A compose
    if buffers is None:
        buffers = _alloc_buffers(batch_size, D_HIDDEN)
    z1_real, z1_lo, z1_hi = buffers.z1_real, buffers.z1_lo, buffers.z1_hi

    compose_A = _cached_compose_group_a(batch_size, D_HIDDEN, activation)

    tr_lo_np = np.asarray(trust_region.lower, dtype=np.float32)
    tr_hi_np = np.asarray(trust_region.upper, dtype=np.float32)
    tr_lo_wp = wp.array(tr_lo_np, dtype=wp.float32)
    tr_hi_wp = wp.array(tr_hi_np, dtype=wp.float32)

    wp.launch(
        compose_A,
        dim=batch_size * D_HIDDEN,
        inputs=[tr_lo_wp, tr_hi_wp, y1_real_wp,
                z1_real, z1_lo, z1_hi],
    )

    # ── Layer 2: TC K_B' + Group-B compose
    z2_real, z2_lo, z2_hi = buffers.z2_real, buffers.z2_lo, buffers.z2_hi
    launch_k_b_prime_tc_d64(
        w.W2_wp, w.absW2_wp, w.b2_wp,
        z1_real, z1_lo, z1_hi,
        z2_real, z2_lo, z2_hi,
        batch_size,
    )
    compose_B = _cached_compose_group_b(batch_size, D_HIDDEN, activation)
    wp.launch(
        compose_B,
        dim=batch_size * D_HIDDEN,
        inputs=[tr_lo_wp, tr_hi_wp, z2_real, z2_lo, z2_hi],
    )

    # ── Layer 3: TC K_B' + Group-B compose
    z3_real, z3_lo, z3_hi = buffers.z3_real, buffers.z3_lo, buffers.z3_hi
    launch_k_b_prime_tc_d64(
        w.W3_wp, w.absW3_wp, w.b3_wp,
        z2_real, z2_lo, z2_hi,
        z3_real, z3_lo, z3_hi,
        batch_size,
    )
    wp.launch(
        compose_B,
        dim=batch_size * D_HIDDEN,
        inputs=[tr_lo_wp, tr_hi_wp, z3_real, z3_lo, z3_hi],
    )

    # ── Layer 4: JAX affine (c, hw) → (lo, hi). No compose.
    # Bring z3 back into JAX via DLPack protocol.
    z3_real_j = jax.dlpack.from_dlpack(z3_real)
    z3_lo_j   = jax.dlpack.from_dlpack(z3_lo)
    z3_hi_j   = jax.dlpack.from_dlpack(z3_hi)

    y4_real, y4_lo, y4_hi = _layer4_affine(
        z3_real_j, z3_lo_j, z3_hi_j, w.W4_j, w.absW4_j, w.b4_j,
    )
    jax.block_until_ready((y4_real, y4_lo, y4_hi))

    return MixedIntervalPolynomial(
        real_coeffs=y4_real,
        interval_coeffs=Interval(lower=y4_lo, upper=y4_hi),
    )


@jax.jit
def _layer4_affine(real, lo, hi, W, absW, bias):
    """(4, B, 64) × (64, d_out) → (4, B, d_out), plus (c, hw) path for lo/hi.

    Branchless: c = (lo+hi)/2, hw = (hi-lo)/2
      new_c  = c @ W;   new_hw = hw @ |W|
      new_lo = new_c - new_hw;   new_hi = new_c + new_hw
    """
    new_real = jnp.einsum("kbi,ij->kbj", real, W)
    new_real = new_real.at[0].add(bias[None, :])
    c  = (lo + hi) * 0.5
    hw = (hi - lo) * 0.5
    new_c  = jnp.einsum("kbi,ij->kbj", c, W)
    new_hw = jnp.einsum("kbi,ij->kbj", hw, absW)
    new_lo = new_c - new_hw
    new_hi = new_c + new_hw
    return new_real, new_lo, new_hi
