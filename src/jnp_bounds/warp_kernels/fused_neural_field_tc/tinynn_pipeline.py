"""Full Taylor-bound MLP pipeline using the TinyNN fp16 TC Dense kernel
interleaved with the existing Warp compose kernels. d_hidden=32,
configurable depth.

Pipeline structure (depth=D ≥ 3, d_hidden=32, dim=3):

    Layer 1 (K_A' analog, d_in=3 → 32):
        JAX einsum for affine (Dense on 3-wide input — TC isn't worth it).
        Then Warp Group-A compose (fused_elementwise_compose_inner_deg1).

    Layers 2..D-1 (K_B' at d_hidden=32):
        TinyNN(depth=1) raw-PTX kernel for Dense (fp16 TC).
        Then Warp Group-B compose (fused_elementwise_compose_degree2).

    Layer D (K_C' analog, 32 → d_out=1):
        JAX einsum for Dense (output layer).  No compose.

Launch count at D=9, d_hidden=32: ~17 total (down from 71 in the
generic use_warp=False path). Most of the host-floor win.

Phase N4 (optional): inline Group-B compose into the TinyNN snippet to
collapse to ~3 launches total.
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

from jnp_bounds.warp_kernels.compose_polynomials.fused_elementwise_compose_degree2 import (
    kernel_fused_elementwise_compose_degree2,
)
from jnp_bounds.warp_kernels.compose_polynomials.fused_compose_inner_deg1 import (
    kernel_fused_elementwise_compose_inner_deg1,
)
from jnp_bounds.warp_kernels.fused_neural_field_tc.tinynn_multilayer_tc_raw import (
    build_tinynn_multilayer_tc_raw, D_HIDDEN, NUM_REAL, NUM_INTV,
    padded_launch_size, BLOCK_DIM,
)


DIM = 3


# ─── cached kernel builders ────────────────────────────────────────

@lru_cache(maxsize=None)
def _cached_compose_group_a(batch: int, d_hidden: int, function_name: str):
    return kernel_fused_elementwise_compose_inner_deg1(
        data_shape=(batch, d_hidden),
        jnp_dtype=jnp.float32,
        dim=DIM,
        function_index=FUNCTION_NAME_MAP[function_name],
        outer_degree=2,
        return_jax_ffi_flag=False,
    )


@lru_cache(maxsize=None)
def _cached_compose_group_b(batch: int, d_hidden: int, function_name: str):
    return kernel_fused_elementwise_compose_degree2(
        data_shape=(batch, d_hidden),
        jnp_dtype=jnp.float32,
        dim=DIM,
        function_index=FUNCTION_NAME_MAP[function_name],
        return_jax_ffi_flag=False,
    )


@lru_cache(maxsize=None)
def _cached_tinynn_dense(eps_widening_bits: int):
    """Cached builder for the TinyNN(depth=1) Dense kernel.

    Keyed on eps_widening via a discrete bit representation so lru_cache
    can handle a float. We build depth=1 since we interleave compose
    between layers in this pipeline.
    """
    # Decode: eps_widening = d_hidden * 2^-bits  (bits=11 → γ_k = 32/2048 ≈ 1.56e-2)
    eps = float(D_HIDDEN * 2 ** -eps_widening_bits)
    return build_tinynn_multilayer_tc_raw(
        depth=1, eps_widening=eps, return_jax_ffi_flag=False,
    )


# ─── identity enclosure (layer-1 input) ──────────────────────────────

def _identity_enclosure_real_coeffs(x0, batch, dim):
    """Build the degree-1 identity enclosure's real-coeffs tensor.

    Shape: (1+dim, batch, dim). Row 0 is x0; rows 1..dim are the
    identity columns.
    """
    identity = np.asarray(
        dim_degree_to_exponents_cache.static[(dim, 1)][0][1:], np.float32
    )
    x0_slot = x0[None, :, :]
    id_slot = np.broadcast_to(identity[:, None, :], (dim, batch, dim))
    return np.concatenate([x0_slot, id_slot], axis=0)


# ─── Weight prep ────────────────────────────────────────────────────

class TinyNNWeights(NamedTuple):
    """Per-layer kernel-ready weights.

    depth = D hidden layers (incl. input affine, output affine).
    Layer 1 (input): Dense (d_in=3 → 32) in JAX.
    Layers 2..D-1 (middle hidden): Dense (32 → 32) in TinyNN fp16 TC.
    Layer D (output): Dense (32 → d_out) in JAX.
    """
    W1_j: Any         # (32, 3)    fp32 for einsum
    b1_j: Any         # (32,)      fp32
    Wh_list: list     # per-middle-layer (1, 32, 32) fp16 arrays
    absWh_list: list
    bh_list: list     # per-middle-layer (1, 32) fp32 arrays
    Wlast_j: Any      # (32, d_out) fp32
    absWlast_j: Any
    blast_j: Any


def prepare_weights_tinynn(params, depth: int) -> TinyNNWeights:
    """Pack an MLP's params (layer_sizes=[3, 32, …, 32, d_out]) into kernel form.

    Accepts either a list-of-arrays params (from measure_hlo_boundaries.init_params
    style: params.weights, params.biases) or a tuple of (weights, biases).
    """
    if hasattr(params, "weights"):
        Ws, bs = params.weights, params.biases
    else:
        Ws, bs = params
    assert len(Ws) == depth, f"expected {depth} weight matrices, got {len(Ws)}"
    # Layer 1 (input 3 → 32)
    W1 = np.asarray(Ws[0], dtype=np.float32)  # (3, 32)
    b1 = np.asarray(bs[0], dtype=np.float32).reshape(-1)
    # einsum contract: y = Σ_i x[...,i] * W1_j[j,i]  ⇒  store W1_j = W1.T = (32, 3)
    W1_j = jnp.asarray(W1.T if W1.shape[0] == DIM else W1)
    b1_j = jnp.asarray(b1)

    # Middle hidden layers (32 → 32), indices 1..depth-2.
    # Pre-slice each layer's weights into its own Warp array of shape
    # (1, 32, 32), matching the TinyNN(depth=1) kernel's W_all signature.
    num_middle = depth - 2
    Wh_list, absWh_list, bh_list = [], [], []
    for i in range(1, depth - 1):
        Wi = np.asarray(Ws[i], dtype=np.float32)  # Flax (d_in, d_out)
        # Kernel contract: W is (d_out, d_in).
        Wi_T = Wi.T.reshape(1, D_HIDDEN, D_HIDDEN)
        Wh_list.append(wp.array(Wi_T.astype(np.float16), dtype=wp.float16))
        absWh_list.append(wp.array(np.abs(Wi_T).astype(np.float16), dtype=wp.float16))
        bi = np.asarray(bs[i], dtype=np.float32).reshape(1, D_HIDDEN)
        bh_list.append(wp.array(bi, dtype=wp.float32))

    # Layer D (output 32 → d_out)
    Wlast = np.asarray(Ws[-1], dtype=np.float32)  # (32, d_out)
    blast = np.asarray(bs[-1], dtype=np.float32).reshape(-1)
    # einsum: y[...,j] = Σ_i x[...,i] * Wlast[i,j]. Keep (32, d_out) layout.
    Wlast_j = jnp.asarray(Wlast if Wlast.shape[0] == D_HIDDEN else Wlast.T)
    absWlast_j = jnp.abs(Wlast_j)
    blast_j = jnp.asarray(blast)

    return TinyNNWeights(
        W1_j=W1_j, b1_j=b1_j,
        Wh_list=Wh_list, absWh_list=absWh_list, bh_list=bh_list,
        Wlast_j=Wlast_j, absWlast_j=absWlast_j, blast_j=blast_j,
    )


# ─── Output layer (JAX) ────────────────────────────────────────────

@jax.jit
def _output_affine(real, lo, hi, W, absW, bias):
    new_real = jnp.einsum("kbi,ij->kbj", real, W)
    new_real = new_real.at[0].add(bias[None, :])
    c = (lo + hi) * 0.5
    hw = (hi - lo) * 0.5
    new_c = jnp.einsum("kbi,ij->kbj", c, W)
    new_hw = jnp.einsum("kbi,ij->kbj", hw, absW)
    return new_real, new_c - new_hw, new_c + new_hw


# ─── Pre-allocated scratch + per-layer output buffers ──────────────

class Buffers(NamedTuple):
    # One output buffer per hidden layer (NUM_REAL, B, 32) and (NUM_INTV, B, 32)
    z_real: list  # list[wp.array]
    z_lo: list
    z_hi: list
    # Single scratch for TinyNN (depth=1 doesn't really need it but kernel
    # signature requires it)
    s_real: Any
    s_lo: Any
    s_hi: Any
    # Warp trust-region arrays (cached once)
    tr_lo: Any
    tr_hi: Any


def _alloc_buffers(batch: int, depth: int, tr_lo: np.ndarray, tr_hi: np.ndarray) -> Buffers:
    r_shape = (NUM_REAL, batch, D_HIDDEN)
    i_shape = (NUM_INTV, batch, D_HIDDEN)
    num_hidden = depth - 1  # layers 1..D-1 all write 32-wide output
    z_real = [wp.zeros(r_shape, dtype=wp.float32) for _ in range(num_hidden)]
    z_lo = [wp.zeros(i_shape, dtype=wp.float32) for _ in range(num_hidden)]
    z_hi = [wp.zeros(i_shape, dtype=wp.float32) for _ in range(num_hidden)]
    s_real = wp.zeros(r_shape, dtype=wp.float32)
    s_lo = wp.zeros(i_shape, dtype=wp.float32)
    s_hi = wp.zeros(i_shape, dtype=wp.float32)
    tr_lo_wp = wp.array(tr_lo.astype(np.float32), dtype=wp.float32)
    tr_hi_wp = wp.array(tr_hi.astype(np.float32), dtype=wp.float32)
    return Buffers(z_real, z_lo, z_hi, s_real, s_lo, s_hi, tr_lo_wp, tr_hi_wp)


# ─── Public entry ────────────────────────────────────────────────────

def fused_taylor_bounds_tinynn(
    w: TinyNNWeights,
    x0,
    trust_region: Interval,
    batch_size: int,
    depth: int,
    buffers: Buffers | None = None,
    activation: str = "swish",
    eps_widening_bits: int = 5,
) -> MixedIntervalPolynomial:
    """Full D-layer MLP Taylor bounds using TinyNN Dense + existing compose.

    Args:
        w: TinyNNWeights from ``prepare_weights_tinynn(params, depth)``.
        x0: (batch_size, 3) input points.
        trust_region: Interval with (3,) lower/upper.
        batch_size: samples per forward pass.
        depth: MLP depth (number of Dense layers).
        buffers: optional pre-allocated ``Buffers``.
        activation: FUNCTION_NAME_MAP key (default "swish").
        eps_widening_bits: TinyNN widening = d_hidden × 2^-bits. Default 11.

    Returns:
        MixedIntervalPolynomial with shape (num_real, B, d_out) / (num_intv, B, d_out).
    """
    assert depth >= 2, "depth must be at least 2 (input + output)"

    x0_np = np.asarray(x0, dtype=np.float32)
    tr_lo_np = np.asarray(trust_region.lower, dtype=np.float32)
    tr_hi_np = np.asarray(trust_region.upper, dtype=np.float32)

    # ── Layer 1: JAX Dense (3 → 32), then Warp Group-A compose ──
    x_id = _identity_enclosure_real_coeffs(x0_np, batch_size, DIM)
    y1_real_j = jnp.einsum("kbi,ji->kbj", jnp.asarray(x_id), w.W1_j)
    y1_real_j = y1_real_j.at[0].add(w.b1_j[None, :])
    jax.block_until_ready(y1_real_j)

    if buffers is None:
        buffers = _alloc_buffers(batch_size, depth, tr_lo_np, tr_hi_np)

    y1_real_wp = wp.from_dlpack(y1_real_j)
    z0_real, z0_lo, z0_hi = buffers.z_real[0], buffers.z_lo[0], buffers.z_hi[0]

    compose_A = _cached_compose_group_a(batch_size, D_HIDDEN, activation)
    wp.launch(
        compose_A,
        dim=batch_size * D_HIDDEN,
        inputs=[buffers.tr_lo, buffers.tr_hi, y1_real_wp,
                z0_real, z0_lo, z0_hi],
    )

    # ── Middle hidden layers (2..D-1): TinyNN(depth=1) Dense + Group-B compose ──
    num_middle = depth - 2  # number of 32→32 hidden layers
    tinynn_kernel = _cached_tinynn_dense(eps_widening_bits)
    compose_B = _cached_compose_group_b(batch_size, D_HIDDEN, activation)
    launch_dim = padded_launch_size(batch_size)

    for i in range(num_middle):
        src_real = buffers.z_real[i]
        src_lo = buffers.z_lo[i]
        src_hi = buffers.z_hi[i]
        dst_real = buffers.z_real[i + 1]
        dst_lo = buffers.z_lo[i + 1]
        dst_hi = buffers.z_hi[i + 1]
        wp.launch(
            tinynn_kernel,
            dim=[launch_dim],
            inputs=[
                w.Wh_list[i], w.absWh_list[i], w.bh_list[i],
                src_real, src_lo, src_hi,
                buffers.s_real, buffers.s_lo, buffers.s_hi,  # unused at depth=1
                dst_real, dst_lo, dst_hi,
                batch_size,
            ],
            block_dim=BLOCK_DIM,
        )
        wp.launch(
            compose_B,
            dim=batch_size * D_HIDDEN,
            inputs=[buffers.tr_lo, buffers.tr_hi, dst_real, dst_lo, dst_hi],
        )

    # ── Output layer: JAX Dense (32 → d_out), no compose ──
    last_real = buffers.z_real[num_middle]
    last_lo = buffers.z_lo[num_middle]
    last_hi = buffers.z_hi[num_middle]
    r_j = jax.dlpack.from_dlpack(last_real)
    lo_j = jax.dlpack.from_dlpack(last_lo)
    hi_j = jax.dlpack.from_dlpack(last_hi)
    y_real, y_lo, y_hi = _output_affine(r_j, lo_j, hi_j, w.Wlast_j, w.absWlast_j, w.blast_j)
    jax.block_until_ready((y_real, y_lo, y_hi))

    return MixedIntervalPolynomial(
        real_coeffs=y_real,
        interval_coeffs=Interval(lower=y_lo, upper=y_hi),
    )
