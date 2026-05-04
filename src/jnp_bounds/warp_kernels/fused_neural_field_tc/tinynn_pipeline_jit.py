"""Full Taylor-bound MLP forward inside one @jax.jit.

Uses the dedicated single-layer Dense FFI (tinynn_dense_single.py) for
hidden 32→32 matmul layers, interleaved with the existing Warp compose
FFIs. Input layer (3→32) and output layer (32→1) stay as JAX einsums.
All kernel calls live inside the same jit envelope so XLA dispatches
them at ~6 µs each instead of the ~100 µs cross-runtime cost paid by
the non-jit pipeline.

Public entry: ``fused_taylor_bounds_tinynn_jit(weights, x0, tr,
batch_size, depth)``.

Pipeline structure (depth=D ≥ 3, d_hidden=32, dim=3):
    Layer 1 (3 → 32):     JAX einsum + Group-A compose FFI
    Layers 2..D-1 (32→32): Dense single-layer FFI + Group-B compose FFI
    Layer D (32 → d_out): JAX einsum (no compose)

Launch count at D=9: 17 calls inside one jit envelope.
"""
from functools import lru_cache
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from jnp_bounds.elementwise_functions import FUNCTION_NAME_MAP
from jnp_bounds.interval_arithmetic import Interval
from jnp_bounds.types import MixedIntervalPolynomial
from jnp_bounds.utils.dim_degree_coefficients import (
    dim_degree_to_exponents_cache,
)

from jnp_bounds.warp_kernels.compose_polynomials.fused_elementwise_compose_degree2 import (
    kernel_fused_elementwise_compose_degree2,
)
from jnp_bounds.warp_kernels.compose_polynomials.fused_compose_inner_deg1 import (
    kernel_fused_elementwise_compose_inner_deg1,
)
from jnp_bounds.warp_kernels.fused_neural_field_tc.tinynn_dense_single import (
    build_tinynn_dense_single, D_HIDDEN, NUM_REAL, NUM_INTV,
)
from jnp_bounds.warp_kernels.fused_neural_field_tc._mma_primitives import (
    host_prep_weights, host_prep_weights_jax, default_eps_widening, MMA_KINDS,
)

DIM = 3


# ─── Cached FFI builders (keyed by batch + activation/eps) ───────────

@lru_cache(maxsize=None)
def _ffi_compose_a(batch, fn_name, d_hidden):
    """Build compose-A as FFI with explicit 1D launch_dims=(B*H,).

    The default builder uses launch_dims=(B, H) + vmap_method='broadcast_all',
    which only fully launches under an actual jax.vmap. Without an outer vmap
    (our pipeline is jit'd, not vmapped), 2D launch_dims under-launches
    threads. We rebuild with 1D launch_dims to match what wp.launch does.
    """
    native = kernel_fused_elementwise_compose_inner_deg1(
        data_shape=(batch, d_hidden),
        jnp_dtype=jnp.float32,
        dim=DIM,
        function_index=FUNCTION_NAME_MAP[fn_name],
        outer_degree=2,
        return_jax_ffi_flag=False,
    )
    from warp.jax_experimental.ffi import jax_kernel
    return jax_kernel(
        native,
        launch_dims=(batch * d_hidden,),
        vmap_method='broadcast_all',
        num_outputs=3,
        in_out_argnames=['result_real_io', 'result_intv_l_io', 'result_intv_u_io'],
    )


@lru_cache(maxsize=None)
def _ffi_compose_b(batch, fn_name, d_hidden):
    """Same fix as _ffi_compose_a — explicit 1D launch_dims."""
    native = kernel_fused_elementwise_compose_degree2(
        data_shape=(batch, d_hidden),
        jnp_dtype=jnp.float32,
        dim=DIM,
        function_index=FUNCTION_NAME_MAP[fn_name],
        return_jax_ffi_flag=False,
    )
    from warp.jax_experimental.ffi import jax_kernel
    return jax_kernel(
        native,
        launch_dims=(batch * d_hidden,),
        vmap_method='broadcast_all',
        num_outputs=3,
        in_out_argnames=['inner_real_coeffs_io', 'inner_intv_lower_io', 'inner_intv_upper_io'],
    )


@lru_cache(maxsize=None)
def _ffi_dense(batch, eps_widening_bits, matmul_kind, d_hidden,
               absW_in_smem, W_in_smem):
    if eps_widening_bits is None:
        eps = default_eps_widening(matmul_kind, d_hidden)
    else:
        eps = float(d_hidden * 2 ** -eps_widening_bits)
    return build_tinynn_dense_single(
        batch_size=batch, eps_widening=eps, return_jax_ffi_flag=True,
        matmul_kind=matmul_kind, d_hidden=d_hidden,
        absW_in_smem=absW_in_smem, W_in_smem=W_in_smem,
    )


# ─── Identity enclosure (input row 0 = x0, rows 1..dim = identity) ───

def _identity_enclosure_real_coeffs(x0, batch, dim):
    identity = np.asarray(
        dim_degree_to_exponents_cache.static[(dim, 1)][0][1:], np.float32
    )
    x0_slot = x0[None, :, :]
    id_slot = np.broadcast_to(identity[:, None, :], (dim, batch, dim))
    return np.concatenate([x0_slot, id_slot], axis=0)


def _identity_enclosure_real_coeffs_jax(x0, batch, dim):
    """JAX-traceable variant of ``_identity_enclosure_real_coeffs``."""
    identity = jnp.asarray(
        dim_degree_to_exponents_cache.static[(dim, 1)][0][1:], jnp.float32)
    x0_slot = x0[None, :, :]
    id_slot = jnp.broadcast_to(identity[:, None, :], (dim, batch, dim))
    return jnp.concatenate([x0_slot, id_slot], axis=0)


# ─── Weight prep (all JAX arrays) ───────────────────────────────────

class TinyNNJitWeights(NamedTuple):
    W1_j: Any         # (32, 3) fp32
    b1_j: Any         # (32,) fp32
    Wh_j: tuple       # tuple of (32, 32) fp16 jnp arrays, length D-2
    absWh_j: tuple
    bh_j: tuple       # tuple of (32,) fp32
    Wlast_j: Any      # (32, d_out)
    absWlast_j: Any
    blast_j: Any


def prepare_weights_tinynn_jit(
    params, depth: int, matmul_kind: str = "bf16x9_ozaki",
    d_hidden: int = D_HIDDEN,
) -> TinyNNJitWeights:
    if matmul_kind not in MMA_KINDS:
        raise ValueError(f"matmul_kind={matmul_kind!r} not in {MMA_KINDS}")
    if hasattr(params, "weights"):
        Ws, bs = params.weights, params.biases
    else:
        Ws, bs = params
    assert len(Ws) == depth, f"expected {depth} weight matrices, got {len(Ws)}"
    # Validate that hidden weights match d_hidden (auto-detect callers
    # already pass the right value; this catches mismatched explicit
    # passes early).
    for i in range(1, depth - 1):
        Wi_shape = np.asarray(Ws[i]).shape
        if sorted(Wi_shape) != [d_hidden, d_hidden]:
            raise ValueError(
                f"hidden layer {i} weight shape {Wi_shape} does not match "
                f"d_hidden={d_hidden}"
            )

    # Layer 1 (3 → 32)
    W1 = np.asarray(Ws[0], dtype=np.float32)
    b1 = np.asarray(bs[0], dtype=np.float32).reshape(-1)
    W1_j = jnp.asarray(W1.T if W1.shape[0] == DIM else W1)
    b1_j = jnp.asarray(b1)

    # Middle hidden layers (32 → 32) — per-kind storage prep.
    Wh_list, absWh_list, bh_list = [], [], []
    for i in range(1, depth - 1):
        Wi = np.asarray(Ws[i], dtype=np.float32)
        # Kernel contract: W is (d_out, d_in) = (32, 32). Flax-style is
        # (d_in, d_out) → transpose.
        Wi_T = Wi.T  # (d_out=32, d_in=32)
        prepped = host_prep_weights(matmul_kind, Wi_T)
        Wh_list.append(jnp.asarray(prepped["W"], dtype=jnp.float16))
        absWh_list.append(jnp.asarray(prepped["absW"], dtype=jnp.float16))
        bh_list.append(jnp.asarray(np.asarray(bs[i], dtype=np.float32).reshape(-1)))

    # Output layer (d_hidden → d_out)
    Wlast = np.asarray(Ws[-1], dtype=np.float32)
    blast = np.asarray(bs[-1], dtype=np.float32).reshape(-1)
    Wlast_j = jnp.asarray(Wlast if Wlast.shape[0] == d_hidden else Wlast.T)
    absWlast_j = jnp.abs(Wlast_j)
    blast_j = jnp.asarray(blast)

    return TinyNNJitWeights(
        W1_j=W1_j, b1_j=b1_j,
        Wh_j=tuple(Wh_list), absWh_j=tuple(absWh_list), bh_j=tuple(bh_list),
        Wlast_j=Wlast_j, absWlast_j=absWlast_j, blast_j=blast_j,
    )


def prepare_weights_tinynn_jit_traceable(
    params, depth: int, matmul_kind: str = "bf16x9_ozaki",
    d_hidden: int = D_HIDDEN,
) -> TinyNNJitWeights:
    """JAX-traceable equivalent of ``prepare_weights_tinynn_jit``.

    Inputs are jnp arrays (or arrays castable to jnp). All ops are
    traceable, so this can sit inside a ``jax.jit`` envelope alongside
    the rest of the TinyNN forward — runtime params lifted to bound_fn
    arguments do not pay any host-side prep cost per call.

    Bit-equivalent to the host path on the bf16x9_ozaki packing (same
    RTZ truncation pattern via uint32 bitcast).
    """
    if matmul_kind not in MMA_KINDS:
        raise ValueError(f"matmul_kind={matmul_kind!r} not in {MMA_KINDS}")
    if hasattr(params, "weights"):
        Ws, bs = params.weights, params.biases
    else:
        Ws, bs = params

    # Layer 1 (3 → d_hidden). Transpose-on-the-fly, no host code.
    W1 = jnp.asarray(Ws[0]).astype(jnp.float32)
    b1 = jnp.asarray(bs[0]).astype(jnp.float32).reshape(-1)
    W1_j = W1.T if W1.shape[0] == DIM else W1
    b1_j = b1

    # Middle hidden layers (d_hidden → d_hidden) — per-kind storage prep.
    Wh_list, absWh_list, bh_list = [], [], []
    for i in range(1, depth - 1):
        Wi = jnp.asarray(Ws[i]).astype(jnp.float32)
        # Kernel contract: W is (d_out, d_in) = (d_hidden, d_hidden). Flax
        # layout is (d_in, d_out) → transpose.
        Wi_T = Wi.T
        prepped = host_prep_weights_jax(matmul_kind, Wi_T)
        Wh_list.append(prepped["W"])
        absWh_list.append(prepped["absW"])
        bh_list.append(jnp.asarray(bs[i]).astype(jnp.float32).reshape(-1))

    # Output layer (d_hidden → d_out)
    Wlast = jnp.asarray(Ws[-1]).astype(jnp.float32)
    blast = jnp.asarray(bs[-1]).astype(jnp.float32).reshape(-1)
    Wlast_j = Wlast if Wlast.shape[0] == d_hidden else Wlast.T
    absWlast_j = jnp.abs(Wlast_j)
    blast_j = blast

    return TinyNNJitWeights(
        W1_j=W1_j, b1_j=b1_j,
        Wh_j=tuple(Wh_list), absWh_j=tuple(absWh_list), bh_j=tuple(bh_list),
        Wlast_j=Wlast_j, absWlast_j=absWlast_j, blast_j=blast_j,
    )


# ─── Cached jit'd forward function ─────────────────────────────────

@lru_cache(maxsize=None)
def _build_jit_forward(depth: int, batch: int, eps_widening_bits,
                       activation: str = "swish",
                       matmul_kind: str = "bf16x9_ozaki",
                       d_hidden: int = D_HIDDEN,
                       absW_in_smem: bool = True,
                       W_in_smem: bool = True):
    compose_a = _ffi_compose_a(batch, activation, d_hidden)
    compose_b = _ffi_compose_b(batch, activation, d_hidden)
    dense = _ffi_dense(
        batch, eps_widening_bits, matmul_kind, d_hidden, absW_in_smem, W_in_smem,
    )
    num_middle = depth - 2

    @jax.jit
    def forward(x_id, tr_lo, tr_hi,
                W1_j, b1_j,
                Wh_j, absWh_j, bh_j,
                Wlast_j, absWlast_j, blast_j):
        # Layer 1: JAX affine (3 → d_hidden)
        y1_real = jnp.einsum("kbi,ji->kbj", x_id, W1_j)
        y1_real = y1_real.at[0].add(b1_j[None, :])

        # Group-A compose: in_out aliased, requires output buffers
        out_r_in = jnp.zeros((NUM_REAL, batch, d_hidden), jnp.float32)
        out_l_in = jnp.zeros((NUM_INTV, batch, d_hidden), jnp.float32)
        out_h_in = jnp.zeros((NUM_INTV, batch, d_hidden), jnp.float32)
        z_r, z_l, z_h = compose_a(tr_lo, tr_hi, y1_real,
                                   out_r_in, out_l_in, out_h_in)

        # Middle hidden layers: Dense FFI (in-place via aliasing) + compose
        for i in range(num_middle):
            z_r, z_l, z_h = dense(Wh_j[i], absWh_j[i], bh_j[i], z_r, z_l, z_h)
            z_r, z_l, z_h = compose_b(tr_lo, tr_hi, z_r, z_l, z_h)

        # Output layer: JAX affine (d_hidden → d_out)
        y_real = jnp.einsum("kbi,ij->kbj", z_r, Wlast_j)
        y_real = y_real.at[0].add(blast_j[None, :])
        c = (z_l + z_h) * 0.5
        hw = (z_h - z_l) * 0.5
        new_c = jnp.einsum("kbi,ij->kbj", c, Wlast_j)
        new_hw = jnp.einsum("kbi,ij->kbj", hw, absWlast_j)
        return y_real, new_c - new_hw, new_c + new_hw

    return forward


# ─── Public entry ──────────────────────────────────────────────────

def fused_taylor_bounds_tinynn_jit(
    w: TinyNNJitWeights,
    x0,
    trust_region: Interval,
    batch_size: int,
    depth: int,
    activation: str = "swish",
    eps_widening_bits=None,
    matmul_kind: str = "bf16x9_ozaki",
    d_hidden: int = D_HIDDEN,
    absW_in_smem: bool = True,
    W_in_smem: bool = True,
) -> MixedIntervalPolynomial:
    """Full D-layer Taylor-bound MLP forward inside one @jax.jit.

    Args:
        w: prepared weights from ``prepare_weights_tinynn_jit``. Must be
            prepped with the same ``matmul_kind`` used here.
        x0: (batch_size, 3) input points.
        trust_region: Interval over (3,).
        batch_size: samples per call.
        depth: number of Dense layers (≥ 3).
        eps_widening_bits: γ_k = D_HIDDEN × 2^(-bits). ``None`` (default)
            picks the per-kind default — ~2^-12 for bf16x9_ozaki,
            γ=1.0 for fp16_tc.  Pass an int to override, e.g. 5 for
            fp16_tc's classic γ=1.0 widening.
        matmul_kind: "bf16x9_ozaki" (default — FP32-equivalent accuracy
            via 3-component bf16 splits) or "fp16_tc" (faster but uses
            γ=1.0 widening, bounds ~1700× looser at d_hidden=32).
    """
    assert depth >= 3
    # Auto-fallback for d_hidden=128 bf16x9: forced (both flags False) to
    # fit the Blackwell static smem cap. Callers can still pass them
    # explicitly to override (e.g. for benchmarking the smem variants).
    if matmul_kind == "bf16x9_ozaki" and d_hidden == 128:
        absW_in_smem = False
        W_in_smem = False
    x0_np = np.asarray(x0, dtype=np.float32)
    x_id = jnp.asarray(_identity_enclosure_real_coeffs(x0_np, batch_size, DIM))
    tr_lo = jnp.asarray(np.asarray(trust_region.lower, dtype=np.float32))
    tr_hi = jnp.asarray(np.asarray(trust_region.upper, dtype=np.float32))

    forward = _build_jit_forward(
        depth, batch_size, eps_widening_bits, activation, matmul_kind, d_hidden,
        absW_in_smem, W_in_smem,
    )
    y_real, y_lo, y_hi = forward(
        x_id, tr_lo, tr_hi,
        w.W1_j, w.b1_j,
        w.Wh_j, w.absWh_j, w.bh_j,
        w.Wlast_j, w.absWlast_j, w.blast_j,
    )
    return MixedIntervalPolynomial(
        real_coeffs=y_real,
        interval_coeffs=Interval(lower=y_lo, upper=y_hi),
    )


def fused_taylor_bounds_tinynn_jit_runtime_params(
    params,
    x0,
    trust_region: Interval,
    batch_size: int,
    depth: int,
    activation: str = "swish",
    eps_widening_bits=None,
    matmul_kind: str = "bf16x9_ozaki",
    d_hidden: int = D_HIDDEN,
    absW_in_smem: bool = True,
    W_in_smem: bool = True,
) -> MixedIntervalPolynomial:
    """Fully-traceable variant of ``fused_taylor_bounds_tinynn_jit``.

    Accepts raw ``params`` (rather than pre-prepped weights) and runs
    the per-kind weight packing inside the same jit envelope as the
    forward — so swapping ``params`` does not retrigger any host-side
    prep or XLA recompile. Wrap this in ``jax.jit`` for zero per-call
    Python overhead after the first compile.
    """
    assert depth >= 3
    if matmul_kind == "bf16x9_ozaki" and d_hidden == 128:
        absW_in_smem = False
        W_in_smem = False

    w = prepare_weights_tinynn_jit_traceable(
        params, depth, matmul_kind=matmul_kind, d_hidden=d_hidden)

    x_id = _identity_enclosure_real_coeffs_jax(x0.astype(jnp.float32),
                                               batch_size, DIM)
    tr_lo = trust_region.lower.astype(jnp.float32)
    tr_hi = trust_region.upper.astype(jnp.float32)

    forward = _build_jit_forward(
        depth, batch_size, eps_widening_bits, activation, matmul_kind, d_hidden,
        absW_in_smem, W_in_smem,
    )
    y_real, y_lo, y_hi = forward(
        x_id, tr_lo, tr_hi,
        w.W1_j, w.b1_j,
        w.Wh_j, w.absWh_j, w.bh_j,
        w.Wlast_j, w.absWlast_j, w.blast_j,
    )
    return MixedIntervalPolynomial(
        real_coeffs=y_real,
        interval_coeffs=Interval(lower=y_lo, upper=y_hi),
    )
