"""Orchestration: launch K_A → K_B → K_B → K_C for a 4-layer swish MLP.

Target network architecture (matches ``testing_notebooks/neural_field_test.ipynb``):

    x ∈ R^dim → affine → swish → affine → swish → affine → swish → affine → y

with ``max_degree = 2`` Taylor bounds over a trust region.

Each hidden-to-hidden transition launches one fused Warp kernel; the output
layer uses the affine-only kernel. The precomputed ``|W|`` for each layer is
captured once (constants) and reused across training iterations.

Public entry:

    fused_taylor_bounds_neural_field(params, x0, trust_region, batch_size)

Returns the final ``MixedIntervalPolynomial``.
"""

from functools import lru_cache
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from jnp_bounds.elementwise_functions import FUNCTION_NAME_MAP
from jnp_bounds.interval_arithmetic import Interval
from jnp_bounds.types import MixedIntervalPolynomial
from jnp_bounds.utils.dim_degree_coefficients import (
    dim_degree_to_coeff_len_cache,
    dim_degree_to_exponents_cache,
)

from jnp_bounds.warp_kernels.fused_neural_field.fused_affine_compose_inner_deg1 import (
    build_fused_affine_compose_inner_deg1,
)
from jnp_bounds.warp_kernels.fused_neural_field.fused_affine_compose_degree2 import (
    build_fused_affine_compose_degree2,
)
from jnp_bounds.warp_kernels.fused_neural_field.fused_affine_only_degree2 import (
    build_fused_affine_only_degree2,
)


# ─── kernel caches (keyed on shape/dtype signatures) ──────────────────

@lru_cache(maxsize=None)
def _cached_K_A(batch: int, d_in: int, d_hidden: int, jnp_dtype, dim: int,
                function_name: str):
    return build_fused_affine_compose_inner_deg1(
        batch_size=batch, d_in=d_in, d_out=d_hidden,
        jnp_dtype=jnp_dtype, dim=dim,
        function_index=FUNCTION_NAME_MAP[function_name],
    )


@lru_cache(maxsize=None)
def _cached_K_B(batch: int, d_in: int, d_out: int, jnp_dtype, dim: int,
                function_name: str):
    return build_fused_affine_compose_degree2(
        batch_size=batch, d_in=d_in, d_out=d_out,
        jnp_dtype=jnp_dtype, dim=dim,
        function_index=FUNCTION_NAME_MAP[function_name],
    )


@lru_cache(maxsize=None)
def _cached_K_C(batch: int, d_in: int, d_out: int, jnp_dtype, dim: int):
    return build_fused_affine_only_degree2(
        batch_size=batch, d_in=d_in, d_out=d_out,
        jnp_dtype=jnp_dtype, dim=dim,
    )


# ─── identity polynomial construction ─────────────────────────────────

def _identity_enclosure_real_coeffs(
    x0: jax.Array, batch: int, dim: int, jnp_dtype
) -> jax.Array:
    """Build the degree-1 identity enclosure's real-coeffs tensor.

    Storage layout follows ``MixedIntervalPolynomial`` with grlex ordering:
    row 0 is the constant term (= x0 broadcast to all features); rows 1..dim
    are the reverse-linear identity (row 1 = indicator for δ_dim, ...,
    row dim = indicator for δ_1).

    Shape: ``(num_real=1+dim, batch, d_in=dim)``.
    """
    identity = jnp.asarray(
        dim_degree_to_exponents_cache.static[(dim, 1)][0][1:], jnp_dtype
    )  # shape (dim, dim)
    # x0 shape: (batch, dim).  Broadcast to (1, batch, dim).
    x0_slot = x0[None, :, :]
    # identity → (dim, 1, dim) broadcast to (dim, batch, dim)
    id_slot = jnp.broadcast_to(identity[:, None, :], (dim, batch, dim))
    return jnp.concatenate([x0_slot, id_slot], axis=0)


# ─── public entry ─────────────────────────────────────────────────────

def fused_taylor_bounds_neural_field(
    params: NamedTuple,
    x0: jax.Array,
    trust_region: Interval,
    batch_size: int,
    activation: str = "swish",
    jnp_dtype=jnp.float32,
    dim: int = 3,
) -> MixedIntervalPolynomial:
    """Compute degree-2 Taylor bounds for a 4-layer swish MLP, end-to-end
    in three Warp kernels (K_A → K_B → K_B → K_C).

    Args:
        params:        NamedTuple with fields ``w1, b1, w2, b2, w3, b3, w4, b4``.
        x0:            Input point, shape ``(batch_size, dim)``.
        trust_region:  ``Interval(lower, upper)``, each ``(dim,)``.
        batch_size:    Number of samples to process in a single kernel launch.
        activation:    One of the keys in ``FUNCTION_NAME_MAP`` (default: swish).
        jnp_dtype:     Data type for all kernel arithmetic.
        dim:           Input dimension (defaults to 3 for the neural-field test).

    Returns:
        Final ``MixedIntervalPolynomial`` of shape
        ``(num_real, batch_size, d_out)`` / ``(num_intv, batch_size, d_out)``.
    """
    # Shapes read from params (assumes Flax-style NamedTuple with w/b fields)
    d_hidden = int(params.w2.shape[0])
    d_out = int(params.w4.shape[1])

    # Absolute values of weights for the half-width reduction in K_B/K_C.
    abs_w2 = jnp.abs(params.w2)
    abs_w3 = jnp.abs(params.w3)
    abs_w4 = jnp.abs(params.w4)

    # Build the three kernels (cached)
    K_A = _cached_K_A(batch_size, dim, d_hidden, jnp_dtype, dim, activation)
    K_B = _cached_K_B(batch_size, d_hidden, d_hidden, jnp_dtype, dim, activation)
    K_C = _cached_K_C(batch_size, d_hidden, d_out, jnp_dtype, dim)

    num_real = dim_degree_to_coeff_len_cache[(dim, 1)]
    num_intv = dim_degree_to_coeff_len_cache[(dim, 2)] - num_real

    tr_lower = trust_region.lower.astype(jnp_dtype)
    tr_upper = trust_region.upper.astype(jnp_dtype)

    # Layer 1 (K_A) — input is the identity enclosure
    x_real_id = _identity_enclosure_real_coeffs(
        x0.astype(jnp_dtype), batch_size, dim, jnp_dtype,
    )
    z_r_buf = jnp.zeros((num_real, batch_size, d_hidden), jnp_dtype)
    z_lo_buf = jnp.zeros((num_intv, batch_size, d_hidden), jnp_dtype)
    z_hi_buf = jnp.zeros((num_intv, batch_size, d_hidden), jnp_dtype)

    z_r, z_lo, z_hi = K_A(
        x_real_id, params.w1.astype(jnp_dtype), params.b1.astype(jnp_dtype),
        tr_lower, tr_upper, dim,
        z_r_buf, z_lo_buf, z_hi_buf,
    )

    # Layer 2 (K_B)
    z_r, z_lo, z_hi = K_B(
        z_r, z_lo, z_hi,
        params.w2.astype(jnp_dtype), abs_w2.astype(jnp_dtype), params.b2.astype(jnp_dtype),
        tr_lower, tr_upper, d_hidden,
        z_r_buf, z_lo_buf, z_hi_buf,
    )

    # Layer 3 (K_B)
    z_r, z_lo, z_hi = K_B(
        z_r, z_lo, z_hi,
        params.w3.astype(jnp_dtype), abs_w3.astype(jnp_dtype), params.b3.astype(jnp_dtype),
        tr_lower, tr_upper, d_hidden,
        z_r_buf, z_lo_buf, z_hi_buf,
    )

    # Layer 4 (K_C — affine only, no activation)
    out_r_buf = jnp.zeros((num_real, batch_size, d_out), jnp_dtype)
    out_lo_buf = jnp.zeros((num_intv, batch_size, d_out), jnp_dtype)
    out_hi_buf = jnp.zeros((num_intv, batch_size, d_out), jnp_dtype)
    y_r, y_lo, y_hi = K_C(
        z_r, z_lo, z_hi,
        params.w4.astype(jnp_dtype), abs_w4.astype(jnp_dtype), params.b4.astype(jnp_dtype),
        d_hidden,
        out_r_buf, out_lo_buf, out_hi_buf,
    )

    return MixedIntervalPolynomial(
        real_coeffs=y_r,
        interval_coeffs=Interval(lower=y_lo, upper=y_hi),
    )
