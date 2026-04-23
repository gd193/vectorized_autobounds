"""K_C: fused affine kernel for the output layer (no activation).

Takes a degree-2 Taylor enclosure at `(num_real=4, B, d_in)` /
`(num_intv=6, B, d_in)` (interval lo/hi), a weight matrix `(d_in, d_out)`,
its precomputed `|W|`, and a bias `(d_out,)`. Writes the affine image as a
degree-2 enclosure at `(*, B, d_out)`.

Center/half-width representation makes the interval affine branchless:

    Σ_i w_i · (c_i, hw_i) = (Σ_i w_i · c_i,  Σ_i |w_i| · hw_i)

The input storage is (lo, hi). Convert on read, accumulate in (c, hw), and
convert back to (lo, hi) before writing the output.

Parallelism: 2D launch, one thread per (batch, output feature).
"""

from typing import Tuple

import jax.numpy as jnp
import warp as wp

from jnp_bounds.utils.dim_degree_coefficients import (
    dim_degree_to_coeff_len_cache,
)
from jnp_bounds.warp_kernels.utils.misc import ndim_array_from_shape_dtype


def build_fused_affine_only_degree2(
    batch_size: int,
    d_in: int,
    d_out: int,
    jnp_dtype,
    dim: int,
    return_jax_ffi_flag: bool = True,
    **kwargs,
):
    """Build and return the fused affine-only kernel.

    Args:
        batch_size: B (number of samples processed per launch).
        d_in:  input feature dimension.
        d_out: output feature dimension.
        jnp_dtype: JAX dtype (typically ``jnp.float32``).
        dim: trust-region dimension (3 for the neural-field test).
        return_jax_ffi_flag: wrap as jax_kernel for use under jax.jit/vmap.
    """
    wp_dtype = wp.dtype_from_jax(jnp_dtype)

    num_real = dim_degree_to_coeff_len_cache[(dim, 1)]
    num_total = dim_degree_to_coeff_len_cache[(dim, 2)]
    num_intv = num_total - num_real  # 6 at dim=3

    # Static constants baked into the kernel at build time.
    D_IN = d_in
    D_OUT = d_out
    NUM_REAL = num_real
    NUM_INTV = num_intv
    HALF = wp_dtype(0.5)

    # Pre-define register types for in-kernel accumulators.
    real_vec_t = wp.types.vector(length=num_real, dtype=wp_dtype)
    intv_vec_t = wp.types.vector(length=num_intv, dtype=wp_dtype)

    @wp.kernel(enable_backward=False)
    def fused_affine_only(
        # Inputs
        x_real:       wp.array3d(dtype=wp_dtype),  # (num_real, B, d_in)
        x_intv_lower: wp.array3d(dtype=wp_dtype),  # (num_intv, B, d_in)
        x_intv_upper: wp.array3d(dtype=wp_dtype),  # (num_intv, B, d_in)
        W:     wp.array2d(dtype=wp_dtype),         # (d_in, d_out)
        abs_W: wp.array2d(dtype=wp_dtype),         # (d_in, d_out)
        bias:  wp.array1d(dtype=wp_dtype),         # (d_out,)
        d_in_r: int,
        # Outputs (in-place, returned via FFI)
        out_real:       wp.array3d(dtype=wp_dtype),  # (num_real, B, d_out)
        out_intv_lower: wp.array3d(dtype=wp_dtype),  # (num_intv, B, d_out)
        out_intv_upper: wp.array3d(dtype=wp_dtype),  # (num_intv, B, d_out)
    ):
        b_idx, j = wp.tid()

        # Real-coeff accumulators
        acc_real = real_vec_t()

        # Interval accumulators in (center, half-width) form
        acc_c = intv_vec_t()
        acc_hw = intv_vec_t()

        # See the note in fused_affine_compose_degree2.py: the outer loop
        # must be runtime (not unrolled) to keep register pressure manageable.
        for i in range(d_in_r):
            w_ij = W[i, j]
            aw_ij = abs_W[i, j]

            for k in range(wp.static(NUM_REAL)):
                acc_real[k] += w_ij * x_real[k, b_idx, i]

            for k in range(wp.static(NUM_INTV)):
                lo = x_intv_lower[k, b_idx, i]
                hi = x_intv_upper[k, b_idx, i]
                c = (lo + hi) * HALF
                hw = (hi - lo) * HALF
                acc_c[k] += w_ij * c
                acc_hw[k] += aw_ij * hw

        # Bias on constant term only
        acc_real[0] += bias[j]

        # Write real coeffs
        for k in range(wp.static(NUM_REAL)):
            out_real[k, b_idx, j] = acc_real[k]

        # Convert (c, hw) back to (lo, hi) and write
        for k in range(wp.static(NUM_INTV)):
            out_intv_lower[k, b_idx, j] = acc_c[k] - acc_hw[k]
            out_intv_upper[k, b_idx, j] = acc_c[k] + acc_hw[k]

    if return_jax_ffi_flag:
        from warp.jax_experimental.ffi import jax_kernel
        return jax_kernel(
            fused_affine_only,
            launch_dims=(batch_size, d_out),
            vmap_method='broadcast_all',
            num_outputs=3,
            in_out_argnames=['out_real', 'out_intv_lower', 'out_intv_upper'],
        )
    return fused_affine_only
