"""K_B: affine + arg_range + primitive enclosure + compose, all fused.

This is the hot-path kernel for degree-2 hidden-to-hidden layers of a swish
MLP with max_degree=2 Taylor bounds.

Per thread (one output feature for one batch element):
    1. Affine accumulation in (center, half-width) form (branchless).
    2. Convert back to (lo, hi).
    3. Reduce the accumulator over the trust region to an Interval
       `[arg_lo, arg_hi]` via the degree-2 formula.
    4. Compute the primitive swish enclosure at `x0 = acc_real[0]` over
       `[arg_lo, arg_hi]`.
    5. Compose outer × accumulator using the multinomial expansion
       (lifted verbatim from ``fused_elementwise_compose_degree2.py``).
    6. Write the resulting degree-2 enclosure.

Parallelism: 2D launch ``(batch_size, d_out)``. One thread per (b, j).
"""

from typing import Tuple

import jax.numpy as jnp
import warp as wp

from jnp_bounds.elementwise_functions import FUNCTION_NAME_MAP
from jnp_bounds.utils.degree_reduction import degree_reduction_cache
from jnp_bounds.utils.dim_degree_coefficients import (
    dim_degree_to_coeff_len_cache,
    dim_degree_to_exponents_cache,
)
from jnp_bounds.utils.integer_power import integer_power_helper_cache
from jnp_bounds.warp_kernels.interval_arithmetic import IntervalArithmetic
from jnp_bounds.warp_kernels.utils.task_metadata import build_grouped_tasks
from jnp_bounds.warp_kernels.utils.types import dtype_to_vec2_map


def build_fused_affine_compose_degree2(
    batch_size: int,
    d_in: int,
    d_out: int,
    jnp_dtype,
    dim: int,
    function_index: int,
    return_jax_ffi_flag: bool = True,
    **kwargs,
):
    """Build and return the fused affine+compose degree-2 kernel."""
    wp_dtype = wp.dtype_from_jax(jnp_dtype)
    interval_t = dtype_to_vec2_map[wp_dtype]

    num_real = dim_degree_to_coeff_len_cache[(dim, 1)]
    num_total = dim_degree_to_coeff_len_cache[(dim, 2)]
    num_intv = num_total - num_real

    # --- Metadata for composition (copied from existing fused kernel) ---
    k_vec_all, _, inv_idx, mc_all = integer_power_helper_cache.static[(dim, 2, 2)]
    _, factored_rules = degree_reduction_cache.static[(dim, 4, 2)]

    is_integer_target = jnp.issubdtype(jnp_dtype, jnp.integer)
    py_cast = int if is_integer_target else float

    (task_target_indices, task_tr_exponents_flat, task_multinomial_coeffs,
     task_inner_exponents_flat, task_start_offsets,
     ) = build_grouped_tasks(k_vec_all, inv_idx, mc_all, factored_rules,
                             num_real, num_total, dim, py_cast)

    NUM_TASKS = len(task_target_indices)
    INNER_COEFF_LEN_MINUS_1 = num_total - 1

    # Static constants baked into the kernel at build time.
    D_IN = d_in
    NUM_REAL = num_real
    NUM_INTV = num_intv
    HALF = wp_dtype(0.5)

    # Register types
    real_vec_t = wp.types.vector(length=num_real, dtype=wp_dtype)
    # Interval register: 2*num_intv, alternating [lo_0, hi_0, lo_1, hi_1, ...]
    intv_vec_t = wp.types.vector(length=num_intv * 2, dtype=wp_dtype)
    # Separate single-slot vectors for (c, hw) accumulators
    c_vec_t = wp.types.vector(length=num_intv, dtype=wp_dtype)
    hw_vec_t = wp.types.vector(length=num_intv, dtype=wp_dtype)
    tr_vector_t = wp.types.vector(length=2 * dim, dtype=wp_dtype)

    ia = IntervalArithmetic(wp_dtype)
    interval_mul_si = ia.mul_si
    interval_mul_ii = ia.mul_ii
    interval_square_i = ia.square_i

    exponents_raw = dim_degree_to_exponents_cache.static[(dim, 2)][0]
    deg2_exponents = exponents_raw[num_real:]

    from jnp_bounds.warp_kernels.enclosures.elementwise_enclosures import (
        get_elementwise_enclosures,
    )
    enclosure_registry = get_elementwise_enclosures(wp_dtype, degree=2)
    if function_index not in enclosure_registry:
        raise ValueError(f"Unsupported function index: {function_index}")
    target_fn = enclosure_registry[function_index]

    @wp.func
    def eval_inner_poly_tr(
        tr_bases: tr_vector_t,
        inner_coeffs_real: real_vec_t,
        inner_coeffs_intv: intv_vec_t,
    ) -> wp.vec2:
        acc_l = inner_coeffs_real[0]
        acc_u = inner_coeffs_real[0]
        for d in range(wp.static(dim)):
            c = inner_coeffs_real[wp.static(d + 1)]
            z_l = tr_bases[wp.static(2 * d)]
            z_u = tr_bases[wp.static(2 * d + 1)]
            v1, v2 = c * z_l, c * z_u
            acc_l += wp.min(v1, v2)
            acc_u += wp.max(v1, v2)
        for i in range(wp.static(NUM_INTV)):
            c_l = inner_coeffs_intv[wp.static(2 * i)]
            c_u = inner_coeffs_intv[wp.static(2 * i + 1)]
            c_intv = interval_t(c_l, c_u)
            term_val = interval_t(wp_dtype(1), wp_dtype(1))
            for d in range(wp.static(dim)):
                exp = wp.static(int(deg2_exponents[i][d]))
                if wp.static(exp == 1):
                    z_intv = interval_t(
                        tr_bases[wp.static(2 * d)], tr_bases[wp.static(2 * d + 1)]
                    )
                    term_val = interval_mul_ii(term_val, z_intv)
                elif wp.static(exp == 2):
                    z_intv = interval_t(
                        tr_bases[wp.static(2 * d)], tr_bases[wp.static(2 * d + 1)]
                    )
                    term_val = interval_mul_ii(term_val, interval_square_i(z_intv))
            prod = interval_mul_ii(c_intv, term_val)
            acc_l += prod[0]
            acc_u += prod[1]
        return wp.vec2(acc_l, acc_u)

    @wp.kernel(enable_backward=False)
    def fused_affine_compose(
        # Inputs
        x_real:       wp.array3d(dtype=wp_dtype),  # (num_real, B, d_in)
        x_intv_lower: wp.array3d(dtype=wp_dtype),  # (num_intv, B, d_in)
        x_intv_upper: wp.array3d(dtype=wp_dtype),  # (num_intv, B, d_in)
        W:     wp.array2d(dtype=wp_dtype),         # (d_in, d_out)
        abs_W: wp.array2d(dtype=wp_dtype),         # (d_in, d_out)
        bias:  wp.array1d(dtype=wp_dtype),         # (d_out,)
        tr_lower: wp.array1d(dtype=wp_dtype),      # (dim,)
        tr_upper: wp.array1d(dtype=wp_dtype),      # (dim,)
        # Runtime int parameter — keeps the d_in loop non-unrolled in the
        # generated CUDA so register pressure stays manageable.
        d_in_r: int,
        # Outputs (in-place, allocated by caller)
        out_real:       wp.array3d(dtype=wp_dtype),  # (num_real, B, d_out)
        out_intv_lower: wp.array3d(dtype=wp_dtype),  # (num_intv, B, d_out)
        out_intv_upper: wp.array3d(dtype=wp_dtype),  # (num_intv, B, d_out)
    ):
        b_idx, j = wp.tid()

        # ---- Affine accumulation (branchless via center/half-width) ----
        # NOTE: the outer `i` loop over d_in MUST NOT be unrolled — at
        # d_in=256 with 16 coefficient slots/feature, full unroll creates
        # ~4000 SSA values and blows up to ~1500 virtual registers (verified
        # via ptxas).  Using ``wp.static(D_IN)`` triggers compile-time
        # unroll; plain ``range(D_IN)`` does too.  To force a true runtime
        # loop in the generated CUDA we read d_in from the array shape.
        acc_real = real_vec_t()
        acc_c = c_vec_t()
        acc_hw = hw_vec_t()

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

        acc_real[0] += bias[j]

        # ---- Convert (c, hw) → (lo, hi) for the existing compose logic ----
        inner_coeffs_real = acc_real
        inner_coeffs_intv = intv_vec_t()
        for k in range(wp.static(NUM_INTV)):
            inner_coeffs_intv[wp.static(2 * k)] = acc_c[k] - acc_hw[k]
            inner_coeffs_intv[wp.static(2 * k + 1)] = acc_c[k] + acc_hw[k]

        # ---- arg_range over the trust region ----
        tr_bases = tr_vector_t()
        for d in range(wp.static(dim)):
            tr_bases[wp.static(2 * d)] = tr_lower[wp.static(d)]
            tr_bases[wp.static(2 * d + 1)] = tr_upper[wp.static(d)]

        arg_range_intv = eval_inner_poly_tr(
            tr_bases, inner_coeffs_real, inner_coeffs_intv
        )
        arg_l, arg_u = arg_range_intv[0], arg_range_intv[1]
        x0 = inner_coeffs_real[0]

        # ---- Primitive enclosure of outer function at x0 ----
        enc = target_fn(x0, arg_l, arg_u)
        p0_outer = enc.p0
        p1_outer = enc.p1
        p2_outer = interval_t(enc.p2_l, enc.p2_u)

        # Zero constant term of inner for the multinomial expansion
        # (matches the shift performed in ipoly.compose_polynomials).
        inner_coeffs_real[0] = wp_dtype(0)

        # ---- Compose outer × inner -> degree-2 result ----
        result_real = real_vec_t()
        result_real[0] = p0_outer
        for i in range(wp.static(1), wp.static(NUM_REAL)):
            result_real[wp.static(i)] = p1_outer * inner_coeffs_real[wp.static(i)]

        result_intv = intv_vec_t()
        for i in range(wp.static(NUM_INTV)):
            l = inner_coeffs_intv[wp.static(2 * i)]
            u = inner_coeffs_intv[wp.static(2 * i + 1)]
            v1, v2 = p1_outer * l, p1_outer * u
            result_intv[wp.static(2 * i)] = wp.min(v1, v2)
            result_intv[wp.static(2 * i + 1)] = wp.max(v1, v2)

        # Multinomial expansion of the degree-2 residual.
        for t in range(wp.static(NUM_TASKS)):
            acc_l, acc_u = wp_dtype(0), wp_dtype(0)
            for term_idx in range(
                wp.static(task_start_offsets[t]), wp.static(task_start_offsets[t + 1])
            ):
                mult_coeff = wp_dtype(wp.static(task_multinomial_coeffs[term_idx]))
                prod_enclosure = interval_t(wp_dtype(1), wp_dtype(1))
                for jj in range(wp.static(INNER_COEFF_LEN_MINUS_1)):
                    exp = wp.static(
                        task_inner_exponents_flat[term_idx * INNER_COEFF_LEN_MINUS_1 + jj]
                    )
                    if wp.static(exp > 0):
                        base_idx = wp.static(jj + 1)
                        if wp.static(base_idx < NUM_REAL):
                            val_real = inner_coeffs_real[wp.static(base_idx)]
                            prod_enclosure = interval_mul_si(
                                val_real if wp.static(exp == 1) else val_real * val_real,
                                prod_enclosure,
                            )
                        else:
                            mapped_idx = wp.static(base_idx - NUM_REAL)
                            val_intv = interval_t(
                                inner_coeffs_intv[wp.static(2 * mapped_idx)],
                                inner_coeffs_intv[wp.static(2 * mapped_idx + 1)],
                            )
                            prod_enclosure = interval_mul_ii(
                                prod_enclosure,
                                val_intv if wp.static(exp == 1) else interval_square_i(val_intv),
                            )

                if wp.static(task_multinomial_coeffs[term_idx] >= 0.0):
                    acc_l += prod_enclosure[0] * mult_coeff
                    acc_u += prod_enclosure[1] * mult_coeff
                else:
                    acc_l += prod_enclosure[1] * mult_coeff
                    acc_u += prod_enclosure[0] * mult_coeff

            task_total = interval_t(acc_l, acc_u)
            task_enclosure = interval_mul_ii(p2_outer, task_total)

            for d in range(wp.static(dim)):
                z_exp = wp.static(task_tr_exponents_flat[t * dim + d])
                if wp.static(z_exp == 1):
                    task_enclosure = interval_mul_ii(
                        task_enclosure,
                        interval_t(
                            tr_bases[wp.static(2 * d)],
                            tr_bases[wp.static(2 * d + 1)],
                        ),
                    )
                elif wp.static(z_exp == 2):
                    z_intv = interval_t(
                        tr_bases[wp.static(2 * d)],
                        tr_bases[wp.static(2 * d + 1)],
                    )
                    task_enclosure = interval_mul_ii(
                        task_enclosure, interval_square_i(z_intv)
                    )

            target_idx = wp.static(task_target_indices[t])
            result_intv[wp.static(2 * target_idx)] += task_enclosure[0]
            result_intv[wp.static(2 * target_idx + 1)] += task_enclosure[1]

        # ---- Write output ----
        for k in range(wp.static(NUM_REAL)):
            out_real[k, b_idx, j] = result_real[k]
        for k in range(wp.static(NUM_INTV)):
            out_intv_lower[k, b_idx, j] = result_intv[wp.static(2 * k)]
            out_intv_upper[k, b_idx, j] = result_intv[wp.static(2 * k + 1)]

    if return_jax_ffi_flag:
        from warp.jax_experimental.ffi import jax_kernel
        # The FFI accepts array-valued kernel args; pack d_in as a 1-elem
        # int array so it's passed at launch time as a runtime value (not a
        # compile-time constant that Warp would unroll around).
        return jax_kernel(
            fused_affine_compose,
            launch_dims=(batch_size, d_out),
            vmap_method='broadcast_all',
            num_outputs=3,
            in_out_argnames=['out_real', 'out_intv_lower', 'out_intv_upper'],
        )
    return fused_affine_compose
