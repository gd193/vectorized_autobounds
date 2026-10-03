"""
Fused elementwise enclosure + degree-3 composition using Warp.

Group B N=3 fused: compute deg-3 Taylor enclosure and compose with deg-3
inner polynomial in a single kernel launch.

Inner polynomial: deg 0-2 real, deg 3 interval.
Enclosure: p0, p1, p2, [p3_l, p3_u] (CubicEnclosure struct)
Result = p0 + p1*inner + p2*inner^2 + [p3]*inner^3, reduced to degree 3.
"""

import numpy as np
import warp as wp

from jnp_bounds.utils.degree_reduction import degree_reduction_cache
from jnp_bounds.utils.dim_degree_coefficients import (
    dim_degree_to_coeff_len_cache,
    dim_degree_to_exponents_cache,
)
from jnp_bounds.utils.integer_power import integer_power_helper_cache
from jnp_bounds.warp_kernels.interval_arithmetic import IntervalArithmetic
from jnp_bounds.warp_kernels.utils.coeff_io import create_mixed_coeff_io
from jnp_bounds.warp_kernels.utils.misc import ndim_array_from_shape_dtype, wrap_ffi
from jnp_bounds.warp_kernels.utils.task_metadata import (
    build_grouped_tasks,
    compute_monomial_metadata,
)
from jnp_bounds.warp_kernels.utils.types import dtype_to_vec2_map


def kernel_fused_elementwise_compose_degree3(
    data_shape: tuple[int, ...],
    jnp_dtype,
    dim: int,
    function_index: int,
    return_jax_ffi_flag: bool = True,
    debug_kernel_flag: bool = False,
    compute_dtype=None,
    enclosure_factory=None,
    **kwargs,
):
    if compute_dtype is None:
        compute_dtype = jnp_dtype
    storage_wp_dtype = wp.dtype_from_jax(jnp_dtype)
    compute_wp_dtype = wp.dtype_from_jax(compute_dtype)
    batch_ndim = len(data_shape)
    ndim_jaxarrays = batch_ndim + 1
    wp_ndarray_t = ndim_array_from_shape_dtype(ndim_jaxarrays, storage_wp_dtype)
    interval_t = dtype_to_vec2_map[compute_wp_dtype]

    num_real_inner = dim_degree_to_coeff_len_cache[(dim, 2)]
    num_total_inner = dim_degree_to_coeff_len_cache[(dim, 3)]
    num_intv_inner = num_total_inner - num_real_inner

    is_integer_target = np.issubdtype(np.dtype(jnp_dtype), np.integer)
    py_cast = int if is_integer_target else float

    # =====================================================================
    # Step 2a metadata: p2 * (linear inner)^2 -> degree-2 result_real
    # =====================================================================
    deg1_count = dim_degree_to_coeff_len_cache[(dim, 1)]
    deg2_start = deg1_count
    num_deg2 = num_real_inner - deg2_start

    _, all_mcs, all_exps = compute_monomial_metadata(dim, 3)
    deg2_exps = all_exps[deg2_start : deg2_start + num_deg2]
    deg2_mcs = all_mcs[deg2_start : deg2_start + num_deg2]

    # =====================================================================
    # Step 2b metadata: p2 * inner^2 degree 3+ -> grouped tasks
    # =====================================================================
    k_vec_p2, _, inv_idx_p2, mc_p2 = integer_power_helper_cache.static[(dim, 3, 2)]
    _, factored_p2 = degree_reduction_cache.static[(dim, 6, 3)]

    (p2_targets, p2_tr_flat, p2_mcs, p2_k_flat, p2_starts) = build_grouped_tasks(
        k_vec_p2, inv_idx_p2, mc_p2, factored_p2, num_real_inner, num_total_inner, dim, py_cast
    )
    NUM_P2_TASKS = len(p2_targets)
    INNER_LEN_M1 = num_total_inner - 1

    # =====================================================================
    # Step 3 metadata: [p3] * inner^3 degree 3+ -> grouped tasks
    # =====================================================================
    k_vec_p3, _, inv_idx_p3, mc_p3 = integer_power_helper_cache.static[(dim, 3, 3)]
    _, factored_p3 = degree_reduction_cache.static[(dim, 9, 3)]

    (p3_targets, p3_tr_flat, p3_mcs, p3_k_flat, p3_starts) = build_grouped_tasks(
        k_vec_p3, inv_idx_p3, mc_p3, factored_p3, num_real_inner, num_total_inner, dim, py_cast
    )
    NUM_P3_TASKS = len(p3_targets)

    # =====================================================================
    # IO + Register types
    # =====================================================================
    inner_io = create_mixed_coeff_io(
        ndim_jaxarrays,
        num_real_inner,
        num_intv_inner,
        storage_wp_dtype,
        data_shape,
        compute_dtype=compute_wp_dtype,
    )

    read_real, read_intv_l, read_intv_u = (
        inner_io.read_real,
        inner_io.read_intv_l,
        inner_io.read_intv_u,
    )
    write_real, write_intv_l, write_intv_u = (
        inner_io.write_real,
        inner_io.write_intv_l,
        inner_io.write_intv_u,
    )

    tr_vector_t = wp.types.vector(length=2 * dim, dtype=compute_wp_dtype)
    inner_real_t, inner_intv_t = inner_io.real_t, inner_io.intv_t
    result_real_t, result_intv_t = inner_io.real_t, inner_io.intv_t

    ia = IntervalArithmetic(compute_wp_dtype)
    interval_mul_si = ia.mul_si
    interval_mul_ii = ia.mul_ii
    interval_square_i = ia.square_i

    # Exponent metadata for arg_range evaluation
    exps_out = dim_degree_to_exponents_cache.static[(dim, 3)][0]
    deg3_exponents = exps_out[num_real_inner:]

    if enclosure_factory is None:
        from jnp_bounds.warp_kernels.enclosures.elementwise_enclosures import (
            get_elementwise_enclosures,
        )

        enclosure_registry = get_elementwise_enclosures(compute_wp_dtype, degree=3)

        if function_index not in enclosure_registry:
            raise ValueError(f"Unsupported function index: {function_index}")
        target_fn = enclosure_registry[function_index]
    else:
        target_fn = enclosure_factory(compute_wp_dtype, 3)

    @wp.func
    def eval_inner_poly_tr(
        tr_bases: tr_vector_t,
        inner_real: inner_real_t,
        inner_intv: inner_intv_t,
    ) -> interval_t:
        """Evaluate inner polynomial range over trust region."""
        acc_l = inner_real[0]
        acc_u = inner_real[0]

        # Degree-1 real coefficients
        for d in range(wp.static(dim)):
            c = inner_real[wp.static(d + 1)]
            z_l = tr_bases[wp.static(2 * d)]
            z_u = tr_bases[wp.static(2 * d + 1)]
            v1, v2 = c * z_l, c * z_u
            acc_l += wp.min(v1, v2)
            acc_u += wp.max(v1, v2)

        # Degree-2 real coefficients
        for i in range(wp.static(deg2_start), wp.static(num_real_inner)):
            c = inner_real[wp.static(i)]
            term_val = interval_t(compute_wp_dtype(1), compute_wp_dtype(1))
            for d in range(wp.static(dim)):
                exp = wp.static(int(exps_out[i][d]))
                if wp.static(exp == 1):
                    z_intv = interval_t(tr_bases[wp.static(2 * d)], tr_bases[wp.static(2 * d + 1)])
                    term_val = interval_mul_ii(term_val, z_intv)
                elif wp.static(exp == 2):
                    z_intv = interval_t(tr_bases[wp.static(2 * d)], tr_bases[wp.static(2 * d + 1)])
                    term_val = interval_mul_ii(term_val, interval_square_i(z_intv))
            prod = interval_mul_si(c, term_val)
            acc_l += prod[0]
            acc_u += prod[1]

        # Degree-3 interval coefficients
        for i in range(wp.static(num_intv_inner)):
            c_l = inner_intv[wp.static(2 * i)]
            c_u = inner_intv[wp.static(2 * i + 1)]
            c_intv = interval_t(c_l, c_u)
            term_val = interval_t(compute_wp_dtype(1), compute_wp_dtype(1))
            for d in range(wp.static(dim)):
                exp = wp.static(int(deg3_exponents[i][d]))
                if wp.static(exp == 1):
                    z_intv = interval_t(tr_bases[wp.static(2 * d)], tr_bases[wp.static(2 * d + 1)])
                    term_val = interval_mul_ii(term_val, z_intv)
                elif wp.static(exp == 2):
                    z_intv = interval_t(tr_bases[wp.static(2 * d)], tr_bases[wp.static(2 * d + 1)])
                    term_val = interval_mul_ii(term_val, interval_square_i(z_intv))
                elif wp.static(exp == 3):
                    z_intv = interval_t(tr_bases[wp.static(2 * d)], tr_bases[wp.static(2 * d + 1)])
                    term_val = interval_mul_ii(
                        term_val, interval_mul_ii(interval_square_i(z_intv), z_intv)
                    )
            prod = interval_mul_ii(c_intv, term_val)
            acc_l += prod[0]
            acc_u += prod[1]

        return interval_t(acc_l, acc_u)

    @wp.kernel(enable_backward=False)
    def fused_compose_kernel(
        tr_lower: wp.array1d(dtype=storage_wp_dtype),
        tr_upper: wp.array1d(dtype=storage_wp_dtype),
        inner_real_io: wp_ndarray_t,
        inner_intv_l_io: wp_ndarray_t,
        inner_intv_u_io: wp_ndarray_t,
    ):
        tid = wp.tid()

        # --- Load trust region (storage dtype) into compute-dtype packed vector. ---
        tr_bases = tr_vector_t()
        for d in range(wp.static(dim)):
            tr_bases[wp.static(2 * d)] = compute_wp_dtype(tr_lower[wp.static(d)])
            tr_bases[wp.static(2 * d + 1)] = compute_wp_dtype(tr_upper[wp.static(d)])

        # --- Load inner polynomial ---
        inner_real = inner_real_t()
        inner_intv = inner_intv_t()
        inner_real = read_real(inner_real_io, inner_real, tid)
        inner_intv = read_intv_l(inner_intv_l_io, inner_intv, tid)
        inner_intv = read_intv_u(inner_intv_u_io, inner_intv, tid)

        # --- Evaluate inner polynomial in trust region ---
        arg_range = eval_inner_poly_tr(tr_bases, inner_real, inner_intv)
        x0 = inner_real[0]

        # --- Compute degree-3 enclosure ---
        enc = target_fn(x0, arg_range[0], arg_range[1])
        p0 = enc.p0
        p1 = enc.p1
        p2 = enc.p2
        p3 = interval_t(enc.p3_l, enc.p3_u)

        inner_real[0] = compute_wp_dtype(0)  # force constant to 0

        # =================================================================
        # Step 1: p0 + p1 * inner
        # =================================================================
        result_real = result_real_t()
        result_real[0] = p0
        for i in range(wp.static(1), wp.static(num_real_inner)):
            result_real[wp.static(i)] = p1 * inner_real[wp.static(i)]

        result_intv = result_intv_t()
        for i in range(wp.static(num_intv_inner)):
            l = inner_intv[wp.static(2 * i)]
            u = inner_intv[wp.static(2 * i + 1)]
            v1 = p1 * l
            v2 = p1 * u
            result_intv[wp.static(2 * i)] = wp.min(v1, v2)
            result_intv[wp.static(2 * i + 1)] = wp.max(v1, v2)

        # =================================================================
        # Step 2a: p2 * (linear inner)^2 -> degree-2 result_real
        # =================================================================
        for m in range(wp.static(num_deg2)):
            prod = compute_wp_dtype(1.0)
            for j in range(wp.static(dim)):
                if wp.static(deg2_exps[m][j] == 1):
                    prod = prod * inner_real[wp.static(j + 1)]
                elif wp.static(deg2_exps[m][j] == 2):
                    c = inner_real[wp.static(j + 1)]
                    prod = prod * c * c
            scalar = compute_wp_dtype(wp.static(deg2_mcs[m])) * prod
            result_real[wp.static(deg2_start + m)] = (
                result_real[wp.static(deg2_start + m)] + p2 * scalar
            )

        # =================================================================
        # Step 2b: p2 * inner^2 degree 3+ -> grouped tasks -> result_intv
        # =================================================================
        for t in range(wp.static(NUM_P2_TASKS)):
            acc_l = compute_wp_dtype(0)
            acc_u = compute_wp_dtype(0)

            for term_idx in range(wp.static(p2_starts[t]), wp.static(p2_starts[t + 1])):
                mult_coeff = compute_wp_dtype(wp.static(p2_mcs[term_idx]))
                prod_enc = interval_t(compute_wp_dtype(1), compute_wp_dtype(1))

                for j in range(wp.static(INNER_LEN_M1)):
                    exp = wp.static(p2_k_flat[term_idx * INNER_LEN_M1 + j])
                    if wp.static(exp > 0):
                        base_idx = wp.static(j + 1)
                        if wp.static(base_idx < num_real_inner):
                            val = inner_real[wp.static(base_idx)]
                            if wp.static(exp == 1):
                                prod_enc = interval_mul_si(val, prod_enc)
                            else:
                                prod_enc = interval_mul_si(val * val, prod_enc)
                        else:
                            mi = wp.static(base_idx - num_real_inner)
                            vi = interval_t(
                                inner_intv[wp.static(2 * mi)], inner_intv[wp.static(2 * mi + 1)]
                            )
                            if wp.static(exp == 1):
                                prod_enc = interval_mul_ii(prod_enc, vi)
                            else:
                                prod_enc = interval_mul_ii(prod_enc, interval_square_i(vi))

                if wp.static(p2_mcs[term_idx] >= 0.0):
                    acc_l += prod_enc[0] * mult_coeff
                    acc_u += prod_enc[1] * mult_coeff
                else:
                    acc_l += prod_enc[1] * mult_coeff
                    acc_u += prod_enc[0] * mult_coeff

            task_total = interval_t(acc_l, acc_u)
            task_enc = interval_mul_si(p2, task_total)

            for d in range(wp.static(dim)):
                z_exp = wp.static(p2_tr_flat[t * dim + d])
                if wp.static(z_exp == 1):
                    task_enc = interval_mul_ii(
                        task_enc,
                        interval_t(tr_bases[wp.static(2 * d)], tr_bases[wp.static(2 * d + 1)]),
                    )
                elif wp.static(z_exp == 2):
                    zi = interval_t(tr_bases[wp.static(2 * d)], tr_bases[wp.static(2 * d + 1)])
                    task_enc = interval_mul_ii(task_enc, interval_square_i(zi))
                elif wp.static(z_exp == 3):
                    zi = interval_t(tr_bases[wp.static(2 * d)], tr_bases[wp.static(2 * d + 1)])
                    task_enc = interval_mul_ii(task_enc, interval_mul_ii(interval_square_i(zi), zi))

            ti = wp.static(p2_targets[t])
            result_intv[wp.static(2 * ti)] += task_enc[0]
            result_intv[wp.static(2 * ti + 1)] += task_enc[1]

        # =================================================================
        # Step 3: [p3] * inner^3 -> grouped tasks -> result_intv
        # =================================================================
        for t in range(wp.static(NUM_P3_TASKS)):
            acc_l = compute_wp_dtype(0)
            acc_u = compute_wp_dtype(0)

            for term_idx in range(wp.static(p3_starts[t]), wp.static(p3_starts[t + 1])):
                mult_coeff = compute_wp_dtype(wp.static(p3_mcs[term_idx]))
                prod_enc = interval_t(compute_wp_dtype(1), compute_wp_dtype(1))

                for j in range(wp.static(INNER_LEN_M1)):
                    exp = wp.static(p3_k_flat[term_idx * INNER_LEN_M1 + j])
                    if wp.static(exp > 0):
                        base_idx = wp.static(j + 1)
                        if wp.static(base_idx < num_real_inner):
                            val = inner_real[wp.static(base_idx)]
                            if wp.static(exp == 1):
                                prod_enc = interval_mul_si(val, prod_enc)
                            elif wp.static(exp == 2):
                                prod_enc = interval_mul_si(val * val, prod_enc)
                            else:
                                prod_enc = interval_mul_si(val * val * val, prod_enc)
                        else:
                            mi = wp.static(base_idx - num_real_inner)
                            vi = interval_t(
                                inner_intv[wp.static(2 * mi)], inner_intv[wp.static(2 * mi + 1)]
                            )
                            if wp.static(exp == 1):
                                prod_enc = interval_mul_ii(prod_enc, vi)
                            elif wp.static(exp == 2):
                                prod_enc = interval_mul_ii(prod_enc, interval_square_i(vi))
                            else:
                                prod_enc = interval_mul_ii(
                                    prod_enc, interval_mul_ii(interval_square_i(vi), vi)
                                )

                if wp.static(p3_mcs[term_idx] >= 0.0):
                    acc_l += prod_enc[0] * mult_coeff
                    acc_u += prod_enc[1] * mult_coeff
                else:
                    acc_l += prod_enc[1] * mult_coeff
                    acc_u += prod_enc[0] * mult_coeff

            task_total = interval_t(acc_l, acc_u)
            task_enc = interval_mul_ii(p3, task_total)

            for d in range(wp.static(dim)):
                z_exp = wp.static(p3_tr_flat[t * dim + d])
                if wp.static(z_exp >= 1):
                    zi = interval_t(tr_bases[wp.static(2 * d)], tr_bases[wp.static(2 * d + 1)])
                    if wp.static(z_exp == 1):
                        task_enc = interval_mul_ii(task_enc, zi)
                    elif wp.static(z_exp == 2):
                        task_enc = interval_mul_ii(task_enc, interval_square_i(zi))
                    elif wp.static(z_exp == 3):
                        task_enc = interval_mul_ii(
                            task_enc, interval_mul_ii(interval_square_i(zi), zi)
                        )
                    elif wp.static(z_exp == 4):
                        sq = interval_square_i(zi)
                        task_enc = interval_mul_ii(task_enc, interval_square_i(sq))
                    elif wp.static(z_exp == 5):
                        sq = interval_square_i(zi)
                        task_enc = interval_mul_ii(
                            task_enc, interval_mul_ii(interval_square_i(sq), zi)
                        )
                    elif wp.static(z_exp == 6):
                        cube = interval_mul_ii(interval_square_i(zi), zi)
                        task_enc = interval_mul_ii(task_enc, interval_square_i(cube))

            ti = wp.static(p3_targets[t])
            result_intv[wp.static(2 * ti)] += task_enc[0]
            result_intv[wp.static(2 * ti + 1)] += task_enc[1]

        # =================================================================
        # Store results
        # =================================================================
        write_real(inner_real_io, result_real, tid)
        write_intv_l(inner_intv_l_io, result_intv, tid)
        write_intv_u(inner_intv_u_io, result_intv, tid)

    return wrap_ffi(
        fused_compose_kernel,
        data_shape,
        ["inner_real_io", "inner_intv_l_io", "inner_intv_u_io"],
        return_jax_ffi_flag,
    )
