import jax.numpy as jnp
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
from jnp_bounds.warp_kernels.utils.task_metadata import build_grouped_tasks
from jnp_bounds.warp_kernels.utils.types import dtype_to_vec2_map


def kernel_fused_elementwise_compose_degree2(
    data_shape: tuple[int, ...],
    jnp_dtype,
    dim: int,
    function_index: int,
    return_jax_ffi_flag: bool = True,
    debug_compute_flag: bool = False,
    debug_kernel_flag: bool = False,
    debug_read_flag: bool = False,
    debug_write_flag: bool = False,
    compute_dtype=None,
    enclosure_factory=None,
    **kwargs,
):
    """Build a fused-elementwise-compose-deg2 kernel.

    Args:
        jnp_dtype: storage dtype of the JAX FFI arrays.
        compute_dtype: in-register / arithmetic dtype. Defaults to
            ``jnp_dtype`` (no-op refactor — behaviour identical to today).
            Set to ``jnp.float64`` while ``jnp_dtype == jnp.float32`` to
            enable mixed-precision: storage stays fp32, all per-thread
            arithmetic happens in fp64. Compute_dtype < jnp_dtype is
            rejected by the dispatch layer above.
    """
    if compute_dtype is None:
        compute_dtype = jnp_dtype
    storage_wp_dtype = wp.dtype_from_jax(jnp_dtype)
    compute_wp_dtype = wp.dtype_from_jax(compute_dtype)
    batch_ndim = len(data_shape)
    ndim_jaxarrays = batch_ndim + 1  # +1 for the coefficient dimension
    wp_ndarray_t = ndim_array_from_shape_dtype(ndim_jaxarrays, storage_wp_dtype)
    interval_t = dtype_to_vec2_map[compute_wp_dtype]

    num_real_inner_coeffs = dim_degree_to_coeff_len_cache[(dim, 1)]
    num_total_inner_coeffs = dim_degree_to_coeff_len_cache[(dim, 2)]
    num_interval_inner_coeffs = num_total_inner_coeffs - num_real_inner_coeffs

    total_batch_size = 1
    for s in data_shape:
        total_batch_size *= s

    # --- Metadata Preparation (Grouped Execution Graph) ---
    k_vec_all, _, inv_idx, mc_all = integer_power_helper_cache.static[(dim, 2, 2)]
    _, factored_rules = degree_reduction_cache.static[(dim, 4, 2)]

    is_integer_target = jnp.issubdtype(jnp_dtype, jnp.integer)
    py_cast = int if is_integer_target else float

    (
        task_target_indices,
        task_tr_exponents_flat,
        task_multinomial_coeffs,
        task_inner_exponents_flat,
        task_start_offsets,
    ) = build_grouped_tasks(
        k_vec_all,
        inv_idx,
        mc_all,
        factored_rules,
        num_real_inner_coeffs,
        num_total_inner_coeffs,
        dim,
        py_cast,
    )

    NUM_TASKS = len(task_target_indices)
    INNER_COEFF_LEN_MINUS_1 = num_total_inner_coeffs - 1

    # --- IO + Register types ---
    # I/O bound to storage_wp_dtype; the readers/writers in coeff_io auto-cast
    # to/from compute_wp_dtype at the boundary.
    inner_io = create_mixed_coeff_io(
        ndim_jaxarrays,
        num_real_inner_coeffs,
        num_interval_inner_coeffs,
        storage_wp_dtype,
        data_shape,
        compute_dtype=compute_wp_dtype,
        print_debug=debug_read_flag or debug_write_flag,
    )

    read_real_inner, read_intv_lower, read_intv_upper = (
        inner_io.read_real,
        inner_io.read_intv_l,
        inner_io.read_intv_u,
    )
    write_real_inner, write_intv_lower, write_intv_upper = (
        inner_io.write_real,
        inner_io.write_intv_l,
        inner_io.write_intv_u,
    )

    # tr_vector_t is the in-register packed trust region (compute precision).
    tr_vector_t = wp.types.vector(length=2 * dim, dtype=compute_wp_dtype)
    inner_coeffs_real_t, inner_coeffs_intv_t = inner_io.real_t, inner_io.intv_t
    result_real_t, result_intv_t = inner_io.real_t, inner_io.intv_t

    ia = IntervalArithmetic(compute_wp_dtype)
    interval_mul_si = ia.mul_si
    interval_mul_ii = ia.mul_ii
    interval_square_i = ia.square_i

    # Exponent metadata for arg_range
    exponents_raw = dim_degree_to_exponents_cache.static[(dim, 2)][0]
    deg2_exponents = exponents_raw[num_real_inner_coeffs:]

    if enclosure_factory is None:
        from jnp_bounds.warp_kernels.enclosures.elementwise_enclosures import (
            get_elementwise_enclosures,
        )

        enclosure_registry = get_elementwise_enclosures(compute_wp_dtype, degree=2)

        # Select enclosure function
        if function_index not in enclosure_registry:
            raise ValueError(f"Unsupported function index: {function_index}")
        target_fn = enclosure_registry[function_index]
    else:
        target_fn = enclosure_factory(compute_wp_dtype, 2)

    @wp.func
    def eval_inner_poly_tr(
        tr_bases: tr_vector_t,
        inner_coeffs_real: inner_coeffs_real_t,
        inner_coeffs_intv: inner_coeffs_intv_t,
    ) -> interval_t:
        acc_l = inner_coeffs_real[0]
        acc_u = inner_coeffs_real[0]

        for d in range(wp.static(dim)):
            c = inner_coeffs_real[wp.static(d + 1)]
            z_l = tr_bases[wp.static(2 * d)]
            z_u = tr_bases[wp.static(2 * d + 1)]
            v1, v2 = c * z_l, c * z_u
            acc_l += wp.min(v1, v2)
            acc_u += wp.max(v1, v2)

        for i in range(wp.static(num_interval_inner_coeffs)):
            c_l, c_u = inner_coeffs_intv[wp.static(2 * i)], inner_coeffs_intv[wp.static(2 * i + 1)]
            c_intv = interval_t(c_l, c_u)

            term_val = interval_t(compute_wp_dtype(1), compute_wp_dtype(1))

            for d in range(wp.static(dim)):
                exp = wp.static(int(deg2_exponents[i][d]))
                if wp.static(exp == 1):
                    z_intv = interval_t(tr_bases[wp.static(2 * d)], tr_bases[wp.static(2 * d + 1)])
                    term_val = interval_mul_ii(term_val, z_intv)
                elif wp.static(exp == 2):
                    z_intv = interval_t(tr_bases[wp.static(2 * d)], tr_bases[wp.static(2 * d + 1)])
                    term_val = interval_mul_ii(term_val, interval_square_i(z_intv))

            prod = interval_mul_ii(c_intv, term_val)
            acc_l += prod[0]
            acc_u += prod[1]
        return interval_t(acc_l, acc_u)

    # Occupancy tuning notes (sm_120, B=32, d_hidden=32, dim=3):
    #   - default (no LB):     95 regs/thread, 25% occupancy (1 block/SM)
    #   - launch_bounds(256,4): 64 regs/thread, 50% occupancy, 0 spills  ← shipped
    #   - launch_bounds(256,6): 40 regs/thread, 75% occupancy, 164 B spills
    #     → fp32 1.15x slower at B=1M; mixed/fp64 unchanged. Not a win.
    # Pushing past 50% requires shedding live state, not just relaxing the
    # register hint. The dominant live state is 12 regs of inner_coeffs_intv
    # plus 12 regs of result_intv accumulator (24 regs of polynomial-coeff
    # state). Restructuring the task loop to write result_intv elements one
    # at a time would help, but is risky against bunny test tolerances.
    @wp.kernel(enable_backward=False, launch_bounds=(256, 4))
    def fused_compose_kernel(
        tr_lower: wp.array1d(dtype=storage_wp_dtype),
        tr_upper: wp.array1d(dtype=storage_wp_dtype),
        inner_real_coeffs_io: wp_ndarray_t,
        inner_intv_lower_io: wp_ndarray_t,
        inner_intv_upper_io: wp_ndarray_t,
    ):
        tid = wp.tid()

        # Pack tr inputs (storage dtype) into a compute-dtype vector. The
        # cast is identity when storage == compute.
        tr_bases = tr_vector_t()
        for d in range(wp.static(dim)):
            tr_bases[wp.static(2 * d)] = compute_wp_dtype(tr_lower[wp.static(d)])
            tr_bases[wp.static(2 * d + 1)] = compute_wp_dtype(tr_upper[wp.static(d)])

        inner_coeffs_real = inner_coeffs_real_t()
        inner_coeffs_intv = inner_coeffs_intv_t()

        inner_coeffs_real = read_real_inner(inner_real_coeffs_io, inner_coeffs_real, tid)
        inner_coeffs_intv = read_intv_lower(inner_intv_lower_io, inner_coeffs_intv, tid)
        inner_coeffs_intv = read_intv_upper(inner_intv_upper_io, inner_coeffs_intv, tid)

        arg_range_intv = eval_inner_poly_tr(tr_bases, inner_coeffs_real, inner_coeffs_intv)
        arg_l, arg_u = arg_range_intv[0], arg_range_intv[1]
        x0 = inner_coeffs_real[0]

        enc = target_fn(x0, arg_l, arg_u)
        p0_outer = enc.p0
        p1_outer = enc.p1
        p2_outer = interval_t(enc.p2_l, enc.p2_u)
        inner_coeffs_real[0] = compute_wp_dtype(0)

        result_real = result_real_t()
        result_real[0] = p0_outer
        for i in range(wp.static(1), wp.static(num_real_inner_coeffs)):
            result_real[wp.static(i)] = p1_outer * inner_coeffs_real[wp.static(i)]

        result_intv = result_intv_t()
        for i in range(wp.static(num_interval_inner_coeffs)):
            l, u = inner_coeffs_intv[wp.static(2 * i)], inner_coeffs_intv[wp.static(2 * i + 1)]
            v1, v2 = p1_outer * l, p1_outer * u
            result_intv[wp.static(2 * i)] = wp.min(v1, v2)
            result_intv[wp.static(2 * i + 1)] = wp.max(v1, v2)

        for t in range(wp.static(NUM_TASKS)):
            acc_l, acc_u = compute_wp_dtype(0), compute_wp_dtype(0)
            for term_idx in range(
                wp.static(task_start_offsets[t]), wp.static(task_start_offsets[t + 1])
            ):
                mult_coeff = compute_wp_dtype(wp.static(task_multinomial_coeffs[term_idx]))
                prod_enclosure = interval_t(compute_wp_dtype(1), compute_wp_dtype(1))
                for j in range(wp.static(INNER_COEFF_LEN_MINUS_1)):
                    exp = wp.static(
                        task_inner_exponents_flat[term_idx * INNER_COEFF_LEN_MINUS_1 + j]
                    )
                    if wp.static(exp > 0):
                        base_idx = wp.static(j + 1)
                        if wp.static(base_idx < num_real_inner_coeffs):
                            val_real = inner_coeffs_real[wp.static(base_idx)]
                            prod_enclosure = interval_mul_si(
                                val_real if wp.static(exp == 1) else val_real * val_real,
                                prod_enclosure,
                            )
                        else:
                            mapped_idx = wp.static(base_idx - num_real_inner_coeffs)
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
                        interval_t(tr_bases[wp.static(2 * d)], tr_bases[wp.static(2 * d + 1)]),
                    )
                elif wp.static(z_exp == 2):
                    z_intv = interval_t(tr_bases[wp.static(2 * d)], tr_bases[wp.static(2 * d + 1)])
                    task_enclosure = interval_mul_ii(task_enclosure, interval_square_i(z_intv))

            target_idx = wp.static(task_target_indices[t])
            result_intv[wp.static(2 * target_idx)] += task_enclosure[0]
            result_intv[wp.static(2 * target_idx + 1)] += task_enclosure[1]

        write_real_inner(inner_real_coeffs_io, result_real, tid)
        write_intv_lower(inner_intv_lower_io, result_intv, tid)
        write_intv_upper(inner_intv_upper_io, result_intv, tid)

    return wrap_ffi(
        fused_compose_kernel,
        data_shape,
        ["inner_real_coeffs_io", "inner_intv_lower_io", "inner_intv_upper_io"],
        return_jax_ffi_flag,
    )
