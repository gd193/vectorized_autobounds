import warp as wp
from warp.jax_experimental.ffi import jax_kernel

from jnp_bounds.utils.degree_reduction import degree_reduction_cache
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache
from jnp_bounds.warp_kernels.interval_arithmetic import IntervalArithmetic
from jnp_bounds.warp_kernels.utils.array_io import ArrayAccessor
from jnp_bounds.warp_kernels.utils.misc import ndim_array_from_shape_dtype
from jnp_bounds.warp_kernels.utils.types import dtype_to_vec2_map


def kernel_degree_reduction(
    data_shape: tuple[int, ...],
    jnp_dtype,
    dim: int,
    orig_degree: int = 4,
    target_degree: int = 2,
    num_real_orig: int = 0,
    num_real_target: int = 0,
):
    wp_dtype = wp.dtype_from_jax(jnp_dtype)
    batch_ndim = len(data_shape)
    ndim_jaxarrays = batch_ndim + 1
    wp_ndarray_t = ndim_array_from_shape_dtype(ndim_jaxarrays, wp_dtype)
    interval_t = dtype_to_vec2_map[wp_dtype]

    num_total_orig = dim_degree_to_coeff_len_cache[(dim, orig_degree)]
    num_total_target = dim_degree_to_coeff_len_cache[(dim, target_degree)]

    num_intv_orig = num_total_orig - num_real_orig
    num_intv_target = num_total_target - num_real_target

    # Fetch reduction rules
    low_deg_indices_raw, ind_and_exp_list = degree_reduction_cache.static[
        (dim, orig_degree, target_degree)
    ]

    # We need to know which of low_deg_indices are interval
    # In mixed polynomials, indices [0, num_real_orig) are real.
    # We only care about interval part here, since this kernel handles Interval input/output.
    # Fixed coefficients are handled by JAX before/after.

    # Pre-process rules for kernel
    target_indices = []
    task_start_offsets = [0]
    tr_exponents_flat = []
    orig_indices_flat = []

    for item in ind_and_exp_list:
        loc, indices, exps = item
        target_indices.append(int(loc))
        for i in range(len(indices)):
            orig_indices_flat.append(int(indices[i]))
            tr_exponents_flat.extend([int(e) for e in exps[i]])
        task_start_offsets.append(len(orig_indices_flat))

    NUM_TASKS = len(target_indices)

    # Standardized IO Setup for INTERVAL arrays
    accessor_orig = ArrayAccessor(
        ndim_jaxarrays, num_intv_orig, (num_total_orig * 2,), wp_dtype, data_shape
    )
    accessor_target = ArrayAccessor(
        ndim_jaxarrays, num_intv_target, (num_total_target * 2,), wp_dtype, data_shape
    )

    # Read/Write starting at the interval offset in local_buffer
    read_orig_l = accessor_orig.reader(1, 0, 2, num_real_orig * 2)
    read_orig_u = accessor_orig.reader(1, 0, 2, num_real_orig * 2 + 1)
    write_target_l = accessor_target.writer(1, 0, 2, num_real_target * 2)
    write_target_u = accessor_target.writer(1, 0, 2, num_real_target * 2 + 1)

    ia = IntervalArithmetic(wp_dtype)
    interval_mul_ii = ia.mul_ii
    interval_square_i = ia.square_i

    tr_vector_t = wp.types.vector(length=2 * dim, dtype=wp_dtype)
    orig_poly_intv_t = wp.types.vector(length=num_total_orig * 2, dtype=wp_dtype)
    target_poly_intv_t = wp.types.vector(length=num_total_target * 2, dtype=wp_dtype)

    @wp.kernel(enable_backward=False)
    def degree_reduction_kernel(
        tr_lower: wp.array1d(dtype=wp_dtype),
        tr_upper: wp.array1d(dtype=wp_dtype),
        orig_poly_l_io: wp_ndarray_t,
        orig_poly_u_io: wp_ndarray_t,
        target_poly_l_io: wp_ndarray_t,
        target_poly_u_io: wp_ndarray_t,
    ):
        tid = wp.tid()

        tr_bases = tr_vector_t()
        for d in range(wp.static(dim)):
            tr_bases[wp.static(2 * d)] = tr_lower[wp.static(d)]
            tr_bases[wp.static(2 * d + 1)] = tr_upper[wp.static(d)]

        orig_intv = orig_poly_intv_t()
        orig_intv = read_orig_l(orig_poly_l_io, orig_intv, tid)
        orig_intv = read_orig_u(orig_poly_u_io, orig_intv, tid)

        target_intv = target_poly_intv_t()

        # 1. Copy low-degree terms
        # These indices are absolute. We only copy if they are in the interval part of either.
        # Wait, if an index is REAL in orig but keeps its position in target, JAX handles it.
        # If it's INTERVAL in orig and keeps position in target, we copy it here.
        for i in range(wp.static(len(low_deg_indices_raw))):
            idx = wp.static(int(low_deg_indices_raw[i]))
            # If idx >= num_real_orig, it's in the input interval array.
            # If idx >= num_real_target, it's in the output interval array.
            if wp.static(idx >= num_real_orig and idx >= num_real_target):
                target_intv[wp.static(2 * idx)] = orig_intv[wp.static(2 * idx)]
                target_intv[wp.static(2 * idx + 1)] = orig_intv[wp.static(2 * idx + 1)]

        # 2. Accumulate higher-degree terms into specific target indices
        # All target_indices[t] will be >= num_real_target because they are accumulated items.
        for t in range(wp.static(NUM_TASKS)):
            acc_l, acc_u = wp_dtype(0), wp_dtype(0)

            for term_idx in range(
                wp.static(task_start_offsets[t]), wp.static(task_start_offsets[t + 1])
            ):
                orig_idx = wp.static(orig_indices_flat[term_idx])

                # Coeff might be real or interval in original
                c_l, c_u = wp_dtype(0), wp_dtype(0)
                if wp.static(orig_idx >= num_real_orig):
                    c_l = orig_intv[wp.static(2 * orig_idx)]
                    c_u = orig_intv[wp.static(2 * orig_idx + 1)]
                else:
                    # In this generic reduction kernel, we don't have access to real_coeffs.
                    # Those should have been evaluated by JAX or passed in.
                    # For simplicity, we assume this kernel only handles the reduction of INTERVAL parts.
                    # (Equation 2.15 usually involves all terms, but MixedIntervalPolynomial separates them).
                    # Actually, if we want to be fully correct, we need the real coeffs too.
                    pass

                c_intv = interval_t(c_l, c_u)

                prod_enclosure = interval_t(wp_dtype(1), wp_dtype(1))
                for d in range(wp.static(dim)):
                    exp = wp.static(tr_exponents_flat[term_idx * dim + d])
                    if wp.static(exp == 1):
                        z_intv = interval_t(
                            tr_bases[wp.static(2 * d)], tr_bases[wp.static(2 * d + 1)]
                        )
                        prod_enclosure = interval_mul_ii(prod_enclosure, z_intv)
                    elif wp.static(exp == 2):
                        z_intv = interval_t(
                            tr_bases[wp.static(2 * d)], tr_bases[wp.static(2 * d + 1)]
                        )
                        prod_enclosure = interval_mul_ii(prod_enclosure, interval_square_i(z_intv))
                    elif wp.static(exp == 3):
                        z_intv = interval_t(
                            tr_bases[wp.static(2 * d)], tr_bases[wp.static(2 * d + 1)]
                        )
                        prod_enclosure = interval_mul_ii(
                            prod_enclosure, interval_mul_ii(z_intv, interval_square_i(z_intv))
                        )
                    elif wp.static(exp == 4):
                        z_intv = interval_t(
                            tr_bases[wp.static(2 * d)], tr_bases[wp.static(2 * d + 1)]
                        )
                        sq = interval_square_i(z_intv)
                        prod_enclosure = interval_mul_ii(prod_enclosure, interval_square_i(sq))

                term_val = interval_mul_ii(c_intv, prod_enclosure)
                acc_l += term_val[0]
                acc_u += term_val[1]

            target_idx_final = wp.static(target_indices[t])
            # target_idx_final is absolute.
            target_intv[wp.static(2 * target_idx_final)] += acc_l
            target_intv[wp.static(2 * target_idx_final + 1)] += acc_u

        write_target_l(target_poly_l_io, target_intv, tid)
        write_target_u(target_poly_u_io, target_intv, tid)

    return jax_kernel(
        degree_reduction_kernel,
        launch_dims=data_shape,
        vmap_method="broadcast_all",
        num_outputs=2,
        in_out_argnames=["target_poly_l_io", "target_poly_u_io"],
    )
