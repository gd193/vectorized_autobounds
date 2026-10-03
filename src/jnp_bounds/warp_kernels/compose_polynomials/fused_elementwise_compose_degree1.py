"""
Fused elementwise enclosure + degree-1 composition using Warp.

Group B N=1 fused: compute deg-1 Taylor enclosure and compose with deg-1
inner polynomial in a single kernel launch.

Inner polynomial: x0 + sum_i [c1_i_l, c1_i_u] * z_i  (x0 used for enclosure, forced to 0 for compose)
Enclosure: p0, [p1_l, p1_u]
Result: p0 + [p1_l, p1_u] * [c1_i_l, c1_i_u] for each i
"""

import warp as wp

from jnp_bounds.warp_kernels.interval_arithmetic import IntervalArithmetic
from jnp_bounds.warp_kernels.utils.coeff_io import create_mixed_coeff_io
from jnp_bounds.warp_kernels.utils.misc import ndim_array_from_shape_dtype, wrap_ffi
from jnp_bounds.warp_kernels.utils.types import dtype_to_vec2_map


def kernel_fused_elementwise_compose_degree1(
    data_shape: tuple[int, ...],
    jnp_dtype,
    dim: int,
    function_index: int,
    return_jax_ffi_flag: bool = True,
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
    # num_real = 1 constant only
    # num_intv = dim one interval per dimension

    # --- IO + Register types ---
    inner_io = create_mixed_coeff_io(
        ndim_jaxarrays, 1, dim, storage_wp_dtype, data_shape, compute_dtype=compute_wp_dtype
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
    inner_real_t, inner_intv_t = inner_io.real_t, inner_io.intv_t
    result_real_t, result_intv_t = inner_io.real_t, inner_io.intv_t
    tr_vector_t = wp.types.vector(length=2 * dim, dtype=compute_wp_dtype)

    ia = IntervalArithmetic(compute_wp_dtype)
    interval_mul_ii = ia.mul_ii

    if enclosure_factory is None:
        from jnp_bounds.warp_kernels.enclosures.elementwise_enclosures import (
            get_elementwise_enclosures,
        )

        enclosure_registry = get_elementwise_enclosures(compute_wp_dtype, degree=1)

        if function_index not in enclosure_registry:
            raise ValueError(f"Unsupported function index: {function_index}")
        target_fn = enclosure_registry[function_index]
    else:
        target_fn = enclosure_factory(compute_wp_dtype, 1)

    @wp.kernel(enable_backward=False)
    def fused_compose_kernel(
        tr_lower: wp.array1d(dtype=storage_wp_dtype),
        tr_upper: wp.array1d(dtype=storage_wp_dtype),
        inner_real_io: wp_ndarray_t,
        inner_intv_l_io: wp_ndarray_t,
        inner_intv_u_io: wp_ndarray_t,
    ):
        tid = wp.tid()

        # Load trust region (storage dtype) into a compute-dtype packed vector.
        tr_bases = tr_vector_t()
        for d in range(wp.static(dim)):
            tr_bases[wp.static(2 * d)] = compute_wp_dtype(tr_lower[wp.static(d)])
            tr_bases[wp.static(2 * d + 1)] = compute_wp_dtype(tr_upper[wp.static(d)])

        # Load inner polynomial
        inner_real = inner_real_t()
        inner_intv = inner_intv_t()
        inner_real = read_real(inner_real_io, inner_real, tid)
        inner_intv = read_intv_l(inner_intv_l_io, inner_intv, tid)
        inner_intv = read_intv_u(inner_intv_u_io, inner_intv, tid)

        x0 = inner_real[0]

        # Evaluate inner polynomial in trust region: x0 + sum_i [c1_i] * z_i
        acc_l = x0
        acc_u = x0
        for i in range(wp.static(dim)):
            c_l = inner_intv[wp.static(2 * i)]
            c_u = inner_intv[wp.static(2 * i + 1)]
            c_intv = interval_t(c_l, c_u)
            z_intv = interval_t(tr_bases[wp.static(2 * i)], tr_bases[wp.static(2 * i + 1)])
            prod = interval_mul_ii(c_intv, z_intv)
            acc_l += prod[0]
            acc_u += prod[1]

        # Compute degree-1 enclosure
        enc = target_fn(x0, acc_l, acc_u)
        p0 = enc.p0
        p1 = interval_t(enc.p1_l, enc.p1_u)

        # Compose: result_real[0] = p0, result_intv[i] = [p1] * [c1_i]
        result_real = result_real_t()
        result_real[0] = p0

        result_intv = result_intv_t()
        for i in range(wp.static(dim)):
            c1_i = interval_t(inner_intv[wp.static(2 * i)], inner_intv[wp.static(2 * i + 1)])
            prod = interval_mul_ii(p1, c1_i)
            result_intv[wp.static(2 * i)] = prod[0]
            result_intv[wp.static(2 * i + 1)] = prod[1]

        # Store results
        write_real(inner_real_io, result_real, tid)
        write_intv_l(inner_intv_l_io, result_intv, tid)
        write_intv_u(inner_intv_u_io, result_intv, tid)

    return wrap_ffi(
        fused_compose_kernel,
        data_shape,
        ["inner_real_io", "inner_intv_l_io", "inner_intv_u_io"],
        return_jax_ffi_flag,
    )
