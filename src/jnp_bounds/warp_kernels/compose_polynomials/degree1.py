"""
Compose two degree-1 mixed interval polynomials using Warp.

Group B N=1: inner=outer=deg1 -> deg1 result (exact, no reduction).

Outer enclosure: p0 + [p1_l, p1_u] * dx
Inner polynomial: c0 + sum_i [c1_i_l, c1_i_u] * z_i  (c0 forced to 0)

Result: p0 + [p1_l, p1_u] * [c1_i_l, c1_i_u] * z_i  for each i
  - Real: [p0]
  - Interval: interval_mul_ii([p1_l, p1_u], [c1_i_l, c1_i_u]) for each dimension

Follows the same signature pattern as degree2.py for API consistency.
"""

import numpy as np
import warp as wp
from typing import Tuple

from jnp_bounds.warp_kernels.utils.types import dtype_to_vec2_map
from jnp_bounds.warp_kernels.utils.misc import ndim_array_from_shape_dtype, wrap_ffi
from jnp_bounds.warp_kernels.utils.coeff_io import create_mixed_coeff_io
from jnp_bounds.warp_kernels.interval_arithmetic import IntervalArithmetic
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache


def kernel_compose_degree1_polynomials(
    data_shape: Tuple[int, ...],
    jnp_dtype,
    dim: int,
    return_jax_ffi_flag: bool = True,
    debug_kernel_flag: bool = False,
    compute_dtype=None,
    **kwargs,
):
    """
    Build a Warp kernel for composing two degree-1 mixed interval polynomials.

    Args:
        data_shape: Batch dimensions (e.g., (), (1024,), (32, 32)).
        jnp_dtype: JAX data type (storage).
        dim: Dimension of the polynomial input space.
        return_jax_ffi_flag: If True, returns JAX FFI wrapper.
        compute_dtype: in-register / arithmetic dtype. Defaults to
            ``jnp_dtype``. See ``fused_elementwise_compose_degree2.py``.
    """
    if compute_dtype is None:
        compute_dtype = jnp_dtype
    storage_wp_dtype = wp.dtype_from_jax(jnp_dtype)
    compute_wp_dtype = wp.dtype_from_jax(compute_dtype)
    batch_ndim = len(data_shape)
    ndim_jaxarrays = batch_ndim + 1
    wp_ndarray_t = ndim_array_from_shape_dtype(ndim_jaxarrays, storage_wp_dtype)
    interval_t = dtype_to_vec2_map[compute_wp_dtype]

    num_real = 1          # constant term only
    num_intv = dim        # one interval per dimension

    # --- IO + Register types ---
    outer_io = create_mixed_coeff_io(ndim_jaxarrays, 1, 1, storage_wp_dtype,
                                      data_shape, compute_dtype=compute_wp_dtype)
    inner_io = create_mixed_coeff_io(ndim_jaxarrays, 1, dim, storage_wp_dtype,
                                      data_shape, compute_dtype=compute_wp_dtype)

    read_outer_real = outer_io.read_real
    read_outer_intv_l, read_outer_intv_u = outer_io.read_intv_l, outer_io.read_intv_u
    read_inner_intv_l, read_inner_intv_u = inner_io.read_intv_l, inner_io.read_intv_u
    write_inner_real = inner_io.write_real
    write_inner_intv_l, write_inner_intv_u = inner_io.write_intv_l, inner_io.write_intv_u
    outer_real_t, outer_intv_t = outer_io.real_t, outer_io.intv_t
    inner_real_t, inner_intv_t = inner_io.real_t, inner_io.intv_t

    ia = IntervalArithmetic(compute_wp_dtype)
    interval_mul_ii = ia.mul_ii

    @wp.kernel(enable_backward=False)
    def compose_kernel(
        tr_lower: wp.array1d(dtype=storage_wp_dtype),
        tr_upper: wp.array1d(dtype=storage_wp_dtype),
        outer_real_in: wp_ndarray_t,
        outer_intv_l_in: wp_ndarray_t,
        outer_intv_u_in: wp_ndarray_t,
        inner_real_io: wp_ndarray_t,
        inner_intv_l_io: wp_ndarray_t,
        inner_intv_u_io: wp_ndarray_t,
    ):
        tid = wp.tid()

        # 1. Load coefficients
        outer_real = outer_real_t()
        outer_intv = outer_intv_t()
        inner_intv = inner_intv_t()

        outer_real = read_outer_real(outer_real_in, outer_real, tid)
        outer_intv = read_outer_intv_l(outer_intv_l_in, outer_intv, tid)
        outer_intv = read_outer_intv_u(outer_intv_u_in, outer_intv, tid)
        inner_intv = read_inner_intv_l(inner_intv_l_io, inner_intv, tid)
        inner_intv = read_inner_intv_u(inner_intv_u_io, inner_intv, tid)

        p0 = outer_real[0]
        p1 = interval_t(outer_intv[0], outer_intv[1])

        # 2. Real output: just p0 (inner constant is forced to 0)
        result_real = inner_real_t()
        result_real[0] = p0

        # 3. Interval output: [p1_l, p1_u] * [c1_i_l, c1_i_u] for each dim
        result_intv = inner_intv_t()
        for i in range(wp.static(dim)):
            c1_i = interval_t(inner_intv[wp.static(2 * i)], inner_intv[wp.static(2 * i + 1)])
            prod = interval_mul_ii(p1, c1_i)
            result_intv[wp.static(2 * i)] = prod[0]
            result_intv[wp.static(2 * i + 1)] = prod[1]

        if wp.static(debug_kernel_flag):
            wp.printf("tid=%d p0=%f p1=[%f,%f] result_intv[0]=[%f,%f]\n",
                      tid, float(p0), float(p1[0]), float(p1[1]),
                      float(result_intv[0]), float(result_intv[1]))

        # 4. Store results
        write_inner_real(inner_real_io, result_real, tid)
        write_inner_intv_l(inner_intv_l_io, result_intv, tid)
        write_inner_intv_u(inner_intv_u_io, result_intv, tid)

    return wrap_ffi(compose_kernel, data_shape,
                    ['inner_real_io', 'inner_intv_l_io', 'inner_intv_u_io'],
                    return_jax_ffi_flag)
