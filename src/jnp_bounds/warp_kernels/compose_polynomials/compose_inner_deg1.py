"""
Compose a degree-1 (linear) inner polynomial with a degree-N outer enclosure.

Group A kernels: inner=1, outer={2,3} -> result degree {2,3} (exact, no reduction).

The inner polynomial I(z) = c0 + sum_i c1_i z_i is all-real (c0 forced to 0).
The composition result = outer(I(z)) has degree = outer_degree:
  - Degrees 0..N-1: real coefficients = p_k * (multinomial * prod(c1_j^e_j))
  - Degree N: interval coefficients = [pN_l, pN_u] * (multinomial * prod(c1_j^e_j))

No trust region, no degree reduction, no numba dependency.
"""

import warp as wp

from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache
from jnp_bounds.warp_kernels.interval_arithmetic import IntervalArithmetic
from jnp_bounds.warp_kernels.utils.coeff_io import create_mixed_coeff_io, create_real_coeff_io
from jnp_bounds.warp_kernels.utils.misc import ndim_array_from_shape_dtype, wrap_ffi
from jnp_bounds.warp_kernels.utils.task_metadata import compute_monomial_metadata
from jnp_bounds.warp_kernels.utils.types import dtype_to_vec2_map


def kernel_compose_inner_deg1_polynomials(
    data_shape: tuple[int, ...],
    jnp_dtype,
    dim: int,
    outer_degree: int,
    return_jax_ffi_flag: bool = True,
    debug_kernel_flag: bool = False,
    compute_dtype=None,
    **kwargs,
):
    """
    Build a Warp kernel for composing a linear inner polynomial with a
    degree-N outer enclosure. Result is degree N (exact).

    Args:
        data_shape: Batch dimensions (e.g., (), (1024,), (32, 32)).
        jnp_dtype: JAX data type (storage).
        dim: Dimension of the polynomial input space.
        outer_degree: Degree of the outer enclosure (2 or 3).
        return_jax_ffi_flag: If True, returns JAX FFI wrapper.
        compute_dtype: in-register / arithmetic dtype. Defaults to
            ``jnp_dtype``.
    """
    if compute_dtype is None:
        compute_dtype = jnp_dtype
    storage_wp_dtype = wp.dtype_from_jax(jnp_dtype)
    compute_wp_dtype = wp.dtype_from_jax(compute_dtype)
    batch_ndim = len(data_shape)
    ndim_jaxarrays = batch_ndim + 1
    wp_ndarray_t = ndim_array_from_shape_dtype(ndim_jaxarrays, storage_wp_dtype)
    interval_t = dtype_to_vec2_map[compute_wp_dtype]

    num_inner_coeffs = 1 + dim  # c0, c1_1, ..., c1_dim
    num_real_out = dim_degree_to_coeff_len_cache[(dim, outer_degree - 1)]
    num_total_out = dim_degree_to_coeff_len_cache[(dim, outer_degree)]
    num_intv_out = num_total_out - num_real_out

    # --- Monomial metadata (build-time) ---
    mono_degrees, mono_mcs, exps_static = compute_monomial_metadata(dim, outer_degree)

    # --- IO + Register types ---
    outer_io = create_mixed_coeff_io(
        ndim_jaxarrays,
        outer_degree,
        1,
        storage_wp_dtype,
        data_shape,
        compute_dtype=compute_wp_dtype,
    )
    inner_real_io = create_real_coeff_io(
        ndim_jaxarrays,
        num_inner_coeffs,
        storage_wp_dtype,
        data_shape,
        compute_dtype=compute_wp_dtype,
    )
    result_io = create_mixed_coeff_io(
        ndim_jaxarrays,
        num_real_out,
        num_intv_out,
        storage_wp_dtype,
        data_shape,
        compute_dtype=compute_wp_dtype,
    )

    read_outer_real, read_outer_intv_l, read_outer_intv_u = (
        outer_io.read_real,
        outer_io.read_intv_l,
        outer_io.read_intv_u,
    )
    read_inner_real = inner_real_io.reader
    write_result_real, write_result_intv_l, write_result_intv_u = (
        result_io.write_real,
        result_io.write_intv_l,
        result_io.write_intv_u,
    )
    outer_real_t, outer_intv_t = outer_io.real_t, outer_io.intv_t
    inner_real_t = inner_real_io.vec_t
    result_real_t, result_intv_t = result_io.real_t, result_io.intv_t

    ia = IntervalArithmetic(compute_wp_dtype)
    interval_mul_si = ia.mul_si

    @wp.kernel(enable_backward=False)
    def compose_kernel(
        outer_real_in: wp_ndarray_t,
        outer_intv_l_in: wp_ndarray_t,
        outer_intv_u_in: wp_ndarray_t,
        inner_real_in: wp_ndarray_t,
        result_real_io: wp_ndarray_t,
        result_intv_l_io: wp_ndarray_t,
        result_intv_u_io: wp_ndarray_t,
    ):
        tid = wp.tid()

        # 1. Load coefficients into registers
        outer_real = outer_real_t()
        outer_intv = outer_intv_t()
        inner_real = inner_real_t()

        outer_real = read_outer_real(outer_real_in, outer_real, tid)
        outer_intv = read_outer_intv_l(outer_intv_l_in, outer_intv, tid)
        outer_intv = read_outer_intv_u(outer_intv_u_in, outer_intv, tid)
        inner_real = read_inner_real(inner_real_in, inner_real, tid)

        # Force inner constant to 0
        inner_real[0] = compute_wp_dtype(0)

        p_intv = interval_t(outer_intv[0], outer_intv[1])

        # 2. Compute real output coefficients (degrees 0..N-1)
        # Monomial storage follows grlex (see ``dim_degree_to_exponents_cache``):
        # position 0 is the constant term; positions 1..dim store the
        # DEGREE-1 monomials in REVERSE variable order — position 1 holds the
        # coefficient of δ_dim, ..., position dim holds δ_1.
        # The exp-tuple convention is natural (exps[j] is the exponent of
        # δ_{j+1}), so to multiply by c_{j+1}'s coefficient we index at
        # ``inner_real[dim - j]`` (not ``j + 1``).
        result_real = result_real_t()
        for m in range(wp.static(num_real_out)):
            if wp.static(mono_degrees[m] == 0):
                result_real[0] = outer_real[0]
            else:
                prod = compute_wp_dtype(1.0)
                for j in range(wp.static(dim)):
                    if wp.static(exps_static[m][j] == 1):
                        prod = prod * inner_real[wp.static(dim - j)]
                    elif wp.static(exps_static[m][j] == 2):
                        c = inner_real[wp.static(dim - j)]
                        prod = prod * c * c
                    elif wp.static(exps_static[m][j] >= 3):
                        c = inner_real[wp.static(dim - j)]
                        prod = prod * c * c * c
                scalar = compute_wp_dtype(wp.static(mono_mcs[m])) * prod
                result_real[wp.static(m)] = outer_real[wp.static(mono_degrees[m])] * scalar

        # 3. Compute interval output coefficients (degree N)
        result_intv = result_intv_t()
        for m in range(wp.static(num_intv_out)):
            prod = compute_wp_dtype(1.0)
            for j in range(wp.static(dim)):
                if wp.static(exps_static[num_real_out + m][j] == 1):
                    prod = prod * inner_real[wp.static(dim - j)]
                elif wp.static(exps_static[num_real_out + m][j] == 2):
                    c = inner_real[wp.static(dim - j)]
                    prod = prod * c * c
                elif wp.static(exps_static[num_real_out + m][j] >= 3):
                    c = inner_real[wp.static(dim - j)]
                    prod = prod * c * c * c
            scalar = compute_wp_dtype(wp.static(mono_mcs[num_real_out + m])) * prod
            intv = interval_mul_si(scalar, p_intv)
            result_intv[wp.static(2 * m)] = intv[0]
            result_intv[wp.static(2 * m + 1)] = intv[1]

        if wp.static(debug_kernel_flag):
            wp.printf(
                "tid=%d result_real[0]=%f intv[0]=[%f,%f]\n",
                tid,
                float(result_real[0]),
                float(result_intv[0]),
                float(result_intv[1]),
            )

        # 4. Store results
        write_result_real(result_real_io, result_real, tid)
        write_result_intv_l(result_intv_l_io, result_intv, tid)
        write_result_intv_u(result_intv_u_io, result_intv, tid)

    return wrap_ffi(
        compose_kernel,
        data_shape,
        ["result_real_io", "result_intv_l_io", "result_intv_u_io"],
        return_jax_ffi_flag,
    )
