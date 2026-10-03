"""
Fused elementwise enclosure + linear inner polynomial composition using Warp.

Group A fused: compute deg-N Taylor enclosure and compose with deg-1
inner polynomial in a single kernel launch. Parameterized by outer_degree (2 or 3).

Inner polynomial: I(z) = c0 + sum_i c1_i z_i (all real, c0 used for enclosure then forced to 0)
Enclosure: deg-N Taylor enclosure (computed internally from x0 and arg_range)
Result: degree N (exact, no reduction)
  - Degrees 0..N-1: real coefficients = p_k * (multinomial * prod(c1_j^e_j))
  - Degree N: interval = [pN_l, pN_u] * (multinomial * prod(c1_j^e_j))
"""

import warp as wp

from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache
from jnp_bounds.warp_kernels.interval_arithmetic import IntervalArithmetic
from jnp_bounds.warp_kernels.utils.coeff_io import create_mixed_coeff_io, create_real_coeff_io
from jnp_bounds.warp_kernels.utils.misc import ndim_array_from_shape_dtype, wrap_ffi
from jnp_bounds.warp_kernels.utils.task_metadata import compute_monomial_metadata
from jnp_bounds.warp_kernels.utils.types import dtype_to_vec2_map


def kernel_fused_elementwise_compose_inner_deg1(
    data_shape: tuple[int, ...],
    jnp_dtype,
    dim: int,
    outer_degree: int,
    function_index: int,
    return_jax_ffi_flag: bool = True,
    compute_dtype=None,
    enclosure_factory=None,
    **kwargs,
):
    """
    Fused kernel: compute elementwise enclosure + compose with linear inner.

    Args:
        data_shape: Batch dimensions.
        jnp_dtype: JAX data type (storage).
        dim: Dimension of polynomial input space.
        outer_degree: Degree of the enclosure (2 or 3).
        function_index: Index into elementwise function registry.
        return_jax_ffi_flag: If True, returns JAX FFI wrapper.
        compute_dtype: in-register / arithmetic dtype. Defaults to ``jnp_dtype``.
    """
    if outer_degree not in (2, 3):
        raise ValueError(f"outer_degree must be 2 or 3, got {outer_degree}")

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

    read_inner_real = inner_real_io.reader
    write_result_real, write_result_intv_l, write_result_intv_u = (
        result_io.write_real,
        result_io.write_intv_l,
        result_io.write_intv_u,
    )
    tr_vector_t = wp.types.vector(length=2 * dim, dtype=compute_wp_dtype)
    inner_real_t = inner_real_io.vec_t
    result_real_t, result_intv_t = result_io.real_t, result_io.intv_t
    # Uniform enclosure result: [p0, ..., p_{N-1}, pk_l, pk_u]
    enc_result_t = wp.types.vector(length=outer_degree + 2, dtype=compute_wp_dtype)

    ia = IntervalArithmetic(compute_wp_dtype)
    interval_mul_si = ia.mul_si

    if enclosure_factory is None:
        from jnp_bounds.warp_kernels.enclosures.elementwise_enclosures import (
            get_elementwise_enclosures,
        )

        enclosure_registry = get_elementwise_enclosures(compute_wp_dtype, degree=outer_degree)

        if function_index not in enclosure_registry:
            raise ValueError(f"Unsupported function index: {function_index}")
        target_fn = enclosure_registry[function_index]
    else:
        target_fn = enclosure_factory(compute_wp_dtype, outer_degree)

    # Wrapper normalizes enclosure result to a vector:
    #   indices 0..outer_degree-1 = real p_k
    #   indices outer_degree, outer_degree+1 = interval [pk_l, pk_u]
    if outer_degree == 2:

        @wp.func
        def compute_enclosure(
            x0: compute_wp_dtype, arg_l: compute_wp_dtype, arg_u: compute_wp_dtype
        ) -> enc_result_t:
            enc = target_fn(x0, arg_l, arg_u)
            result = enc_result_t()
            result[0] = enc.p0
            result[1] = enc.p1
            result[2] = enc.p2_l
            result[3] = enc.p2_u
            return result
    else:  # outer_degree == 3

        @wp.func
        def compute_enclosure(
            x0: compute_wp_dtype, arg_l: compute_wp_dtype, arg_u: compute_wp_dtype
        ) -> enc_result_t:
            enc = target_fn(x0, arg_l, arg_u)
            result = enc_result_t()
            result[0] = enc.p0
            result[1] = enc.p1
            result[2] = enc.p2
            result[3] = enc.p3_l
            result[4] = enc.p3_u
            return result

    @wp.kernel(enable_backward=False)
    def fused_compose_kernel(
        tr_lower: wp.array1d(dtype=storage_wp_dtype),
        tr_upper: wp.array1d(dtype=storage_wp_dtype),
        inner_real_in: wp_ndarray_t,
        result_real_io: wp_ndarray_t,
        result_intv_l_io: wp_ndarray_t,
        result_intv_u_io: wp_ndarray_t,
    ):
        tid = wp.tid()

        # Load trust region (storage dtype) into compute-dtype packed vector.
        tr_bases = tr_vector_t()
        for d in range(wp.static(dim)):
            tr_bases[wp.static(2 * d)] = compute_wp_dtype(tr_lower[wp.static(d)])
            tr_bases[wp.static(2 * d + 1)] = compute_wp_dtype(tr_upper[wp.static(d)])

        # Load inner polynomial
        inner_real = inner_real_t()
        inner_real = read_inner_real(inner_real_in, inner_real, tid)

        x0 = inner_real[0]

        # Evaluate inner polynomial range: x0 + sum_i c1_i * [z_i_l, z_i_u]
        # Coefficient of variable δ_{d+1} is stored at ``inner_real[dim - d]``
        # (grlex: positions 1..dim hold δ_dim..δ_1 in reverse).  Trust-region
        # bounds for δ_{d+1} are at ``tr_bases[2*d .. 2*d+1]`` (natural order).
        acc_l = x0
        acc_u = x0
        for d in range(wp.static(dim)):
            c = inner_real[wp.static(dim - d)]
            z_l = tr_bases[wp.static(2 * d)]
            z_u = tr_bases[wp.static(2 * d + 1)]
            v1 = c * z_l
            v2 = c * z_u
            acc_l += wp.min(v1, v2)
            acc_u += wp.max(v1, v2)

        # Compute enclosure (normalized to vector)
        enc_raw = compute_enclosure(x0, acc_l, acc_u)

        # Extract interval part: [pk_l, pk_u]
        p_intv = interval_t(enc_raw[wp.static(outer_degree)], enc_raw[wp.static(outer_degree + 1)])

        # Force inner constant to 0 for composition
        inner_real[0] = compute_wp_dtype(0)

        # Compute real output coefficients (degrees 0..N-1).
        # Use ``inner_real[dim - j]`` for variable δ_{j+1} — see the
        # comment on the arg_range loop above for the storage convention.
        result_real = result_real_t()
        for m in range(wp.static(num_real_out)):
            if wp.static(mono_degrees[m] == 0):
                result_real[0] = enc_raw[0]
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
                result_real[wp.static(m)] = enc_raw[wp.static(mono_degrees[m])] * scalar

        # Compute interval output coefficients (degree N)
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

        # Store results
        write_result_real(result_real_io, result_real, tid)
        write_result_intv_l(result_intv_l_io, result_intv, tid)
        write_result_intv_u(result_intv_u_io, result_intv, tid)

    return wrap_ffi(
        fused_compose_kernel,
        data_shape,
        ["result_real_io", "result_intv_l_io", "result_intv_u_io"],
        return_jax_ffi_flag,
    )
