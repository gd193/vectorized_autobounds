"""K_A: fused affine + Group-A (inner-deg-1) compose.

Used for the first hidden layer of the swish MLP, where the upstream
enclosure is the identity polynomial (degree 1, no intervals). After the
affine the output is still degree 1 (linear transform of linear poly);
the swish compose then lifts it to degree 2.

Per thread (one output feature for one batch element):
    1. Plain affine accumulation in registers (no intervals — input is
       all-real).
    2. arg_range via the degree-1 formula.
    3. Primitive swish enclosure at `x0`, over `[arg_lo, arg_hi]`.
    4. Group-A compose (multinomial expansion on degree-1 inner).
    5. Write degree-2 enclosure.

Parallelism: 2D launch ``(batch_size, d_out)``.
"""

import warp as wp

from jnp_bounds.elementwise_functions import FUNCTION_NAME_MAP
from jnp_bounds.utils.dim_degree_coefficients import (
    dim_degree_to_coeff_len_cache,
)
from jnp_bounds.warp_kernels.interval_arithmetic import IntervalArithmetic
from jnp_bounds.warp_kernels.utils.task_metadata import compute_monomial_metadata
from jnp_bounds.warp_kernels.utils.types import dtype_to_vec2_map


def build_fused_affine_compose_inner_deg1(
    batch_size: int,
    d_in: int,
    d_out: int,
    jnp_dtype,
    dim: int,
    function_index: int,
    return_jax_ffi_flag: bool = True,
    **kwargs,
):
    """Build and return the fused affine + Group-A compose kernel."""
    outer_degree = 2  # fixed for the neural-field use case
    wp_dtype = wp.dtype_from_jax(jnp_dtype)
    interval_t = dtype_to_vec2_map[wp_dtype]

    # For Group A, the "inner polynomial" after affine has 1 constant +
    # `dim` linear terms = (1 + dim) real coefficients.
    num_inner = 1 + dim
    num_real_out = dim_degree_to_coeff_len_cache[(dim, outer_degree - 1)]
    num_total_out = dim_degree_to_coeff_len_cache[(dim, outer_degree)]
    num_intv_out = num_total_out - num_real_out

    # `num_real_in` = the number of real coeffs the *upstream* enclosure
    # carries. For the identity polynomial at dim=3, this is 4 (1 + dim).
    NUM_REAL_IN = 1 + dim

    assert num_inner == NUM_REAL_IN  # affine preserves the num-coeff count

    # Monomial metadata (build-time)
    mono_degrees, mono_mcs, exps_static = compute_monomial_metadata(dim, outer_degree)

    # Register types
    real_vec_t = wp.types.vector(length=NUM_REAL_IN, dtype=wp_dtype)
    result_real_t = wp.types.vector(length=num_real_out, dtype=wp_dtype)
    result_intv_t = wp.types.vector(length=num_intv_out * 2, dtype=wp_dtype)
    enc_result_t = wp.types.vector(length=outer_degree + 2, dtype=wp_dtype)
    tr_vector_t = wp.types.vector(length=2 * dim, dtype=wp_dtype)

    D_IN = d_in

    ia = IntervalArithmetic(wp_dtype)
    interval_mul_si = ia.mul_si

    from jnp_bounds.warp_kernels.enclosures.elementwise_enclosures import (
        get_elementwise_enclosures,
    )
    enclosure_registry = get_elementwise_enclosures(wp_dtype, degree=outer_degree)
    if function_index not in enclosure_registry:
        raise ValueError(f"Unsupported function index: {function_index}")
    target_fn = enclosure_registry[function_index]

    @wp.func
    def compute_enclosure(
        x0: wp_dtype, arg_l: wp_dtype, arg_u: wp_dtype
    ) -> enc_result_t:
        enc = target_fn(x0, arg_l, arg_u)
        result = enc_result_t()
        result[0] = enc.p0
        result[1] = enc.p1
        result[2] = enc.p2_l
        result[3] = enc.p2_u
        return result

    @wp.kernel(enable_backward=False)
    def fused_affine_compose_inner_deg1_kernel(
        x_real:   wp.array3d(dtype=wp_dtype),   # (num_real_in=1+dim, B, d_in)
        W:        wp.array2d(dtype=wp_dtype),   # (d_in, d_out)
        bias:     wp.array1d(dtype=wp_dtype),   # (d_out,)
        tr_lower: wp.array1d(dtype=wp_dtype),   # (dim,)
        tr_upper: wp.array1d(dtype=wp_dtype),   # (dim,)
        d_in_r:   int,
        out_real:       wp.array3d(dtype=wp_dtype),  # (num_real_out, B, d_out)
        out_intv_lower: wp.array3d(dtype=wp_dtype),  # (num_intv_out, B, d_out)
        out_intv_upper: wp.array3d(dtype=wp_dtype),  # (num_intv_out, B, d_out)
    ):
        b_idx, j = wp.tid()

        # ---- Affine: plain real-only matmul ----
        # See the note in fused_affine_compose_degree2.py: the outer loop
        # must be runtime (not unrolled) to keep register pressure manageable.
        inner_real = real_vec_t()
        for i in range(d_in_r):
            w_ij = W[i, j]
            for k in range(wp.static(NUM_REAL_IN)):
                inner_real[k] += w_ij * x_real[k, b_idx, i]
        inner_real[0] += bias[j]

        # ---- arg_range (degree-1 formula) ----
        # Monomial storage convention: real_coeffs[k] for k=1..dim holds the
        # coefficient of variable δ_{dim - k + 1} (i.e. reverse-linear).
        # The exponent-tuple convention is natural: exp[0] = e_1 for δ_1.
        # So coefficient of variable (d+1) is at storage index `dim - d`.
        tr_bases = tr_vector_t()
        for d in range(wp.static(dim)):
            tr_bases[wp.static(2 * d)] = tr_lower[wp.static(d)]
            tr_bases[wp.static(2 * d + 1)] = tr_upper[wp.static(d)]

        x0 = inner_real[0]
        acc_l = x0
        acc_u = x0
        for d in range(wp.static(dim)):
            c = inner_real[wp.static(dim - d)]  # coefficient of δ_{d+1}
            z_l = tr_bases[wp.static(2 * d)]
            z_u = tr_bases[wp.static(2 * d + 1)]
            v1 = c * z_l
            v2 = c * z_u
            acc_l += wp.min(v1, v2)
            acc_u += wp.max(v1, v2)

        # ---- Primitive enclosure ----
        enc_raw = compute_enclosure(x0, acc_l, acc_u)
        p_intv = interval_t(
            enc_raw[wp.static(outer_degree)],
            enc_raw[wp.static(outer_degree + 1)],
        )

        # Zero the constant term for the multinomial expansion
        inner_real[0] = wp_dtype(0)

        # ---- Real output coefficients (degrees 0..N-1) ----
        # For monomial with exp_vec = (e_1, e_2, ..., e_dim), the product is
        # prod = Π_k c_k^{e_k}, where c_k (coefficient of δ_k) is stored at
        # inner_real[dim - k + 1].  Re-indexing the loop as jj = k - 1
        # (jj=0 ↔ variable δ_1), the storage position is `dim - jj`.
        result_real = result_real_t()
        for m in range(wp.static(num_real_out)):
            if wp.static(mono_degrees[m] == 0):
                result_real[0] = enc_raw[0]
            else:
                prod = wp_dtype(1.0)
                for jj in range(wp.static(dim)):
                    if wp.static(exps_static[m][jj] == 1):
                        prod = prod * inner_real[wp.static(dim - jj)]
                    elif wp.static(exps_static[m][jj] == 2):
                        c_ = inner_real[wp.static(dim - jj)]
                        prod = prod * c_ * c_
                    elif wp.static(exps_static[m][jj] >= 3):
                        c_ = inner_real[wp.static(dim - jj)]
                        prod = prod * c_ * c_ * c_
                scalar = wp_dtype(wp.static(mono_mcs[m])) * prod
                result_real[wp.static(m)] = enc_raw[wp.static(mono_degrees[m])] * scalar

        # ---- Interval output coefficients (degree N) ----
        result_intv = result_intv_t()
        for m in range(wp.static(num_intv_out)):
            prod = wp_dtype(1.0)
            for jj in range(wp.static(dim)):
                if wp.static(exps_static[num_real_out + m][jj] == 1):
                    prod = prod * inner_real[wp.static(dim - jj)]
                elif wp.static(exps_static[num_real_out + m][jj] == 2):
                    c_ = inner_real[wp.static(dim - jj)]
                    prod = prod * c_ * c_
                elif wp.static(exps_static[num_real_out + m][jj] >= 3):
                    c_ = inner_real[wp.static(dim - jj)]
                    prod = prod * c_ * c_ * c_
            scalar = wp_dtype(wp.static(mono_mcs[num_real_out + m])) * prod
            intv = interval_mul_si(scalar, p_intv)
            result_intv[wp.static(2 * m)] = intv[0]
            result_intv[wp.static(2 * m + 1)] = intv[1]

        # ---- Write results ----
        for k in range(wp.static(num_real_out)):
            out_real[k, b_idx, j] = result_real[k]
        for k in range(wp.static(num_intv_out)):
            out_intv_lower[k, b_idx, j] = result_intv[wp.static(2 * k)]
            out_intv_upper[k, b_idx, j] = result_intv[wp.static(2 * k + 1)]

    if return_jax_ffi_flag:
        from warp.jax_experimental.ffi import jax_kernel
        return jax_kernel(
            fused_affine_compose_inner_deg1_kernel,
            launch_dims=(batch_size, d_out),
            vmap_method='broadcast_all',
            num_outputs=3,
            in_out_argnames=['out_real', 'out_intv_lower', 'out_intv_upper'],
        )
    return fused_affine_compose_inner_deg1_kernel
