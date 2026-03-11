import jax
import jax.numpy as jnp
import numpy as np
import time
import warp as wp
from warp.jax_experimental.ffi import jax_kernel
from typing import Union, Tuple, Any

from jnp_bounds.warp_kernels.utils.types import dtype_to_vec2_map
from jnp_bounds.warp_kernels.utils.misc import ndim_array_from_shape_dtype
from jnp_bounds.warp_kernels.utils.array_io import ArrayAccessor
from jnp_bounds.warp_kernels.interval_arithmetic import IntervalArithmetic

from jnp_bounds.utils.degree_reduction import degree_reduction_cache
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache
from jnp_bounds.utils.integer_power import integer_power_helper_cache


def kernel_compose_degree2_polynomials(data_shape: Tuple[int, ...], jnp_dtype, dim: int, 
                                       return_jax_ffi_flag: bool = True,
                                       debug_compute_flag: bool = False,
                                       debug_kernel_flag: bool = False,
                                       debug_read_flag: bool = False,
                                       debug_write_flag: bool = False,
                                       **kwargs):
    """
    Computes the composition of two mixed interval polynomials of degree 2 using Warp.
    
    The composition result = outer_poly(inner_poly) is computed for an arbitrary batch shape.
    Supports data_shape = (), (batch_size,), (batch_size1, batch_size2).
    
    Polynomial Logic:
    - Degree 0 & 1: Real coefficients.
    - Degree 2: Interval coefficients.
    - Inner polynomial's constant term is assumed to be zero (pre-processed by caller).
    
    Optimization Strategy:
    - Register-based buffers: Minimizes DRAM/L1 traffic by keeping coefficients in thread-local storage.
    - Grouped Task Expansion: Aggregates multinomial terms by target coefficient and trust region scaling.
    - Flat 1D Launch: Simplifies thread indexing across different batch ranks.
    
    Args:
        data_shape: Batch dimensions shape (e.g., (), (1024,), (32, 32)).
        jnp_dtype: JAX data type (e.g., jnp.float32).
        dim: Dimension of the polynomial input space.
        return_jax_ffi_flag: If True, returns a JAX FFI wrapper; otherwise returns the raw Warp kernel.
        debug_read_flag: Enables verbose printing for data loading.
        debug_write_flag: Enables verbose printing for data storing.
        debug_compute_flag: Enables verbose printing for intermediate calculations.
        
    Returns:
        The JAX FFI kernel or Warp kernel object depending on return_jax_ffi_flag.
    """
    wp_dtype = wp.dtype_from_jax(jnp_dtype)
    batch_ndim = len(data_shape)
    ndim_jaxarrays = batch_ndim + 1  # +1 for the coefficient dimension
    wp_ndarray_t = ndim_array_from_shape_dtype(ndim_jaxarrays, wp_dtype)
    interval_t = dtype_to_vec2_map[wp_dtype]

    num_real_inner_coeffs = dim_degree_to_coeff_len_cache[(dim, 1)]
    num_total_inner_coeffs = dim_degree_to_coeff_len_cache[(dim, 2)]
    num_interval_inner_coeffs = num_total_inner_coeffs - num_real_inner_coeffs

    # Total batch size for unified 1D launch
    total_batch_size = 1
    for s in data_shape: total_batch_size *= s

    # --- Metadata Preparation (Grouped Execution Graph) ---
    k_vec_all, _, inner_prod_target_indices, multinomial_coeffs_all = integer_power_helper_cache.static[(dim, 2, 2)]
    _, trust_region_expansion_rules = degree_reduction_cache.static[(dim, 4, 2)]
    
    # Determine if we should cast metadata to int or float based on target dtype
    is_integer_target = jnp.issubdtype(jnp_dtype, jnp.integer)
    py_cast = int if is_integer_target else float

    # constant term index 0 is always 0 since inner constant is 0
    active_multinomial_indices = [i for i, k in enumerate(k_vec_all) if k[0] == 0]
    prod_to_active_map = {c: [i for i, v in enumerate([inner_prod_target_indices[j] for j in active_multinomial_indices]) if v == c] 
                         for c in set([inner_prod_target_indices[j] for j in active_multinomial_indices])}

    grouped_tasks = {}
    for rule in trust_region_expansion_rules:
        target_id = int(rule[0] - num_real_inner_coeffs)
        for i in range(len(rule[1])):
            rule_prod_id = rule[1][i]
            trust_region_z_exponents = tuple(int(x) for x in rule[2][i])
            task_key = (target_id, trust_region_z_exponents)
            
            if task_key not in grouped_tasks:
                grouped_tasks[task_key] = []
            
            for k_idx in prod_to_active_map.get(rule_prod_id, []):
                grouped_tasks[task_key].append({
                    "inner_exponents": k_vec_all[active_multinomial_indices[k_idx]], 
                    "coeff": py_cast(multinomial_coeffs_all[active_multinomial_indices[k_idx]])
                })

    task_target_indices = []
    task_tr_exponents_flat = []
    task_multinomial_coeffs = []
    task_inner_exponents_flat = []
    task_start_offsets = [0]
    
    for (target, z_exps), terms in grouped_tasks.items():
        if not terms: continue
        task_target_indices.append(target)
        task_tr_exponents_flat.extend(z_exps)
        for term in terms: 
            task_multinomial_coeffs.append(term["coeff"])
            task_inner_exponents_flat.extend(term["inner_exponents"][1:])
        task_start_offsets.append(len(task_multinomial_coeffs))

    NUM_TASKS = len(task_target_indices)
    INNER_COEFF_LEN_MINUS_1 = num_total_inner_coeffs - 1

    # --- Standardized IO Setup ---
    accessor_real_inner = ArrayAccessor(ndim_jaxarrays, num_real_inner_coeffs, (num_real_inner_coeffs,), wp_dtype, data_shape, print_debug=debug_read_flag or debug_write_flag)
    accessor_intv_inner = ArrayAccessor(ndim_jaxarrays, num_interval_inner_coeffs, (num_interval_inner_coeffs*2,), wp_dtype, data_shape, print_debug=debug_read_flag or debug_write_flag)
    accessor_real_outer = ArrayAccessor(ndim_jaxarrays, 2, (2,), wp_dtype, data_shape, print_debug=debug_read_flag)
    accessor_intv_outer = ArrayAccessor(ndim_jaxarrays, 1, (2,), wp_dtype, data_shape, print_debug=debug_read_flag)
    
    read_real_inner = accessor_real_inner.reader(1, 0, 1, 0)
    read_intv_lower = accessor_intv_inner.reader(1, 0, 2, 0)
    read_intv_upper = accessor_intv_inner.reader(1, 0, 2, 1)
    write_real_inner = accessor_real_inner.writer(1, 0, 1, 0)
    write_intv_lower = accessor_intv_inner.writer(1, 0, 2, 0)
    write_intv_upper = accessor_intv_inner.writer(1, 0, 2, 1)
    read_real_outer = accessor_real_outer.reader(1, 0, 1, 0)
    read_intv_lower_outer = accessor_intv_outer.reader(1, 0, 2, 0)
    read_intv_upper_outer = accessor_intv_outer.reader(1, 0, 2, 1)

    # --- Thread-Local Types (Registers) ---
    tr_vector_t = wp.types.vector(length=2*dim, dtype=wp_dtype)
    inner_coeffs_real_t = wp.types.vector(length=num_real_inner_coeffs, dtype=wp_dtype)
    inner_coeffs_intv_t = wp.types.vector(length=num_interval_inner_coeffs * 2, dtype=wp_dtype)
    outer_coeffs_real_t = wp.types.vector(length=2, dtype=wp_dtype)
    outer_coeffs_intv_t = wp.types.vector(length=2, dtype=wp_dtype)
    result_real_t = wp.types.vector(length=num_real_inner_coeffs, dtype=wp_dtype)
    result_intv_t = wp.types.vector(length=num_interval_inner_coeffs * 2, dtype=wp_dtype)

    # --- Interval Arithmetic Primitives ---
    ia = IntervalArithmetic(wp_dtype)
    interval_mul_si = ia.mul_si
    interval_mul_ii = ia.mul_ii
    interval_square_i = ia.square_i

    @wp.kernel(enable_backward=False)
    def compose_kernel(
        tr_lower: wp.array1d(dtype=wp_dtype), tr_upper: wp.array1d(dtype=wp_dtype),
        outer_real_coeffs_in: wp_ndarray_t, 
        outer_intv_lower_in: wp_ndarray_t, outer_intv_upper_in: wp_ndarray_t,
        inner_real_coeffs_io: wp_ndarray_t, 
        inner_intv_lower_io: wp_ndarray_t, inner_intv_upper_io: wp_ndarray_t,
    ):
        tid = wp.tid() # Unified 1D thread ID
        
        # 1. Load Trust Region Monomial Bases
        tr_bases = tr_vector_t()
        for d in range(wp.static(dim)):
            tr_bases[wp.static(2*d)] = tr_lower[wp.static(d)]
            tr_bases[wp.static(2*d+1)] = tr_upper[wp.static(d)]

        # 2. Universal Batch Loading via Accessors
        outer_coeffs_real = outer_coeffs_real_t()
        inner_coeffs_real = inner_coeffs_real_t()
        inner_coeffs_intv = inner_coeffs_intv_t()
        outer_coeffs_intv = outer_coeffs_intv_t()
        
        outer_coeffs_real = read_real_outer(outer_real_coeffs_in, outer_coeffs_real, tid)
        outer_coeffs_intv = read_intv_lower_outer(outer_intv_lower_in, outer_coeffs_intv, tid)
        outer_coeffs_intv = read_intv_upper_outer(outer_intv_upper_in, outer_coeffs_intv, tid)
        inner_coeffs_real = read_real_inner(inner_real_coeffs_io, inner_coeffs_real, tid)
        inner_coeffs_intv = read_intv_lower(inner_intv_lower_io, inner_coeffs_intv, tid)
        inner_coeffs_intv = read_intv_upper(inner_intv_upper_io, inner_coeffs_intv, tid)

        # Constant term inner forced to 0
        p0_outer, p1_outer = outer_coeffs_real[0], outer_coeffs_real[1]
        p2_outer = interval_t(outer_coeffs_intv[0], outer_coeffs_intv[1])
        inner_coeffs_real[0] = wp_dtype(0)

        # Debug Trace for IO
        if wp.static(debug_kernel_flag):
            if wp.static(is_integer_target):
                wp.printf("Kernel[tid=%d] Loaded P0=%d, P1=%d, P2=[%d, %d]\n", tid, int(p0_outer), int(p1_outer), int(p2_outer[0]), int(p2_outer[1]))
            else:
                wp.printf("Kernel[tid=%d] Loaded P0=%f, P1=%f, P2=[%f, %f]\n", tid, float(p0_outer), float(p1_outer), p2_outer[0], p2_outer[1])

        # 3. Accumulate Degree 0 & 1 Contribution (from Outer P0 and P1 * Inner)
        result_real = result_real_t()
        result_real[0] = p0_outer
        for i in range(wp.static(1), wp.static(num_real_inner_coeffs)):
            result_real[wp.static(i)] = p1_outer * inner_coeffs_real[wp.static(i)]

        result_intv = result_intv_t()
        for i in range(wp.static(num_interval_inner_coeffs)):
            l, u = inner_coeffs_intv[wp.static(2*i)], inner_coeffs_intv[wp.static(2*i+1)]
            v1, v2 = p1_outer*l, p1_outer*u
            result_intv[wp.static(2*i)] = wp.min(v1, v2)
            result_intv[wp.static(2*i+1)] = wp.max(v1, v2)

        # 4. Process Degree 2 Task Graph (from Outer P2 * (Inner)^2 Enclosed)
        for t in range(wp.static(NUM_TASKS)):
            acc_l, acc_u = wp_dtype(0), wp_dtype(0)
            
            # Loop over multinomial terms for this task-group
            for term_idx in range(wp.static(task_start_offsets[t]), wp.static(task_start_offsets[t+1])):
                mult_coeff = wp_dtype(wp.static(task_multinomial_coeffs[term_idx]))
                prod_enclosure = interval_t(wp_dtype(1), wp_dtype(1))
                
                # INLINE Inner Product Calculation
                for j in range(wp.static(INNER_COEFF_LEN_MINUS_1)):
                    exp = wp.static(task_inner_exponents_flat[term_idx * INNER_COEFF_LEN_MINUS_1 + j])
                    if wp.static(exp > 0):
                        base_idx = wp.static(j + 1)
                        if wp.static(base_idx < num_real_inner_coeffs):
                            val_real = inner_coeffs_real[wp.static(base_idx)]
                            prod_enclosure = interval_mul_si(val_real if wp.static(exp==1) else val_real * val_real, prod_enclosure)
                        else:
                            mapped_idx = wp.static(base_idx - num_real_inner_coeffs)
                            val_intv = interval_t(inner_coeffs_intv[wp.static(2*mapped_idx)], inner_coeffs_intv[wp.static(2*mapped_idx+1)])
                            prod_enclosure = interval_mul_ii(prod_enclosure, val_intv if wp.static(exp==1) else interval_square_i(val_intv))
                
                # Accumulate the product scaled by the multinomial coefficient
                if wp.static(task_multinomial_coeffs[term_idx] >= 0.0):
                    acc_l += prod_enclosure[0] * mult_coeff
                    acc_u += prod_enclosure[1] * mult_coeff
                else:
                    acc_l += prod_enclosure[1] * mult_coeff
                    acc_u += prod_enclosure[0] * mult_coeff

            # Final Task Scaling: P2_Outer * Task_Sum * TrustRegion_Monomial
            task_total = interval_t(acc_l, acc_u)
            task_enclosure = interval_mul_ii(p2_outer, task_total)

            for d in range(wp.static(dim)):
                z_exp = wp.static(task_tr_exponents_flat[t * dim + d])
                if wp.static(z_exp == 1): 
                    task_enclosure = interval_mul_ii(task_enclosure, interval_t(tr_bases[wp.static(2*d)], tr_bases[wp.static(2*d+1)]))
                elif wp.static(z_exp == 2):
                    z_intv = interval_t(tr_bases[wp.static(2*d)], tr_bases[wp.static(2*d+1)])
                    task_enclosure = interval_mul_ii(task_enclosure, interval_square_i(z_intv))
            
            # Store into target Interval coefficient
            target_idx = wp.static(task_target_indices[t])
            result_intv[wp.static(2*target_idx)] += task_enclosure[0]
            result_intv[wp.static(2*target_idx+1)] += task_enclosure[1]

            if wp.static(debug_compute_flag):
                 if wp.static(is_integer_target):
                     wp.printf("Kernel[tid=%d] Task %d -> Target %d, Result [%d, %d]\n", tid, t, target_idx, int(task_enclosure[0]), int(task_enclosure[1]))
                 else:
                     wp.printf("Kernel[tid=%d] Task %d -> Target %d, Result [%f, %f]\n", tid, t, target_idx, float(task_enclosure[0]), float(task_enclosure[1]))

        # 5. Universal Batch Storage
        write_real_inner(inner_real_coeffs_io, result_real, tid)
        write_intv_lower(inner_intv_lower_io, result_intv, tid)
        write_intv_upper(inner_intv_upper_io, result_intv, tid)

    if return_jax_ffi_flag:
        return jax_kernel(compose_kernel, launch_dims=data_shape, vmap_method='broadcast_all', 
                          num_outputs=3, in_out_argnames=['inner_real_coeffs_io','inner_intv_lower_io','inner_intv_upper_io'])
    return compose_kernel