import jax.numpy as jnp
import warp as wp
from warp.jax_experimental.ffi import jax_kernel
from typing import Union, Tuple

from jnp_bounds.warp_kernels.utils.types import dtype_to_vec2_map
from jnp_bounds.warp_kernels.interval_arithmetic import IntervalArithmetic as wp_IA
from jnp_bounds.warp_kernels.utils.array_io import Array1dReaderWriter, ArrayAccessor
from jnp_bounds.warp_kernels.utils.misc import get_stride, ndim_array_from_shape_dtype
from jnp_bounds.warp_kernels.mixed_polynomial_kernels import polynomial_coeffs_sanity_check

from jnp_bounds.utils.degree_reduction import degree_reduction_cache
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache
from jnp_bounds.utils.integer_power import integer_power_helper_cache



def kernel_compose_degree2_polynomials(data_shape: Tuple[int, ...], jnp_dtype, dim: int, 
                                       return_jax_ffi_flag: bool = True,
                                       debug_read_flag: bool = False, debug_write_flag: bool = False,
                                       debug_compute_flag: bool = False, debug_kernel_flag: bool = False,):
    """
    Computes the composition of two mixed interval polynomials of degree 2.
    Assuming coeff of degree 0 and 1 are real, and coeff of degree 2 are intervals.
    result_poly = outer_poly(inner_poly) with inner_poly[0] == 0.
    Args:
        lauch_dim (int | Tuple[int, ...]): Number of states for each batch dimension.
        jnp_dtype: JAX dtype for the polynomial coefficients.
        dim (int): Dimension of the polynomials.
        return_jax_ffi_flag (bool): If True, returns a JAX FFI kernel. If False, returns the Warp kernel.
        debug_read_flag (bool): If True, enables debug printing for reading operations.
        debug_write_flag (bool): If True, enables debug printing for writing operations.
        debug_compute_flag (bool): If True, enables debug printing for computation steps.
        debug_kernel_flag (bool): If True, enables debug printing for the kernel execution.
        
    """
    ### Configuration
    lauch_dim = (1,) if data_shape == () else data_shape
    wp_dtype = wp.dtype_from_jax(jnp_dtype)
    #stride = get_stride(lauch_dim)
    stride = 1  # assuming contiguous arrays for now
    ndim_jaxarrays = len(data_shape) + 1  # +1 for the polynomial coefficient dimension

    ### debug flags
    DEBUG_READ = wp.constant(debug_read_flag)
    DEBUG_WRITE = wp.constant(debug_write_flag)
    DEBUG_COMPUTE = wp.constant(debug_compute_flag)
    DEBUG_KERNEL = wp.constant(debug_kernel_flag)

    ### type mappings
    interval_arithmetic = wp_IA(dtype=wp_dtype)
    interval_t = dtype_to_vec2_map[wp_dtype]
    tr_interval_t = wp.types.vector(length=2*dim, dtype=wp_dtype)
    wp_ndarray_t = ndim_array_from_shape_dtype(ndim_jaxarrays, wp_dtype)
    ### Static sizes for thread local buffers
    ### Degree 2 -> degree 4 carry -> degree 2 enclosure
    N_real_outer = dim_degree_to_coeff_len_cache[(1, 1)]
    N_intv_outer = dim_degree_to_coeff_len_cache[(1, 2)] - dim_degree_to_coeff_len_cache[(1, 1)]
    N_real_inner = dim_degree_to_coeff_len_cache[(dim, 1)]
    N_intv_inner = dim_degree_to_coeff_len_cache[(dim, 2)] - dim_degree_to_coeff_len_cache[(dim, 1)]
    N_real_carry = N_real_inner
    N_intv_carry = (dim_degree_to_coeff_len_cache[(dim, 4)] - dim_degree_to_coeff_len_cache[(dim, 1)])

    ### precomputed tables for degree 2 power
    k_vecs, unique_exponents, inverse_indices, multi_coeff = integer_power_helper_cache.static[(dim, 2, 2)] #assuming degree 2 and power 2
    low_deg_indices, ind_and_exp_list = degree_reduction_cache.static[(dim, 4, 2)]

    ### Setup IO readers and writers
    in_real_outer = ArrayAccessor(ndim=ndim_jaxarrays, io_len=N_real_outer, local_buffer_shape=(N_real_outer, ), dtype=wp_dtype, print_debug=debug_read_flag)
    in_intv_outer = ArrayAccessor(ndim=ndim_jaxarrays, io_len=(N_intv_outer), local_buffer_shape=(N_intv_outer * 2, ), dtype=wp_dtype, print_debug=debug_read_flag)
    in_real_inner = ArrayAccessor(ndim=ndim_jaxarrays, io_len=N_real_inner-1, local_buffer_shape=(N_real_inner, ), dtype=wp_dtype, print_debug=debug_read_flag)
    in_intv_inner = ArrayAccessor(ndim=ndim_jaxarrays, io_len=(N_intv_inner), local_buffer_shape=(N_intv_inner * 2, ), dtype=wp_dtype, print_debug=debug_read_flag)

    out_real_result = ArrayAccessor(ndim=ndim_jaxarrays, io_len=N_real_inner, local_buffer_shape=(N_real_inner, ), dtype=wp_dtype, print_debug=debug_write_flag)
    out_intv_result = ArrayAccessor(ndim=ndim_jaxarrays, io_len=(N_intv_inner), local_buffer_shape=(N_intv_inner * 2, ), dtype=wp_dtype, print_debug=debug_write_flag)

    ### Setup strided readers and writers via closures for static variable capture
    r_real_outer_fn = in_real_outer.reader(input_stride=stride, input_start_index=0, buffer_stride=1, buffer_offset=0)
    r_intv_lower_outer_fn = in_intv_outer.reader(input_stride=stride, input_start_index=0, buffer_stride=2, buffer_offset=0)
    r_intv_upper_outer_fn = in_intv_outer.reader(input_stride=stride, input_start_index=0, buffer_stride=2, buffer_offset=1)
    r_real_inner_fn = in_real_inner.reader(input_stride=stride, input_start_index=1, buffer_stride=1, buffer_offset=1)
    r_intv_lower_inner_fn = in_intv_inner.reader(input_stride=stride, input_start_index=0, buffer_stride=2, buffer_offset=0)
    r_intv_upper_inner_fn = in_intv_inner.reader(input_stride=stride, input_start_index=0, buffer_stride=2, buffer_offset=1)

    w_real_fn = out_real_result.writer(output_stride=stride, output_start_index=0, buffer_stride=1, buffer_offset=0)
    w_intv_lower_fn = out_intv_result.writer(output_stride=stride, output_start_index=0, buffer_stride=2, buffer_offset=0)
    w_intv_upper_fn = out_intv_result.writer(output_stride=stride, output_start_index=0, buffer_stride=2, buffer_offset=1)


    @wp.func
    def add_degree_0(outer_real_coeffs: wp.fixedarray(dtype=wp_dtype, shape=(N_real_outer,)),
                     carry_real_coeffs: wp.fixedarray(dtype=wp_dtype, shape=(N_real_carry,))):
        # inner_poly^0 * outer_poly[0]
        carry_real_coeffs[0] = outer_real_coeffs[0]
        if DEBUG_COMPUTE:
            wp.printf("Adding degree 0 term: %f\n", outer_real_coeffs[0])

    @wp.func
    def add_degree_1(outer_real_coeffs: wp.fixedarray(dtype=wp_dtype, shape=(N_real_outer,)),
                     inner_real_coeffs: wp.fixedarray(dtype=wp_dtype, shape=(N_real_inner,)), 
                     inner_intv_coeffs: wp.fixedarray(dtype=wp_dtype, shape=(wp.static(N_intv_inner * 2),)),
                     carry_real_coeffs: wp.fixedarray(dtype=wp_dtype, shape=(N_real_carry,)), 
                     carry_intv_coeffs: wp.fixedarray(dtype=wp_dtype, shape=(wp.static(N_intv_carry * 2),))):
        # inner_poly^1 * outer_poly[1]
        # inner_poly[0] = 0
        coeff_outer = outer_real_coeffs[1]
        for i_kernel in range(1, wp.static(N_real_inner)):
            coeff_inner = inner_real_coeffs[wp.static(i_kernel)]
            prod = interval_arithmetic.multiply(coeff_outer, coeff_inner)
            carry_real_coeffs[wp.static(i_kernel)] = interval_arithmetic.add(carry_real_coeffs[wp.static(i_kernel)], prod)
            if DEBUG_COMPUTE:
                wp.printf("Adding degree 1 term: outer_coeff=%f, inner_coeff=%f, prod=%f, carry_real_coeffs[%d]=%f\n",
                          coeff_outer, coeff_inner, prod, wp.static(i_kernel), carry_real_coeffs[wp.static(i_kernel)])
        for i_kernel in range(0, wp.static(N_intv_inner)):
            coeff_inner_i = interval_t(inner_intv_coeffs[wp.static(i_kernel * 2)], inner_intv_coeffs[wp.static(i_kernel * 2 + 1)])
            prod_i = interval_arithmetic.multiply(coeff_outer, coeff_inner_i)
            carry_intv_coeffs[wp.static(i_kernel * 2)] = interval_arithmetic.add(carry_intv_coeffs[wp.static(i_kernel * 2)], prod_i[0])
            carry_intv_coeffs[wp.static(i_kernel * 2 + 1)] = interval_arithmetic.add(carry_intv_coeffs[wp.static(i_kernel * 2 + 1)], prod_i[1])
            if DEBUG_COMPUTE:
                wp.printf("Adding degree 1 term: outer_coeff=%f, inner_intv_coeff=[%f, %f], prod=[%f, %f], carry_intv_coeffs[%d]=[%f, %f]\n",
                          coeff_outer, coeff_inner_i[0], coeff_inner_i[1], prod_i[0], prod_i[1],
                          wp.static(i_kernel), carry_intv_coeffs[wp.static(i_kernel * 2)], carry_intv_coeffs[wp.static(i_kernel * 2 + 1)])
    
    @wp.func
    def add_degree_2(outer_intv_coeffs: wp.fixedarray(dtype=wp_dtype, shape=(wp.static(N_intv_outer * 2),)),
                     inner_real_coeffs: wp.fixedarray(dtype=wp_dtype, shape=(N_real_inner,)), 
                     inner_intv_coeffs: wp.fixedarray(dtype=wp_dtype, shape=(wp.static(N_intv_inner * 2),)),
                     carry_intv_coeffs: wp.fixedarray(dtype=wp_dtype, shape=(wp.static(N_intv_carry * 2),))):
        # inner_poly^2 * outer_poly[2]
        # inner_poly[0] = 0
        coeff_outer = interval_t(outer_intv_coeffs[0], outer_intv_coeffs[1])

        ### loop over multinomial terms generated by inner_poly^2 (k_vecs)
        for i_kernel in range(0, wp.static(len(k_vecs))):

            ### skip terms containing 0th multinomial coefficient (= 0)
            ### this includes all terms on the carry_real_coeffs so they are not considered here
            if wp.static(k_vecs[i_kernel][0] == 0):
                coeff_to_add = interval_t(wp_dtype(1), wp_dtype(1))

                ### compute product of inner coeficients
                ### skip 0. term, all kvecs have same lengths
                for j_kernel in range(1, wp.static(len(k_vecs[0]))):
                    if wp.static(k_vecs[i_kernel][j_kernel] > 0): # only consider non-zero exponents, saves multiplications by 1
                        exp = wp.static(k_vecs[i_kernel][j_kernel])

                        if wp.static(j_kernel < N_real_inner): # real coeff ^ exp
                            base = inner_real_coeffs[wp.static(j_kernel)]
                            coeff_to_add = interval_arithmetic.multiply(coeff_to_add, interval_arithmetic.pow(base, exponent=exp))
                        else: # interval coeff ^ exp
                            j_kernel_adjusted = wp.static(j_kernel - N_real_inner)
                            base_intv = interval_t(inner_intv_coeffs[wp.static(j_kernel_adjusted * 2)], inner_intv_coeffs[wp.static(j_kernel_adjusted * 2 + 1)])
                            coeff_to_add = interval_arithmetic.multiply(coeff_to_add, interval_arithmetic.pow(base_intv, exponent=exp))
                
                ### multiply by multinomial coefficient
                m_coeff = wp_dtype(wp.static(multi_coeff[i_kernel]))
                coeff_to_add = interval_arithmetic.multiply(coeff_to_add, m_coeff)

                ### multiply by outer poly coefficient and accumulate into carry buffer
                prod = interval_arithmetic.multiply(coeff_outer, coeff_to_add)
                inverse_index_adj = wp.static(inverse_indices[i_kernel] - N_real_carry)
                carry_intv_coeffs[inverse_index_adj * 2] = interval_arithmetic.add(carry_intv_coeffs[inverse_index_adj * 2], prod[0])
                carry_intv_coeffs[inverse_index_adj * 2 + 1] = interval_arithmetic.add(carry_intv_coeffs[inverse_index_adj * 2 + 1], prod[1])
                if DEBUG_COMPUTE:
                    wp.printf("Adding degree 2 term: outer_intv_coeff=[%f, %f], coeff_to_add=[%f, %f], prod=[%f, %f], carry_intv_coeffs[%d]=[%f, %f]\n",
                              coeff_outer[0], coeff_outer[1],
                              coeff_to_add[0], coeff_to_add[1],
                              prod[0], prod[1],
                              inverse_index_adj,
                              carry_intv_coeffs[inverse_index_adj * 2],
                              carry_intv_coeffs[inverse_index_adj * 2 + 1])
    
    @wp.func
    def enclose_in_trust_region(trust_region: wp.fixedarray(dtype=wp_dtype, shape=(wp.static(2 * dim))),
                                carry_intv_coeffs: wp.fixedarray(dtype=wp_dtype, shape=(wp.static(N_intv_carry * 2),)),
                                inner_intv_coeffs: wp.fixedarray(dtype=wp_dtype, shape=(wp.static(N_intv_inner * 2),))):
        
        ### precompute powers of trust region intervals
        tr_pow_table = wp.zeros(dtype=wp_dtype, shape=(dim, 3, 2))  # dim x (max exponent + 1) x (lower, upper)
        for dimension in range(0, wp.static(dim)):
            z_intv = interval_t(trust_region[wp.static(2*dimension)], trust_region[wp.static(2*dimension + 1)])
            ### pow 0
            tr_pow_table[wp.static(dimension), 0, 0] = wp_dtype(1)
            tr_pow_table[wp.static(dimension), 0, 1] = wp_dtype(1)
            ### pow 1
            tr_pow_table[wp.static(dimension), 1, 0] = z_intv[0]
            tr_pow_table[wp.static(dimension), 1, 1] = z_intv[1]
            ### pow 2
            z_squared = interval_arithmetic.pow(z_intv, exponent=wp.int32(2))
            tr_pow_table[wp.static(dimension), 2, 0] = z_squared[0]
            tr_pow_table[wp.static(dimension), 2, 1] = z_squared[1]

        for i_kernel in range(0, wp.static(len(ind_and_exp_list))):
            # location_of_coeff, indices, exps = ind_and_exp_list[i]
            adjusted_location = wp.static(ind_and_exp_list[i_kernel][0] - N_real_inner)
            
            enclosed_coeff = interval_t(wp_dtype(0), wp_dtype(0))
            for j_kernel in range(0, wp.static(len(ind_and_exp_list[i_kernel][2]))):
                adjusted_index = wp.static(ind_and_exp_list[i_kernel][1][j_kernel] - N_real_inner)
                coeff_to_enclose = interval_t(carry_intv_coeffs[wp.static(adjusted_index * 2)], carry_intv_coeffs[wp.static(adjusted_index * 2 + 1)])
                z_to_the_exps = interval_t(wp_dtype(1), wp_dtype(1))
                for dimension in range(0, wp.static(dim)):
                    #z_d = interval_t(trust_region[wp.static(2*dimension)], trust_region[wp.static(2*dimension + 1)])
                    #z_to_the_exp_d = interval_arithmetic.pow(z_d, exponent=wp.static(ind_and_exp_list[i_kernel][2][j_kernel][dimension]))
                    exp_d = wp.static(ind_and_exp_list[i_kernel][2][j_kernel][dimension])
                    z_to_the_exp_d = interval_t(tr_pow_table[wp.static(dimension), exp_d, 0], tr_pow_table[wp.static(dimension), exp_d, 1])
                    z_to_the_exps = interval_arithmetic.multiply(z_to_the_exps, z_to_the_exp_d)
                term = interval_arithmetic.multiply(z_to_the_exps, coeff_to_enclose)
                enclosed_coeff = interval_arithmetic.add(enclosed_coeff, term)

            ### store enclosed coeff into inner_intv_coeffs
            inner_intv_coeffs[wp.static(adjusted_location * 2)] = enclosed_coeff[0]
            inner_intv_coeffs[wp.static(adjusted_location * 2 + 1)] = enclosed_coeff[1]


    @wp.kernel
    def compose_kernel(
        ### kernel inputs
        trust_region_lower: wp.array1d(dtype=wp_dtype),
        trust_region_upper: wp.array1d(dtype=wp_dtype),
        ### input arrays
        outer_real_coeffs_in: wp_ndarray_t,
        outer_intv_lower_in: wp_ndarray_t,
        outer_intv_upper_in: wp_ndarray_t,
        ### input output arrays
        inner_real_coeffs_io: wp_ndarray_t,
        inner_intv_lower_io: wp_ndarray_t,
        inner_intv_upper_io: wp_ndarray_t,
        ### output arrays
        #real_coeffs_out: wp.array1d(dtype=wp_dtype),
        #intv_lower_out: wp.array1d(dtype=wp_dtype),
        #intv_upper_out: wp.array1d(dtype=wp_dtype),
    ):
        ### local variables
        tid = wp.tid()
        outer_real_coeffs = wp.zeros(dtype=wp_dtype, shape=(N_real_outer,))
        outer_intv_coeffs = wp.zeros(dtype=wp_dtype, shape=(wp.static(N_intv_outer * 2),))
        inner_real_coeffs = wp.zeros(dtype=wp_dtype, shape=(N_real_inner,))
        inner_intv_coeffs = wp.zeros(dtype=wp_dtype, shape=(wp.static(N_intv_inner * 2),))
        carry_real_coeffs = wp.zeros(dtype=wp_dtype, shape=(N_real_carry,))
        carry_intv_coeffs = wp.zeros(dtype=wp_dtype, shape=(wp.static(N_intv_carry * 2),))
        trust_region = wp.zeros(dtype=wp_dtype, shape=(wp.static(2*dim),))

        for dimension in range(0, wp.static(dim)):
            trust_region[wp.static(2*dimension)] = trust_region_lower[wp.static(dimension)]
            trust_region[wp.static(2*dimension + 1)] = trust_region_upper[wp.static(dimension)]

        ### load inputs
        r_real_outer_fn(outer_real_coeffs_in, outer_real_coeffs, tid)
        r_intv_lower_outer_fn(outer_intv_lower_in, outer_intv_coeffs, tid)
        r_intv_upper_outer_fn(outer_intv_upper_in, outer_intv_coeffs, tid)

        r_real_inner_fn(inner_real_coeffs_io, inner_real_coeffs, tid)
        r_intv_lower_inner_fn(inner_intv_lower_io, inner_intv_coeffs, tid)
        r_intv_upper_inner_fn(inner_intv_upper_io, inner_intv_coeffs, tid)
        #inner_real_coeffs[0] = wp_dtype(0)  # set degree 0 coeff to 0
        
        if DEBUG_KERNEL:
            wp.printf("Thread %d:\n", tid)
            wp.printf("Trust region loaded: [")
            for dimension in range(0, wp.static(dim)):
                wp.printf("[%f, %f], ", trust_region[wp.static(2*dimension)], trust_region[wp.static(2*dimension + 1)])
            wp.printf("]\n")
            wp.printf("Outer coeffs loaded: real=[")
            for i_kernel in range(0, wp.static(N_real_outer)):
                wp.printf("%f, ", outer_real_coeffs[wp.static(i_kernel)])
            wp.printf("], intv=[")
            for i_kernel in range(0, wp.static(N_intv_outer)):
                wp.printf("[%f, %f], ", outer_intv_coeffs[wp.static(i_kernel * 2)], outer_intv_coeffs[wp.static(i_kernel * 2 + 1)])
            wp.printf("]\n")
            wp.printf("Inner coeffs loaded: real=[")
            for i_kernel in range(0, wp.static(N_real_inner)):
                wp.printf("%f, ", inner_real_coeffs[wp.static(i_kernel)])
            wp.printf("], intv=[")
            for i_kernel in range(0, wp.static(N_intv_inner)):
                wp.printf("[%f, %f], ", inner_intv_coeffs[wp.static(i_kernel * 2)], inner_intv_coeffs[wp.static(i_kernel * 2 + 1)])
            wp.printf("]\n")

        ### kernel body : P(Q(x)) = P_0 + P_1*Q(x) + P_2*Q(x)^2
        add_degree_0(outer_real_coeffs, carry_real_coeffs)
        add_degree_1(outer_real_coeffs, inner_real_coeffs, inner_intv_coeffs, carry_real_coeffs, carry_intv_coeffs)
        add_degree_2(outer_intv_coeffs, inner_real_coeffs, inner_intv_coeffs, carry_intv_coeffs)
        
        if DEBUG_KERNEL:
            wp.printf("Carry real coeffs: [")
            for i_kernel in range(0, wp.static(N_real_carry)):
                wp.printf("%f, ", carry_real_coeffs[wp.static(i_kernel)])
            wp.printf("]\n")
            wp.printf("Carry intv coeffs: [")
            for i_kernel in range(0, wp.static(N_intv_carry)):
                wp.printf("[%f, %f], ", carry_intv_coeffs[wp.static(i_kernel * 2)], carry_intv_coeffs[wp.static(i_kernel * 2 + 1)])
            wp.printf("]\n")
        ### Enclose / Reduce
        ### Bounds the high-order terms in carry_intv and writes them into inner_intv (which acts as result buffer)
        ##### WARNING #####: overwriting inner coeffs to store final result intervals
        enclose_in_trust_region(trust_region, carry_intv_coeffs, inner_intv_coeffs)
        
        if DEBUG_KERNEL:
            wp.printf("Final result intv coeffs: [")
            for i_kernel in range(0, wp.static(N_intv_inner)):
                wp.printf("[%f, %f], ", inner_intv_coeffs[wp.static(i_kernel * 2)], inner_intv_coeffs[wp.static(i_kernel * 2 + 1)])
            wp.printf("]\n")

        # ### write outputs
        w_real_fn(inner_real_coeffs_io, carry_real_coeffs, tid)
        w_intv_lower_fn(inner_intv_lower_io, inner_intv_coeffs, tid)
        w_intv_upper_fn(inner_intv_upper_io, inner_intv_coeffs, tid)
    
    if return_jax_ffi_flag:
        return jax_kernel(compose_kernel,
                        launch_dims=lauch_dim,
                        vmap_method='broadcast_all', num_outputs=3,
                        # output_dims={
                        #     'real_coeffs_out': stride*N_real_inner,
                        #     'intv_lower_out': stride*N_intv_inner,
                        #     'intv_upper_out': stride*N_intv_inner
                        # }
                        in_out_argnames=[
                            'inner_real_coeffs_io',
                            'inner_intv_lower_io',
                            'inner_intv_upper_io'
                        ]
                    )
    else:
        return compose_kernel