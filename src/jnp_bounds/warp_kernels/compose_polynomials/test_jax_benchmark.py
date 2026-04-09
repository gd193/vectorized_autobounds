import jax
import jax.numpy as jnp
import numpy as np
import time
import os
import sys

# Setup path to include src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))

from jnp_bounds.warp_kernels.compose_polynomials.fused_elementwise_compose_degree2 import kernel_fused_elementwise_compose_degree2
from jnp_bounds.warp_kernels.compose_polynomials.degree2 import kernel_compose_degree2_polynomials
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache
from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic
from jnp_bounds.types import Interval, MixedIntervalPolynomial
from jnp_bounds.elementwise_functions import SIGMOID, SOFTPLUS, EXP, SWISH, FUNCTION_NAME_MAP
from jnp_bounds.primitive_enclosures import get_elementwise_taylor_enclosure
from jnp_bounds import mixed_polynomials_arithmetic as ipoly

def get_elementwise_fun_deg2_fused_warp(input_poly, trust_region, fused_ffi):
    # This represents the fully fused Warp-accelerated way
    r, il, iu = fused_ffi(
        trust_region.lower, trust_region.upper,
        input_poly.real_coeffs, input_poly.interval_coeffs.lower, input_poly.interval_coeffs.upper
    )
    
    return MixedIntervalPolynomial(
        real_coeffs=r,
        interval_coeffs=Interval(lower=il, upper=iu)
    )

def get_elementwise_fun_deg2_jax(ea, elemwise_enclosure_fn, input_poly, trust_region, func):
    # This represents the "old" pure JAX way
    x0 = input_poly.real_coeffs[0]
    arg_range_poly = ipoly.enclose_in_trust_region(input_poly, trust_region, max_degree=0)
    arg_range = arg_range_poly.interval_coeffs[0]
    
    elem_enclosure = jax.vmap(elemwise_enclosure_fn, in_axes=(None, 0, 0, None), out_axes=1)(func, x0, arg_range, 2)
    
    # pure JAX composition
    raw_res = ipoly.compose_polynomials(elem_enclosure, input_poly, dim_inner=ea.dim)
    return ipoly.enclose_in_trust_region(raw_res, trust_region, max_degree=2)

def get_elementwise_fun_deg2_warp(ea, elemwise_enclosure_fn, input_poly, trust_region, compose_ffi, func):
    # This represents the "new" Warp-accelerated way
    x0 = input_poly.real_coeffs[0]
    arg_range_poly = ipoly.enclose_in_trust_region(input_poly, trust_region, max_degree=0)
    arg_range = arg_range_poly.interval_coeffs[0]
    
    elem_enclosure = jax.vmap(elemwise_enclosure_fn, in_axes=(None, 0, 0, None), out_axes=1)(func, x0, arg_range, 2)
    
    # Warp FFI composition
    r, il, iu = compose_ffi(
        trust_region.lower, trust_region.upper,
        elem_enclosure.real_coeffs, elem_enclosure.interval_coeffs.lower, elem_enclosure.interval_coeffs.upper,
        input_poly.real_coeffs, input_poly.interval_coeffs.lower, input_poly.interval_coeffs.upper
    )
    
    return MixedIntervalPolynomial(
        real_coeffs=r,
        interval_coeffs=Interval(lower=il, upper=iu)
    )

def run_benchmark(dim=3, batch_size=100000, n_iters=100):
    print(f"=== Benchmark: JAX vs Warp (Compose Poly Degree 2) ===")
    print(f"DIM={dim}, BATCH_SIZE={batch_size}, ITERS={n_iters}")
    
    dtype = jnp.float32
    key = jax.random.PRNGKey(0)
    
    num_real = dim_degree_to_coeff_len_cache[(dim, 1)]
    num_total = dim_degree_to_coeff_len_cache[(dim, 2)]
    num_intv = num_total - num_real

    # Setup Trust Region
    tr = Interval(
        lower=jnp.full((dim,), -0.5, dtype=dtype),
        upper=jnp.full((dim,), 0.5, dtype=dtype)
    )
    ea = TaylorEnclosureArithmetic(max_degree=2, trust_region=tr)

    # Setup Warp FFI for composition (shared across functions)
    compose_ffi = kernel_compose_degree2_polynomials((batch_size,), dtype, dim)

    funcs_to_test = [
        (SIGMOID, "sigmoid"),
        (SOFTPLUS, "softplus"),
        (EXP, "exp"),
        (SWISH, "swish"),
    ]

    for target_func, func_name in funcs_to_test:
        print(f"\n--- Testing function: {func_name} ---")
        key, k1, k2 = jax.random.split(key, 3)
        
        # Setup Input Polynomial
        real_coeffs = jax.random.normal(k1, shape=(num_real, batch_size)) * 0.1 
        real_coeffs = real_coeffs.at[0].set(0.0) 
        
        intv_mid = jax.random.normal(k2, shape=(num_intv, batch_size)) * 0.1
        intv_half_width = jax.random.uniform(k2, shape=(num_intv, batch_size)) * 0.01
        input_poly = MixedIntervalPolynomial(
            real_coeffs=real_coeffs,
            interval_coeffs=Interval(intv_mid - intv_half_width, intv_mid + intv_half_width)
        )

        # Get Fused Warp FFI for this specific function
        fused_ffi = kernel_fused_elementwise_compose_degree2(
            (batch_size,), dtype, dim, function_index=FUNCTION_NAME_MAP[func_name]
        )

        # JIT the functions
        jax_fn = jax.jit(lambda p: get_elementwise_fun_deg2_jax(ea, get_elementwise_taylor_enclosure, p, tr, func=target_func))
        warp_fn = jax.jit(lambda p: get_elementwise_fun_deg2_warp(ea, get_elementwise_taylor_enclosure, p, tr, compose_ffi, func=target_func))
        fused_fn = jax.jit(lambda p: get_elementwise_fun_deg2_fused_warp(p, tr, fused_ffi))

        # Warmup
        print(f"Warming up {func_name} benchmarks...")
        res_jax = jax_fn(input_poly)
        res_jax.real_coeffs.block_until_ready()
        res_warp = warp_fn(input_poly)
        res_warp.real_coeffs.block_until_ready()
        res_fused = fused_fn(input_poly)
        res_fused.real_coeffs.block_until_ready()

        # Correctness Check
        print("Checking correctness...")
        diff_real = jnp.abs(res_jax.real_coeffs - res_warp.real_coeffs).max()
        diff_intv_l = jnp.abs(res_jax.interval_coeffs.lower - res_warp.interval_coeffs.lower).max()
        diff_intv_u = jnp.abs(res_jax.interval_coeffs.upper - res_warp.interval_coeffs.upper).max()
        
        diff_real_fused = jnp.abs(res_jax.real_coeffs - res_fused.real_coeffs).max()
        diff_intv_l_fused = jnp.abs(res_jax.interval_coeffs.lower - res_fused.interval_coeffs.lower).max()
        diff_intv_u_fused = jnp.abs(res_jax.interval_coeffs.upper - res_fused.interval_coeffs.upper).max()
        
        print(f"  Warp FFI vs JAX:  Max Diff Real={diff_real:.2e}, Intv=[{diff_intv_l:.2e}, {diff_intv_u:.2e}]")
        print(f"  Fused Warp vs JAX: Max Diff Real={diff_real_fused:.2e}, Intv=[{diff_intv_l_fused:.2e}, {diff_intv_u_fused:.2e}]")

        # Benchmark
        t0 = time.perf_counter()
        for _ in range(n_iters):
            res = jax_fn(input_poly)
            res.real_coeffs.block_until_ready()
        t_jax = (time.perf_counter() - t0) / n_iters

        t0 = time.perf_counter()
        for _ in range(n_iters):
            res = warp_fn(input_poly)
            res.real_coeffs.block_until_ready()
        t_warp = (time.perf_counter() - t0) / n_iters

        t0 = time.perf_counter()
        for _ in range(n_iters):
            res = fused_fn(input_poly)
            res.real_coeffs.block_until_ready()
        t_fused = (time.perf_counter() - t0) / n_iters

        print(f"  JAX Time:        {t_jax*1000:8.3f} ms")
        print(f"  Warp FFI Time:   {t_warp*1000:8.3f} ms (Speedup: {t_jax/t_warp:5.2f}x)")
        print(f"  Fused Warp Time: {t_fused*1000:8.3f} ms (Speedup: {t_jax/t_fused:5.2f}x)")
        
        throughput_warp = batch_size / t_warp / 1e6
        throughput_fused = batch_size / t_fused / 1e6
        print(f"  Warp Throughput:       {throughput_warp:8.2f} M/sec")
        print(f"  Fused Warp Throughput: {throughput_fused:8.2f} M/sec")


if __name__ == "__main__":
    run_benchmark(dim=3, batch_size=100000, n_iters=20)
