import jax
import jax.numpy as jnp
import numpy as np
import time
import os
import sys
from typing import NamedTuple

# Setup path to include src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))

from jnp_bounds.warp_kernels.compose_polynomials.degree2 import kernel_compose_degree2_polynomials
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache
from jnp_bounds.enclosure_arithmetic import TaylorEnclosure

# --- Mimic User's Enclosure Structure ---
class IntervalCoeffs(NamedTuple):
    lower: jnp.ndarray
    upper: jnp.ndarray

class Enclosure(NamedTuple):
    real_coeffs: jnp.ndarray
    interval_coeffs: IntervalCoeffs

class TrustRegion(NamedTuple):
    lower: jnp.ndarray
    upper: jnp.ndarray

def run_jax_benchmark(dim=3, batch_size=1048576, n_bulk_iters=100):
    print(f"--- JAX FFI Benchmark Profile (DIM={dim}, BATCH={batch_size}) ---")
    
    # 1. Setup Data
    key = jax.random.PRNGKey(0)
    data_shape = (batch_size,)
    dtype = jnp.float32
    
    # Pre-calculate sizes
    num_real = dim_degree_to_coeff_len_cache[(dim, 1)]
    num_total = dim_degree_to_coeff_len_cache[(dim, 2)]
    num_intv = num_total - num_real

    # Create Enclosures (Pytrees)
    tr = TrustRegion(
        lower=jnp.full((dim,), -1.0, dtype=dtype),
        upper=jnp.full((dim,), 1.0, dtype=dtype)
    )

    ea = TaylorEnclosureArithmetic(max_degree=2, trust_region=trust_region)
    
    elem_enclosure = Enclosure(
        real_coeffs=jnp.ones(data_shape + (2,), dtype=dtype),
        interval_coeffs=IntervalCoeffs(
            lower=jnp.zeros(data_shape + (1,), dtype=dtype),
            upper=jnp.ones(data_shape + (1,), dtype=dtype)
        )
    )
    
    arg_enclosure = Enclosure(
        real_coeffs=jnp.ones(data_shape + (num_real,), dtype=dtype),
        interval_coeffs=IntervalCoeffs(
            lower=jnp.zeros(data_shape + (num_intv,), dtype=dtype),
            upper=jnp.ones(data_shape + (num_intv,), dtype=dtype)
        )
    )

    # 2. Get the Warp-JAX FFI Kernel
    # return_jax_ffi_flag=True is the default
    compose_ffi = kernel_compose_degree2_polynomials(data_shape, dtype, dim)

    # 3. Define functions to benchmark
    @jax.jit
    def async_throughput_jit(tr, elem, arg):
        r, il, iu = compose_ffi(
            tr.lower, tr.upper,
            elem.real_coeffs, elem.interval_coeffs.lower, elem.interval_coeffs.upper,
            arg.real_coeffs, arg.interval_coeffs.lower, arg.interval_coeffs.upper
        )
        return arg._replace(
            real_coeffs=r,
            interval_coeffs=IntervalCoeffs(lower=il, upper=iu)
        )

    def bulk_throughput_jit_impl(tr, elem, arg, n_iters):
        def body_fn(current_arg, _):
            # Call FFI directly to avoid nested JIT overhead if any
            r, il, iu = compose_ffi(
                tr.lower, tr.upper,
                elem.real_coeffs, elem.interval_coeffs.lower, elem.interval_coeffs.upper,
                current_arg.real_coeffs, current_arg.interval_coeffs.lower, current_arg.interval_coeffs.upper
            )
            new_arg = current_arg._replace(
                real_coeffs=r,
                interval_coeffs=IntervalCoeffs(lower=il, upper=iu)
            )
            return new_arg, None
        
        final_arg, _ = jax.lax.scan(body_fn, arg, None, length=n_iters)
        return final_arg
    
    bulk_throughput_jit = jax.jit(bulk_throughput_jit_impl, static_argnums=(3,))

    # --- WARMUP ---
    print("Warming up JIT...")
    res = async_throughput_jit(tr, elem_enclosure, arg_enclosure)
    res.real_coeffs.block_until_ready()
    
    # --- BENCHMARK 1: Single Sync-Calls (USER's code) ---
    print(f"Running {n_bulk_iters} single sync-calls...")
    t0 = time.perf_counter()
    for _ in range(n_bulk_iters):
        res = async_throughput_jit(tr, elem_enclosure, arg_enclosure)
        res.real_coeffs.block_until_ready()
    t_single_total = time.perf_counter() - t0
    t_single_avg = (t_single_total / n_bulk_iters) * 1e6
    
    # --- BENCHMARK 2: Async Enqueuing (Proper JAX Throughput) ---
    print(f"Running {n_bulk_iters} async calls (no sync in loop)...")
    t0 = time.perf_counter()
    res_async = arg_enclosure
    for _ in range(n_bulk_iters):
        res_async = async_throughput_jit(tr, elem_enclosure, res_async)
    res_async.real_coeffs.block_until_ready()
    t_async_total = time.perf_counter() - t0
    t_async_avg = (t_async_total / n_bulk_iters) * 1e6

    # --- BENCHMARK 3: Bulk Scan (Fused XLA Graph) ---
    print(f"Running {n_bulk_iters} iterations in one JIT scan...")
    t0 = time.perf_counter()
    res_bulk = bulk_throughput_jit(tr, elem_enclosure, arg_enclosure, n_bulk_iters)
    res_bulk.real_coeffs.block_until_ready()
    t_bulk_total = time.perf_counter() - t0
    t_bulk_avg = (t_bulk_total / n_bulk_iters) * 1e6

    print("\nResults:")
    print(f"1. Single Call (sync overhead):  {t_single_avg:8.2f} us")
    print(f"2. Async Calls (throughput):     {t_async_avg:8.2f} us")
    print(f"3. Bulk Scan (fused graph):      {t_bulk_avg:8.2f} us")
    
    print(f"\nMax Throughput (JAX Async): {batch_size / (t_async_avg*1e-6) / 1e9:5.2f} Billion poly/sec")
    print(f"Max Throughput (Warp Raw):  ~3.80 Billion poly/sec (for reference)")

if __name__ == "__main__":
    run_jax_benchmark(dim=3, batch_size=1048576, n_bulk_iters=100)

if __name__ == "__main__":
    # Use smaller batch for quick testing if needed, or stick to 1M
    run_jax_benchmark(dim=3, batch_size=1048576, n_bulk_iters=100)
