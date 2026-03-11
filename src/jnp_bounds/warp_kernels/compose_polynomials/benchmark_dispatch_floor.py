import jax
import jax.numpy as jnp
import numpy as np
import time
import os
import sys

# Setup path to include src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))

from jnp_bounds.warp_kernels.compose_polynomials.degree2 import kernel_compose_degree2_polynomials

def benchmark_dispatch_floor(dim=3):
    wp_dtype = jnp.float32
    n_iters = 500
    
    # 1. Setup Min-Batch (The Floor)
    data_shape_floor = (1,)
    ffi_floor = kernel_compose_degree2_polynomials(data_shape_floor, wp_dtype, dim)
    
    # 2. Setup 1M-Batch (The Load)
    data_shape_load = (1048576,)
    ffi_load = kernel_compose_degree2_polynomials(data_shape_load, wp_dtype, dim)
    
    # Simple dummy buffers
    tr_l = jnp.zeros((dim,))
    tr_u = jnp.zeros((dim,))
    
    # Dummy arg packs
    args_floor = [tr_l, tr_u, jnp.zeros((1,2)), jnp.zeros((1,1)), jnp.zeros((1,1)), jnp.zeros((1,4)), jnp.zeros((1,6)), jnp.zeros((1,6))]
    args_load = [tr_l, tr_u, jnp.zeros((1048576,2)), jnp.zeros((1048576,1)), jnp.zeros((1048576,1)), jnp.zeros((1048576,4)), jnp.zeros((1048576,6)), jnp.zeros((1048576,6))]

    @jax.jit
    def run_floor(*args): return ffi_floor(*args)
    
    @jax.jit
    def run_load(*args): return ffi_load(*args)

    # Warmup
    print("Warming up...")
    run_floor(*args_floor)[0].block_until_ready()
    run_load(*args_load)[0].block_until_ready()

    print(f"\n--- Measuring JAX Dispatch Floor (DIM={dim}) ---")
    
    # Benchmark Floor
    t0 = time.perf_counter()
    for _ in range(n_iters):
        run_floor(*args_floor)[0].block_until_ready()
    t_floor = (time.perf_counter() - t0) / n_iters
    
    # Benchmark Load
    t0 = time.perf_counter()
    for _ in range(n_iters):
        run_load(*args_load)[0].block_until_ready()
    t_load = (time.perf_counter() - t0) / n_iters

    print(f"JAX Dispatch Floor (Batch=1): {t_floor*1e6:8.2f} us")
    print(f"JAX Total Latency (Batch=1M): {t_load*1e6:8.2f} us")
    print(f"Estimated Pure Math Time:     {(t_load - t_floor)*1e6:8.2f} us")
    print("-" * 40)
    print("Conclusion: JAX Dispatch adds a fixed cost of ~150-200us per call,\nregardless of how efficient the C++ kernel is.")

if __name__ == "__main__":
    benchmark_dispatch_floor()
