import jax
import jax.numpy as jnp
import numpy as np
import warp as wp
import time
import os
import sys

# Setup path to include src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))

from jnp_bounds.elementwise_functions import SIGMOID, SOFTPLUS, EXP, SWISH, ABS, LOG, FUNCTION_NAME_MAP
from jnp_bounds.primitive_enclosures import get_elementwise_taylor_enclosure
from jnp_bounds.types import Interval
from jnp_bounds.warp_kernels.enclosures.elementwise_enclosures import get_elementwise_enclosures

def create_benchmark_kernel(wp_dtype, func_idx):
    enclosure_registry = get_elementwise_enclosures(wp_dtype)
    target_fn = enclosure_registry[func_idx]

    @wp.kernel
    def enclosure_bench_kernel(
        x0: wp.array(dtype=wp_dtype),
        arg_l: wp.array(dtype=wp_dtype),
        arg_u: wp.array(dtype=wp_dtype),
        out_p: wp.array(dtype=wp.vec4)
    ):
        tid = wp.tid()
        out_p[tid] = target_fn(x0[tid], arg_l[tid], arg_u[tid])

    return enclosure_bench_kernel

def run_tightness_comparison(func_id, func_name, batch_size=1000):
    print(f"\n--- Comparing Tightness for: {func_name} ---")
    dtype = jnp.float32
    wp_dtype = wp.float32
    
    key = jax.random.PRNGKey(42)
    k1, k2, k3 = jax.random.split(key, 3)
    
    # Generate random test cases
    if func_name == "log":
        x0 = jax.random.uniform(k1, (batch_size,), minval=0.1, maxval=5.0)
        width = jax.random.uniform(k2, (batch_size,), minval=0.01, maxval=1.0)
        arg_l = jnp.maximum(0.01, x0 - width)
        arg_u = x0 + width
    elif func_name == "abs":
        x0 = jax.random.normal(k1, (batch_size,)) 
        width = jax.random.uniform(k2, (batch_size,), minval=0.1, maxval=2.0)
        arg_l = x0 - width
        arg_u = x0 + width
    else:
        x0 = jax.random.normal(k1, (batch_size,)) * 2.0
        width = jax.random.uniform(k2, (batch_size,), minval=0.01, maxval=2.0)
        arg_l = x0 - width
        arg_u = x0 + width

    # --- JAX ENCLOSURE ---
    def get_jax_p2(x0_val, l, u):
        tr = Interval(jnp.array([l]), jnp.array([u]))
        enc = get_elementwise_taylor_enclosure(func_id, jnp.array([x0_val]), tr, degree=2)
        # ElementwiseTaylorEnclosure is a MixedIntervalPolynomial
        # For degree 2, Taylor expansion is p0 + p1(x-x0) + [p2l, p2u](x-x0)^2
        # Real coeffs: [p0, p1]
        # Interval coeffs: [p2l, p2u]
        p0 = enc.real_coeffs[0, 0]
        p1 = enc.real_coeffs[1, 0]
        p2_l = enc.interval_coeffs.lower[0, 0]
        p2_u = enc.interval_coeffs.upper[0, 0]
        return jnp.array([p0, p1, p2_l, p2_u])

    print("Running JAX baseline...")
    t0 = time.perf_counter()
    # Vmap over the batch
    jax_results = jax.vmap(get_jax_p2)(x0, arg_l, arg_u)
    jax_results.block_until_ready()
    t_jax = time.perf_counter() - t0

    # --- WARP ENCLOSURE ---
    print("Running Warp enclosure...")
    kernel = create_benchmark_kernel(wp_dtype, FUNCTION_NAME_MAP[func_name])
    
    wp_x0 = wp.from_numpy(np.array(x0), dtype=wp_dtype)
    wp_arg_l = wp.from_numpy(np.array(arg_l), dtype=wp_dtype)
    wp_arg_u = wp.from_numpy(np.array(arg_u), dtype=wp_dtype)
    wp_out = wp.zeros(batch_size, dtype=wp.vec4)
    
    t0 = time.perf_counter()
    wp.launch(kernel, dim=batch_size, inputs=[wp_x0, wp_arg_l, wp_arg_u, wp_out])
    wp.synchronize()
    t_warp = time.perf_counter() - t0
    
    warp_results = wp_out.numpy() # (batch, 4)
    
    # --- ANALYSIS ---
    # JAX results is (batch, 4)
    # 0: p0, 1: p1, 2: p2_l, 3: p2_u
    
    p0_diff = np.abs(jax_results[:, 0] - warp_results[:, 0])
    p1_diff = np.abs(jax_results[:, 1] - warp_results[:, 1])
    p2l_diff = np.abs(jax_results[:, 2] - warp_results[:, 2])
    p2u_diff = np.abs(jax_results[:, 3] - warp_results[:, 3])
    
    jax_width = jax_results[:, 3] - jax_results[:, 2]
    warp_width = warp_results[:, 3] - warp_results[:, 2]
    width_diff = warp_width - jax_width
    
    print(f"  Max Diff P0: {np.max(p0_diff):.2e}")
    print(f"  Max Diff P1: {np.max(p1_diff):.2e}")
    print(f"  Max Diff P2_L: {np.max(p2l_diff):.2e}")
    print(f"  Max Diff P2_U: {np.max(p2u_diff):.2e}")
    
    mean_width_diff = np.mean(width_diff)
    print(f"  Mean Width Difference (Warp - JAX): {mean_width_diff:.2e}")
    
    tighter_count = np.sum(width_diff < -1e-6)
    looser_count = np.sum(width_diff > 1e-6)
    equal_count = batch_size - tighter_count - looser_count
    
    print(f"  Tightness Summary: Warp tighter: {tighter_count}, Looser: {looser_count}, Equal: {equal_count}")

    if looser_count > 0:
        idx = np.argmax(width_diff)
        print(f"  Worst case looseness: {width_diff[idx]:.2e} at x0={x0[idx]:.2f}, range=[{arg_l[idx]:.2f}, {arg_u[idx]:.2f}]")
        print(f"    JAX: [{jax_results[idx, 2]:.4f}, {jax_results[idx, 3]:.4f}] (width: {jax_width[idx]:.4f})")
        print(f"    Warp: [{warp_results[idx, 2]:.4f}, {warp_results[idx, 3]:.4f}] (width: {warp_width[idx]:.4f})")

def main():
    wp.init()
    funcs = [
        (SIGMOID, "sigmoid"),
        (SOFTPLUS, "softplus"),
        (EXP, "exp"),
        (SWISH, "swish"),
        (ABS, "abs"),
        (LOG, "log"),
    ]
    
    for fid, name in funcs:
        run_tightness_comparison(fid, name)

if __name__ == "__main__":
    main()
