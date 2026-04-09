import jax
import jax.numpy as jnp
import numpy as np
import warp as wp
import time
import os
import sys

# Setup path to include src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))

from jnp_bounds.elementwise_functions import *
from jnp_bounds.primitive_enclosures import get_elementwise_taylor_enclosure
from jnp_bounds.types import Interval
from jnp_bounds.warp_kernels.enclosures.elementwise_enclosures import get_elementwise_enclosures

def create_benchmark_kernel(wp_dtype, func_idx):
    enclosure_registry = get_elementwise_enclosures(wp_dtype)
    target_fn = enclosure_registry[func_idx]
    vec4_t = wp.types.vector(length=4, dtype=wp_dtype)

    @wp.kernel
    def enclosure_bench_kernel(
        x0: wp.array(dtype=wp_dtype),
        arg_l: wp.array(dtype=wp_dtype),
        arg_u: wp.array(dtype=wp_dtype),
        out_p: wp.array(dtype=vec4_t)
    ):
        tid = wp.tid()
        out_p[tid] = target_fn(x0[tid], arg_l[tid], arg_u[tid])

    return enclosure_bench_kernel

def check_validity(func_name, x0, arg_l, arg_u, p_coeffs, n_samples=100):
    batch_size = x0.shape[0]
    steps = np.linspace(0, 1, n_samples)
    
    def f_relu(x): return np.maximum(0, x)
    def f_leaky(x): return np.where(x > 0, x, 0.01 * x)
    def f_gelu(x): return 0.5 * x * (1 + jax.scipy.special.erf(x / np.sqrt(2.0)))
    def f_hard_silu(x): return x * np.clip((x + 3.0) / 6.0, 0.0, 1.0)
    def f_swish(x): return x / (1.0 + np.exp(-x))
    def f_softplus(x): return np.log(1.0 + np.exp(-np.abs(x))) + np.maximum(x, 0)
    
    fs = {
        "relu": f_relu, "leaky_relu": f_leaky, "gelu": f_gelu, 
        "hard_silu": f_hard_silu, "swish": f_swish, "softplus": f_softplus
    }
    f = fs[func_name]
    
    max_violation = 0.0
    for i in range(batch_size):
        xs = arg_l[i] + steps * (arg_u[i] - arg_l[i])
        dx = xs - x0[i]
        p0, p1, p2l, p2u = p_coeffs[i]
        
        pred_l = p0 + p1 * dx + np.minimum(p2l * dx**2, p2u * dx**2)
        pred_u = p0 + p1 * dx + np.maximum(p2l * dx**2, p2u * dx**2)
        
        actual = f(xs)
        violation = np.max(np.maximum(0, pred_l - actual) + np.maximum(0, actual - pred_u))
        max_violation = max(max_violation, violation)
    return max_violation

def run_test(func_name, dtype_str="float32", n_cases=200):
    print(f"\n--- Testing: {func_name} ({dtype_str}) ---")
    if dtype_str == "float64":
        jax.config.update("jax_enable_x64", True)
        dtype, wp_dtype = jnp.float64, wp.float64
    else:
        jax.config.update("jax_enable_x64", False)
        dtype, wp_dtype = jnp.float32, wp.float32

    vec4_t = wp.types.vector(length=4, dtype=wp_dtype)
    func_id = globals()[func_name.upper()]
    
    np.random.seed(42)
    x0 = np.random.normal(0, 5.0, (n_cases,)).astype(np.float64)
    widths = np.random.uniform(0.01, 2.0, (n_cases,)).astype(np.float64)
    arg_l = (x0 - widths).astype(np.float32 if dtype_str == "float32" else np.float64)
    arg_u = (x0 + widths).astype(np.float32 if dtype_str == "float32" else np.float64)
    x0 = x0.astype(np.float32 if dtype_str == "float32" else np.float64)

    # JAX
    def get_jax_p(x0v, l, u):
        tr = Interval(jnp.array([l]), jnp.array([u]))
        enc = get_elementwise_taylor_enclosure(func_id, jnp.array([x0v]), tr, degree=2)
        return jnp.concatenate([enc.real_coeffs[:, 0], enc.interval_coeffs.lower[:, 0], enc.interval_coeffs.upper[:, 0]])
    
    t0 = time.perf_counter()
    jax_res = jax.vmap(get_jax_p)(jnp.array(x0), jnp.array(arg_l), jnp.array(arg_u))
    jax_res.block_until_ready()
    t_jax = (time.perf_counter() - t0) * 1000

    # Warp
    kernel = create_benchmark_kernel(wp_dtype, FUNCTION_NAME_MAP[func_name])
    wp_x0, wp_l, wp_u = wp.from_numpy(x0), wp.from_numpy(arg_l), wp.from_numpy(arg_u)
    wp_out = wp.zeros(n_cases, dtype=vec4_t)
    
    t0 = time.perf_counter()
    wp.launch(kernel, dim=n_cases, inputs=[wp_x0, wp_l, wp_u, wp_out])
    wp.synchronize()
    t_warp = (time.perf_counter() - t0) * 1000
    warp_res = wp_out.numpy()

    # Validity
    jax_v = check_validity(func_name, x0, arg_l, arg_u, jax_res[:, [0, 1, 2, 3]])
    warp_v = check_validity(func_name, x0, arg_l, arg_u, warp_res)
    
    print(f"  Validity Violation: JAX={jax_v:.2e}, Warp={warp_v:.2e}")
    print(f"  Perf: JAX={t_jax:.2f}ms, Warp={t_warp:.2f}ms")
    
    # Tightness diff
    warp_width = warp_res[:, 3] - warp_res[:, 2]
    jax_width = jax_res[:, 3] - jax_res[:, 2]
    print(f"  Mean Width Diff (Warp-JAX): {np.mean(warp_width - jax_width):.2e}")

if __name__ == "__main__":
    wp.init()
    funcs = ["relu", "leaky_relu", "gelu", "hard_silu", "swish", "softplus"]
    for f in funcs:
        run_test(f, "float32")
