import jax
import jax.numpy as jnp
import numpy as np
import warp as wp
import time
import os
import sys

# Setup path to include src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))

from jnp_bounds.elementwise_functions import LOG, SWISH, FUNCTION_NAME_MAP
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

def check_validity(func_name, x0, arg_l, arg_u, p_coeffs, n_samples=1000):
    """
    Checks if f(x) is within [p0 + p1*dx + p2l*dx^2, p0 + p1*dx + p2u*dx^2]
    p_coeffs: (batch, 4) -> [p0, p1, p2_l, p2_u]
    """
    batch_size = x0.shape[0]
    # Sample x in [arg_l, arg_u]
    steps = np.linspace(0, 1, n_samples)
    results = []
    
    def f_log(x): return np.log(np.maximum(x, 1e-9))
    def f_swish(x): return x / (1.0 + np.exp(-x))
    
    f = f_log if func_name == "log" else f_swish
    
    worst_case = None
    max_violation = 0.0
    
    for i in range(batch_size):
        xs = arg_l[i] + steps * (arg_u[i] - arg_l[i])
        dx = xs - x0[i]
        
        p0, p1, p2l, p2u = p_coeffs[i]
        
        # Quadratic Taylor prediction interval
        pred_l = p0 + p1 * dx + np.minimum(p2l * dx**2, p2u * dx**2)
        pred_u = p0 + p1 * dx + np.maximum(p2l * dx**2, p2u * dx**2)
        
        actual = f(xs)
        
        lower_violation = np.maximum(0, pred_l - actual)
        upper_violation = np.maximum(0, actual - pred_u)
        
        v_idx = np.argmax(np.maximum(lower_violation, upper_violation))
        violation = np.maximum(lower_violation[v_idx], upper_violation[v_idx])
        
        if violation > max_violation:
            max_violation = violation
            worst_case = {
                'x0': x0[i], 'arg_l': arg_l[i], 'arg_u': arg_u[i],
                'x_fail': xs[v_idx], 'actual': actual[v_idx],
                'pred_l': pred_l[v_idx], 'pred_u': pred_u[v_idx],
                'p_coeffs': p_coeffs[i]
            }
            
    return max_violation, worst_case

def run_robustness_test(func_name, dtype_str="float32", n_cases=100):
    print(f"\n--- Robustness Test: {func_name} ({dtype_str}) ---")
    
    if dtype_str == "float64":
        jax.config.update("jax_enable_x64", True)
        dtype = jnp.float64
        wp_dtype = wp.float64
        np_dtype = np.float64
    else:
        jax.config.update("jax_enable_x64", False)
        dtype = jnp.float32
        wp_dtype = wp.float32
        np_dtype = np.float32

    vec4_t = wp.types.vector(length=4, dtype=wp_dtype)
    func_id = LOG if func_name == "log" else SWISH
    
    # Extreme cases
    # 1. Very small intervals
    # 2. Very large intervals
    # 3. Points near 0 (for log)
    # 4. Large x values (positive and negative)
    
    np.random.seed(42)
    
    if func_name == "log":
        x0 = np.array([0.001, 1.0, 100.0, 1e6] * (n_cases // 4), dtype=np_dtype)
        # width varies from very tiny (1e-7) to very large (0.9 * x0)
        widths = x0 * np.linspace(1e-7, 0.9, n_cases).astype(np_dtype)
    else: # swish
        x0 = np.array([-10.0, -2.5, 0.0, 2.5, 10.0, 100.0] * (n_cases // 6 + 1), dtype=np_dtype)[:n_cases]
        widths = np.linspace(1e-7, 50.0, n_cases).astype(np_dtype)
        
    arg_l = x0 - widths
    if func_name == "log": arg_l = np.maximum(arg_l, 1e-8)
    arg_u = x0 + widths

    # --- JAX ---
    def get_jax_p2(x0_val, l, u):
        tr = Interval(jnp.array([l]), jnp.array([u]))
        try:
            enc = get_elementwise_taylor_enclosure(func_id, jnp.array([x0_val]), tr, degree=2)
            return jnp.array([enc.real_coeffs[0, 0], enc.real_coeffs[1, 0], enc.interval_coeffs.lower[0, 0], enc.interval_coeffs.upper[0, 0]])
        except:
            return jnp.array([jnp.nan]*4)

    jax_res = jax.vmap(get_jax_p2)(jnp.array(x0), jnp.array(arg_l), jnp.array(arg_u)).block_until_ready()
    
    # --- Warp ---
    kernel = create_benchmark_kernel(wp_dtype, FUNCTION_NAME_MAP[func_name])
    wp_x0 = wp.from_numpy(x0, dtype=wp_dtype)
    wp_arg_l = wp.from_numpy(arg_l, dtype=wp_dtype)
    wp_arg_u = wp.from_numpy(arg_u, dtype=wp_dtype)
    wp_out = wp.zeros(n_cases, dtype=vec4_t)
    wp.launch(kernel, dim=n_cases, inputs=[wp_x0, wp_arg_l, wp_arg_u, wp_out])
    wp.synchronize()
    warp_res = wp_out.numpy()

    # --- Validity Checks ---
    jax_violation, jax_worst = check_validity(func_name, x0, arg_l, arg_u, jax_res)
    warp_violation, warp_worst = check_validity(func_name, x0, arg_l, arg_u, warp_res)
    
    print(f"  Max Violation (JAX):  {jax_violation:.2e}")
    if jax_violation > 1e-4 and jax_worst:
        print(f"    Worst Case JAX: x0={jax_worst['x0']:.2f}, range=[{jax_worst['arg_l']:.2f}, {jax_worst['arg_u']:.2f}], x_fail={jax_worst['x_fail']:.2f}, actual={jax_worst['actual']:.4f}, pred=[{jax_worst['pred_l']:.4f}, {jax_worst['pred_u']:.4f}]")

    print(f"  Max Violation (Warp): {warp_violation:.2e}")
    if warp_violation > 1e-4 and warp_worst:
        print(f"    Worst Case Warp: x0={warp_worst['x0']:.2f}, range=[{warp_worst['arg_l']:.2f}, {warp_worst['arg_u']:.2f}], x_fail={warp_worst['x_fail']:.2f}, actual={warp_worst['actual']:.4f}, pred=[{warp_worst['pred_l']:.4f}, {warp_worst['pred_u']:.4f}]")
        print(f"    Warp Coeffs: {warp_worst['p_coeffs']}")
    
    # Check for NaNs or Infs
    jax_nans = np.isnan(jax_res).any()
    warp_nans = np.isnan(warp_res).any()
    print(f"  Contains NaNs? JAX: {jax_nans}, Warp: {warp_nans}")

if __name__ == "__main__":
    wp.init()
    for fname in ["log", "swish"]:
        for dtype in ["float32", "float64"]:
            run_robustness_test(fname, dtype)
