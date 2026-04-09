import warp as wp
import jax
import jax.numpy as jnp
import numpy as np
import time
from jnp_bounds.warp_kernels.enclosures.elementwise_enclosures import get_elementwise_enclosures, FUNCTION_NAME_MAP
from jnp_bounds.elementwise_functions import get_function, FunctionId, SIGMOID, SOFTPLUS, EXP, SWISH, ABS, LOG, RELU, LEAKY_RELU, GELU, HARD_SILU

ALL_FUNCS = [SIGMOID, SOFTPLUS, EXP, SWISH, ABS, LOG, RELU, LEAKY_RELU, GELU, HARD_SILU]
ID_TO_FUNC = {
    0: ABS, 1: EXP, 2: LOG, 3: SIGMOID, 4: SOFTPLUS, 5: SWISH, 
    6: RELU, 7: LEAKY_RELU, 8: GELU, 9: HARD_SILU
}

wp.init()

def benchmark_multi_order(n=100000, dtype=np.float64):
    wp_dtype = wp.float64 if dtype == np.float64 else wp.float32
    vec3_t = wp.vec3d if dtype == np.float64 else wp.vec3
    vec4_t = wp.vec4d if dtype == np.float64 else wp.vec4
    device = "cuda"
    
    # We test degrees 1, 2, 3
    degrees = [1, 2, 3]
    
    # Generate random trust regions and center points
    np.random.seed(42)
    # We will adjust domains per function in the loop for numerical stability
    center_base = np.random.uniform(-3, 3, n).astype(dtype)
    width_base = np.random.uniform(0.05, 0.5, n).astype(dtype)
    
    # Warp arrays (reallocated per function for domain safety)
    # We will use placeholders and update them
    c_wp = wp.zeros(n, dtype=wp_dtype, device=device)
    l_wp = wp.zeros(n, dtype=wp_dtype, device=device)
    u_wp = wp.zeros(n, dtype=wp_dtype, device=device)
    
    results_summary = []

    for deg in degrees:
        print(f"\n--- Testing Degree {deg} ---")
        registry = get_elementwise_enclosures(wp_dtype, deg)
        
        for func_id, enclosure_func in registry.items():
            func_name = [name for name, fid in FUNCTION_NAME_MAP.items() if fid == func_id][0]
            f_id = ID_TO_FUNC[func_id]
            
            # Domain adjustment for numerical stability
            center = center_base.copy()
            width = width_base.copy()
            if f_id.name == 'log':
                center = np.random.uniform(0.1, 5.0, n).astype(dtype)
                width = width * 0.1 # Very small width for log stability in Taylor
            elif f_id.name == 'exp':
                center = np.random.uniform(-4.0, 1.0, n).astype(dtype)
            
            arg_l = center - width
            arg_u = center + width
            
            # Update Warp arrays
            c_wp.assign(center)
            l_wp.assign(arg_l)
            u_wp.assign(arg_u)
            
            # Kernel launcher
            if deg == 1:
                @wp.kernel
                def test_kernel(c: wp.array(dtype=wp_dtype), 
                               l: wp.array(dtype=wp_dtype), 
                               u: wp.array(dtype=wp_dtype),
                               out: wp.array(dtype=vec3_t)):
                    tid = wp.tid()
                    out[tid] = enclosure_func(c[tid], l[tid], u[tid])
                    
                out_wp = wp.zeros(n, dtype=vec3_t, device=device)
            elif deg == 2:
                @wp.kernel
                def test_kernel(c: wp.array(dtype=wp_dtype), 
                               l: wp.array(dtype=wp_dtype), 
                               u: wp.array(dtype=wp_dtype),
                               out: wp.array(dtype=vec4_t)):
                    tid = wp.tid()
                    out[tid] = enclosure_func(c[tid], l[tid], u[tid])
                
                out_wp = wp.zeros(n, dtype=vec4_t, device=device)
            else: # Degree 3
                # CubicEnclosure is already a wp.struct, Warp will infer it.
                @wp.kernel
                def test_kernel(c: wp.array(dtype=wp_dtype), 
                               l: wp.array(dtype=wp_dtype), 
                               u: wp.array(dtype=wp_dtype),
                               out_p0: wp.array(dtype=wp_dtype),
                               out_p1: wp.array(dtype=wp_dtype),
                               out_p2: wp.array(dtype=wp_dtype),
                               out_p3l: wp.array(dtype=wp_dtype),
                               out_p3u: wp.array(dtype=wp_dtype)):
                    tid = wp.tid()
                    res = enclosure_func(c[tid], l[tid], u[tid])
                    out_p0[tid] = res.p0
                    out_p1[tid] = res.p1
                    out_p2[tid] = res.p2
                    out_p3l[tid] = res.p3_l
                    out_p3u[tid] = res.p3_u
                
                out_p0 = wp.zeros(n, dtype=wp_dtype, device=device)
                out_p1 = wp.zeros(n, dtype=wp_dtype, device=device)
                out_p2 = wp.zeros(n, dtype=wp_dtype, device=device)
                out_p3l = wp.zeros(n, dtype=wp_dtype, device=device)
                out_p3u = wp.zeros(n, dtype=wp_dtype, device=device)

            # Benchmark
            start = time.perf_counter()
            if deg == 3:
                wp.launch(test_kernel, dim=n, inputs=[c_wp, l_wp, u_wp, out_p0, out_p1, out_p2, out_p3l, out_p3u], device=device)
            else:
                wp.launch(test_kernel, dim=n, inputs=[c_wp, l_wp, u_wp, out_wp], device=device)
            wp.synchronize()
            end = time.perf_counter()
            latency = (end - start) * 1000
            
            # Validation logic
            if deg == 3:
                p0 = out_p0.numpy()
                p1 = out_p1.numpy()
                p2 = out_p2.numpy()
                p3_l = out_p3l.numpy()
                p3_u = out_p3u.numpy()
            else:
                out_np = out_wp.numpy()
                p0 = out_np[:, 0]
                if deg == 1:
                    p1_l = out_np[:, 1]
                    p1_u = out_np[:, 2]
                else:
                    p1 = out_np[:, 1]
                    p2_l = out_np[:, 2]
                    p2_u = out_np[:, 3]

            # JAX Ground Truth sampling
            f = get_function(f_id)
            sample_points = np.linspace(arg_l, arg_u, 100).T
            f_vals = f(sample_points)
            dx = sample_points - center[:, None]
            
            if deg == 1:
                b_l = p0[:, None] + p1_l[:, None] * dx
                b_u = p0[:, None] + p1_u[:, None] * dx
            elif deg == 2:
                b_l = p0[:, None] + p1[:, None] * dx + p2_l[:, None] * dx**2
                b_u = p0[:, None] + p1[:, None] * dx + p2_u[:, None] * dx**2
            else: # deg == 3
                b_l = p0[:, None] + p1[:, None] * dx + p2[:, None] * dx**2 + p3_l[:, None] * dx**3
                b_u = p0[:, None] + p1[:, None] * dx + p3_u[:, None] * dx**3
            
            lower_bound = np.minimum(b_l, b_u)
            upper_bound = np.maximum(b_l, b_u)
            
            viol_l = np.maximum(0, lower_bound - f_vals)
            viol_u = np.maximum(0, f_vals - upper_bound)
            max_viol = np.max(np.maximum(viol_l, viol_u))
            
            avg_width = np.mean(upper_bound - lower_bound)
            
            print(f"  {func_name:10}: Viol={max_viol:.2e}, Width={avg_width:.4f}, Latency={latency:.3f}ms")
            results_summary.append({
                'degree': deg,
                'func': func_name,
                'violation': max_viol,
                'width': avg_width,
                'latency': latency
            })
            
    return results_summary

if __name__ == "__main__":
    benchmark_multi_order(100000, np.float64)
