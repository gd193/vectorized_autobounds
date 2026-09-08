import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import warp as wp

# Setup path to include src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))

from jnp_bounds.elementwise_functions import *
from jnp_bounds.primitive_enclosures import get_elementwise_taylor_enclosure
from jnp_bounds.types import Interval
from jnp_bounds.warp_kernels.enclosures.elementwise_enclosures import get_elementwise_enclosures


# --- Ground Truth Functions ---
def f_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def f_softplus(x):
    return np.log(1.0 + np.exp(-np.abs(x))) + np.maximum(x, 0)


def f_exp(x):
    return np.exp(x)


def f_swish(x):
    return x / (1.0 + np.exp(-x))


def f_abs(x):
    return np.abs(x)


def f_log(x):
    return np.log(np.maximum(1e-12, x))


def f_relu(x):
    return np.maximum(0, x)


def f_leaky_relu(x):
    return np.where(x > 0, x, 0.01 * x)


def f_gelu(x):
    return 0.5 * x * (1 + jax.scipy.special.erf(x / np.sqrt(2.0)))


def f_hard_silu(x):
    return x * np.clip((x + 3.0) / 6.0, 0.0, 1.0)


GROUND_TRUTH = {
    "sigmoid": f_sigmoid,
    "softplus": f_softplus,
    "exp": f_exp,
    "swish": f_swish,
    "abs": f_abs,
    "log": f_log,
    "relu": f_relu,
    "leaky_relu": f_leaky_relu,
    "gelu": f_gelu,
    "hard_silu": f_hard_silu,
}


def create_bench_kernel(wp_dtype, func_idx):
    enclosure_registry = get_elementwise_enclosures(wp_dtype)
    target_fn = enclosure_registry[func_idx]
    vec4_t = wp.types.vector(length=4, dtype=wp_dtype)

    @wp.kernel
    def bench_kernel(
        x0: wp.array(dtype=wp_dtype),
        l: wp.array(dtype=wp_dtype),
        u: wp.array(dtype=wp_dtype),
        out: wp.array(dtype=vec4_t),
    ):
        tid = wp.tid()
        out[tid] = target_fn(x0[tid], l[tid], u[tid])

    return bench_kernel


def run_benchmark(func_name, precision, n_cases=10000, n_repeats=5):
    if precision == "float64":
        jax.config.update("jax_enable_x64", True)
        np_dtype, wp_dtype = np.float64, wp.float64
    else:
        jax.config.update("jax_enable_x64", False)
        np_dtype, wp_dtype = np.float32, wp.float32

    func_id = globals()[func_name.upper()]
    f_true = GROUND_TRUTH[func_name]

    # Data Gen
    np.random.seed(42)
    if func_name == "log":
        x0 = np.random.uniform(0.1, 10.0, (n_cases,)).astype(np_dtype)
    else:
        x0 = np.random.normal(0, 5.0, (n_cases,)).astype(np_dtype)

    widths = np.random.uniform(0.01, 2.0, (n_cases,)).astype(np_dtype)
    arg_l = x0 - widths
    arg_u = x0 + widths

    if func_name == "log":
        arg_l = np.maximum(1e-5, arg_l)

    # --- JAX ---
    def get_jax_p(x0v, l, u):
        tr = Interval(jnp.array([l]), jnp.array([u]))
        enc = get_elementwise_taylor_enclosure(func_id, jnp.array([x0v]), tr, degree=2)
        return jnp.concatenate(
            [
                enc.real_coeffs[:, 0],
                enc.interval_coeffs.lower[:, 0],
                enc.interval_coeffs.upper[:, 0],
            ]
        )

    jax_vmap = jax.vmap(get_jax_p)
    # Warmup
    _ = jax_vmap(
        jnp.array(x0[:10]), jnp.array(arg_l[:10]), jnp.array(arg_u[:10])
    ).block_until_ready()

    t0 = time.perf_counter()
    for _ in range(n_repeats):
        jax_res = jax_vmap(jnp.array(x0), jnp.array(arg_l), jnp.array(arg_u)).block_until_ready()
    t_jax = (time.perf_counter() - t0) * 1000 / n_repeats

    # --- Warp ---
    kernel = create_bench_kernel(wp_dtype, FUNCTION_NAME_MAP[func_name])
    wp_x0, wp_l, wp_u = wp.from_numpy(x0), wp.from_numpy(arg_l), wp.from_numpy(arg_u)
    wp_out = wp.zeros(n_cases, dtype=wp.types.vector(length=4, dtype=wp_dtype))

    # Warmup
    wp.launch(kernel, dim=n_cases, inputs=[wp_x0, wp_l, wp_u, wp_out])
    wp.synchronize()

    t0 = time.perf_counter()
    for _ in range(n_repeats):
        wp.launch(kernel, dim=n_cases, inputs=[wp_x0, wp_l, wp_u, wp_out])
    wp.synchronize()
    t_warp = (time.perf_counter() - t0) * 1000 / n_repeats
    warp_res = wp_out.numpy()

    # --- Metrics ---
    def metrics(res):
        p0, p1, p2l, p2u = res[:, 0], res[:, 1], res[:, 2], res[:, 3]
        steps = np.linspace(0, 1, 50)
        max_v = 0.0
        sum_width = 0.0
        for i in range(min(1000, n_cases)):
            xs = arg_l[i] + steps * (arg_u[i] - arg_l[i])
            dx = xs - x0[i]
            # Quadratic reconstruction
            q_terms = [p2l[i] * dx**2, p2u[i] * dx**2]
            pred_l = p0[i] + p1[i] * dx + np.minimum(q_terms[0], q_terms[1])
            pred_u = p0[i] + p1[i] * dx + np.maximum(q_terms[0], q_terms[1])
            actual = f_true(xs)

            v = np.max(np.maximum(0, pred_l - actual) + np.maximum(0, actual - pred_u))
            max_v = max(max_v, v)
            sum_width += np.mean(pred_u - pred_l)

        return max_v, sum_width / min(1000, n_cases)

    jax_v, jax_w = metrics(jax_res[:, [0, 1, 2, 3]])
    warp_v, warp_w = metrics(warp_res)

    return {
        "func": func_name,
        "prec": precision,
        "jax_t": t_jax,
        "warp_t": t_warp,
        "jax_v": jax_v,
        "warp_v": warp_v,
        "jax_w": jax_w,
        "warp_w": warp_w,
    }


if __name__ == "__main__":
    wp.init()
    funcs = [
        "sigmoid",
        "softplus",
        "exp",
        "swish",
        "abs",
        "log",
        "relu",
        "leaky_relu",
        "gelu",
        "hard_silu",
    ]
    precisions = ["float32", "float64"]

    print(
        f"{'Function':<12} | {'Prec':<7} | {'Impl':<5} | {'Time (ms)':<10} | {'Max Viol':<10} | {'Avg Width':<10}"
    )
    print("-" * 75)

    results = []
    for p in precisions:
        for f in funcs:
            res = run_benchmark(f, p, n_cases=5000)
            results.append(res)

            print(
                f"{f:<12} | {p:<7} | JAX   | {res['jax_t']:>10.3f} | {res['jax_v']:>10.2e} | {res['jax_w']:>10.4f}"
            )
            print(
                f"{'':<12} | {'':<7} | Warp  | {res['warp_t']:>10.3f} | {res['warp_v']:>10.2e} | {res['warp_w']:>10.4f}"
            )
            print("-" * 75)
