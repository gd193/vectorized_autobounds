"""DIAGNOSTIC + BENCHMARK SCRIPT — not pytest-collected.

The correctness portion (warp ↔ ``ipoly.enclose_in_trust_region``
agreement on randomly generated polynomials) has been migrated to:

  ``tests/integration/test_degree_reduction.py``

The throughput / timing portion (``run_degree_reduction_test`` printing
``JAX Time / Warp Time / Speedup``) is intentionally NOT migrated;
benchmarks live outside the pytest-managed regression battery so they
do not gate CI.

This script remains in-tree for occasional manual perf inspection.
"""

import time

import jax
import jax.numpy as jnp

from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.types import Interval, MixedIntervalPolynomial
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache
from jnp_bounds.warp_kernels.degree_reduction.degree_reduction import kernel_degree_reduction


def run_degree_reduction_test(dim, batch_size=1024, iterations=10, dtype=jnp.float32):
    print(f"\n=== Testing Degree Reduction: DIM={dim}, Batch Size={batch_size} ===")

    key = jax.random.PRNGKey(0)
    num_coeffs_deg4 = dim_degree_to_coeff_len_cache[(dim, 4)]
    num_coeffs_deg2 = dim_degree_to_coeff_len_cache[(dim, 2)]

    # Create a mixed polynomial: Constant and Linear terms are Real, the rest Interval.
    num_real = dim + 1
    num_intv = num_coeffs_deg4 - num_real
    num_intv_target = num_coeffs_deg2 - num_real

    k1, k2, k3, k4 = jax.random.split(key, 4)
    real_inner = jax.random.normal(k1, (num_real, batch_size), dtype=dtype)

    # Random interval coefficients for the rest
    intv_mid = jax.random.normal(k2, (num_intv, batch_size), dtype=dtype)
    intv_half_width = jax.random.uniform(k3, (num_intv, batch_size), dtype=dtype) * 0.1
    intv_inner = Interval(intv_mid - intv_half_width, intv_mid + intv_half_width)

    input_poly = MixedIntervalPolynomial.create(
        real_coeffs=real_inner, interval_coeffs=intv_inner, dim=dim
    )

    # Random trust region
    tr_mid = jax.random.normal(k4, (dim,), dtype=dtype) * 0.5
    tr_half_width = 0.2
    tr = Interval(tr_mid - tr_half_width, tr_mid + tr_half_width)

    # JAX Reduction
    jax_fn = jax.jit(lambda p, t: ipoly.enclose_in_trust_region(p, t, max_degree=2))

    # Warp Reduction
    warp_ffi = kernel_degree_reduction(
        (batch_size,),
        dtype,
        dim,
        orig_degree=4,
        target_degree=2,
        num_real_orig=num_real,
        num_real_target=num_real,
    )

    def warp_fn(p, t):
        # We need to provide the target buffers because they are in_out
        target_l_init = jnp.zeros((num_intv_target, batch_size), dtype=dtype)
        target_u_init = jnp.zeros((num_intv_target, batch_size), dtype=dtype)
        il, iu = warp_ffi(
            t.lower,
            t.upper,
            p.interval_coeffs.lower,
            p.interval_coeffs.upper,
            target_l_init,
            target_u_init,
        )
        return MixedIntervalPolynomial.create(
            real_coeffs=p.real_coeffs,  # Linear part kept
            interval_coeffs=Interval(il, iu),
            dim=dim,
        )

    warp_jit = jax.jit(warp_fn)

    # Warmup
    _ = jax_fn(input_poly, tr)
    _ = warp_jit(input_poly, tr)

    # Benchmark JAX
    t0 = time.perf_counter()
    for _ in range(iterations):
        res_jax = jax_fn(input_poly, tr)
    t1 = time.perf_counter()
    jax_time = (t1 - t0) / iterations * 1000

    # Benchmark Warp
    t0 = time.perf_counter()
    for _ in range(iterations):
        res_warp = warp_jit(input_poly, tr)
    t1 = time.perf_counter()
    warp_time = (t1 - t0) / iterations * 1000

    # Correctness Check
    diff_l = jnp.abs(res_jax.interval_coeffs.lower - res_warp.interval_coeffs.lower)
    diff_u = jnp.abs(res_jax.interval_coeffs.upper - res_warp.interval_coeffs.upper)

    max_diff_l = jnp.max(diff_l)
    max_diff_u = jnp.max(diff_u)

    print(f"JAX Time:  {jax_time:.3f} ms")
    print(f"Warp Time: {warp_time:.3f} ms (Speedup: {jax_time / warp_time:.2f}x)")
    print(f"Max Diff Lower: {max_diff_l:.2e}")
    print(f"Max Diff Upper: {max_diff_u:.2e}")

    # Width Check (is Warp tighter?)
    width_jax = jnp.mean(res_jax.interval_coeffs.upper - res_jax.interval_coeffs.lower)
    width_warp = jnp.mean(res_warp.interval_coeffs.upper - res_warp.interval_coeffs.lower)
    print(f"Mean Width JAX:  {width_jax:.6f}")
    print(f"Mean Width Warp: {width_warp:.6f}")

    if max_diff_l > 1e-4 or max_diff_u > 1e-4:
        print("WARNING: Significant discrepancy detected!")
        # Print a few samples if discrepancy is large
        idx = jnp.argmax(diff_l)
        coeff_idx = idx // batch_size
        batch_idx = idx % batch_size
        print(f"Largest error at Coeff {coeff_idx}, Batch {batch_idx}")
        print(
            f"JAX:  [{res_jax.interval_coeffs.lower[coeff_idx, batch_idx]:.6f}, {res_jax.interval_coeffs.upper[coeff_idx, batch_idx]:.6f}]"
        )
        print(
            f"Warp: [{res_warp.interval_coeffs.lower[coeff_idx, batch_idx]:.6f}, {res_warp.interval_coeffs.upper[coeff_idx, batch_idx]:.6f}]"
        )


if __name__ == "__main__":
    for d in [1, 2, 3]:
        run_degree_reduction_test(dim=d, batch_size=1024 * 1024, iterations=10)
