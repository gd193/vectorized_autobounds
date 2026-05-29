"""DIAGNOSTIC SCRIPT — not pytest-collected.

The correctness assertions in this file have been migrated to the
hardened pytest battery at:

  ``tests/integration/test_degree_reduction.py``

That file has the 1D ``p(z) = z^2`` reduction case (parametrized over
trust regions ``[-1, 1]`` and ``[0, 2]``), a multi-dim cross-check
against ``ipoly.enclose_in_trust_region``, and Pattern C soundness
brackets on sampled trust-region points.

This script remains in-tree as a print-only diagnostic for ad-hoc
inspection of warp kernel behaviour during kernel development.
"""
import jax
import jax.numpy as jnp
import numpy as np
import warp as wp
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.types import Interval, MixedIntervalPolynomial
from jnp_bounds.warp_kernels.degree_reduction.degree_reduction import kernel_degree_reduction

def test_minimal():
    dim = 1
    batch_size = 1
    dtype = jnp.float32
    
    # p(z) = 1.0 * z^2 = [0, 0, 1] in coeff list [(0), (1), (2)]
    # We reduce to degree 1. Target indices [(0), (1)].
    # Term z^2 should factor into z^1.
    # Remainder = c_2 * z^(2-1) = 1.0 * z^1.
    # Evaluate over TR=[-1, 1] -> [-1, 1].
    # Update Coeff 1 (degree 1) by adding [-1, 1].
    # Original Coeff 1 was 0. So result Coeff 1 is [-1, 1].
    # Coeff 0 remains 0.
    
    # Interval Coeffs: [0, 0, 1]
    il = jnp.array([[0.0], [0.0], [1.0]], dtype=dtype)
    iu = jnp.array([[0.0], [0.0], [1.0]], dtype=dtype)
    
    input_poly = MixedIntervalPolynomial.create(
        real_coeffs=jnp.empty((0, batch_size), dtype=dtype),
        interval_coeffs=Interval(il, iu),
        dim=dim
    )
    
    # TR = [-1, 1]
    tr = Interval(jnp.array([-1.0], dtype=dtype), jnp.array([1.0], dtype=dtype))
    
    # JAX
    res_jax = ipoly.enclose_in_trust_region(input_poly, tr, max_degree=1)
    
    # Warp
    warp_ffi = kernel_degree_reduction((batch_size,), dtype, dim, orig_degree=2, target_degree=1)
    target_l_init = jnp.zeros((2, batch_size), dtype=dtype)
    target_u_init = jnp.zeros((2, batch_size), dtype=dtype)
    il_w, iu_w = warp_ffi(tr.lower, tr.upper, il, iu, target_l_init, target_u_init)
    
    print("--- 1D Degree 2 -> 1 Test (p(z) = z^2, TR = [-1, 1]) ---")
    print(f"JAX Coeff 0: [{res_jax.interval_coeffs.lower[0, 0]:.4f}, {res_jax.interval_coeffs.upper[0, 0]:.4f}]")
    print(f"JAX Coeff 1: [{res_jax.interval_coeffs.lower[1, 0]:.4f}, {res_jax.interval_coeffs.upper[1, 0]:.4f}]")
    print(f"Warp Coeff 0: [{il_w[0, 0]:.4f}, {iu_w[0, 0]:.4f}]")
    print(f"Warp Coeff 1: [{il_w[1, 0]:.4f}, {iu_w[1, 0]:.4f}]")

    # p(z) = 1.0 * z^2, TR=[0, 2]
    # Remainder over [0, 2] is [0, 2].
    tr2 = Interval(jnp.array([0.0], dtype=dtype), jnp.array([2.0], dtype=dtype))
    res_jax2 = ipoly.enclose_in_trust_region(input_poly, tr2, max_degree=1)
    il_w2, iu_w2 = warp_ffi(tr2.lower, tr2.upper, il, iu, target_l_init, target_u_init)
    
    print("\n--- 1D Degree 2 -> 1 Test (p(z) = z^2, TR = [0, 2]) ---")
    print(f"JAX Coeff 0: [{res_jax2.interval_coeffs.lower[0, 0]:.4f}, {res_jax2.interval_coeffs.upper[0, 0]:.4f}]")
    print(f"JAX Coeff 1: [{res_jax2.interval_coeffs.lower[1, 0]:.4f}, {res_jax2.interval_coeffs.upper[1, 0]:.4f}]")
    print(f"Warp Coeff 0: [{il_w2[0, 0]:.4f}, {iu_w2[0, 0]:.4f}]")
    print(f"Warp Coeff 1: [{il_w2[1, 0]:.4f}, {iu_w2[1, 0]:.4f}]")

if __name__ == "__main__":
    test_minimal()
