"""
Unified test for degree-2 polynomial composition kernels.

Coverage:
  1. Warp kernel correctness vs Python reference (float32, int32)
  2. Multi-shape smoke test: (), (4,), (4,4)
  3. JAX vs Warp vs Fused-Warp correctness (sigmoid, softplus, exp, swish)
  4. Optional benchmarks (--bench flag)

Usage:
  python test_compose_unified.py          # correctness only
  python test_compose_unified.py --bench  # correctness + benchmarks
"""

import os
import sys
import time
import argparse
import numpy as np

import jax
import jax.numpy as jnp
import warp as wp

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))

from jnp_bounds.warp_kernels.compose_polynomials.degree2 import kernel_compose_degree2_polynomials
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache
from jnp_bounds.utils.integer_power import integer_power_helper_cache
from jnp_bounds.utils.degree_reduction import degree_reduction_cache


# ---------------------------------------------------------------------------
# Python reference implementation for polynomial composition
# ---------------------------------------------------------------------------

def _build_composition_metadata(dim):
    """Build metadata dict used by both the Python reference and the Warp kernel."""
    N_r_inner = dim_degree_to_coeff_len_cache[(dim, 1)]
    N_total = dim_degree_to_coeff_len_cache[(dim, 2)]
    k_vec_all, _, inv_idx, m_coeff_all = integer_power_helper_cache.static[(dim, 2, 2)]
    active = [i for i, k in enumerate(k_vec_all) if k[0] == 0]
    contribs = {
        c: [i for i, v in enumerate([inv_idx[j] for j in active]) if v == c]
        for c in set(inv_idx[j] for j in active)
    }
    _, ind_exp_list = degree_reduction_cache.static[(dim, 4, 2)]

    grouped = {}
    for rule in ind_exp_list:
        target = int(rule[0] - N_r_inner)
        for i in range(len(rule[1])):
            key = (target, tuple(int(x) for x in rule[2][i]))
            if key not in grouped:
                grouped[key] = []
            for k_idx in contribs.get(rule[1][i], []):
                grouped[key].append({
                    "k": k_vec_all[active[k_idx]],
                    "m": m_coeff_all[active[k_idx]],
                })

    meta = {"targets": [], "starts": [0], "m": [], "k_flat": [], "z_flat": []}
    for (t, z), terms in grouped.items():
        meta["targets"].append(t)
        meta["z_flat"].extend(z)
        for term in terms:
            meta["m"].append(term["m"])
            meta["k_flat"].extend(term["k"][1:])
        meta["starts"].append(len(meta["m"]))

    return meta, N_r_inner, N_total


def python_compose_reference(o_r, o_i_v, i_r, i_i_flat, tr_flat, meta,
                             N_r_inner, dim, N_total, use_int=False):
    """Pure-Python interval arithmetic composition (works for float and int)."""
    cast = int if use_int else float

    def mul_i(a, b):
        v = [a[0]*b[0], a[0]*b[1], a[1]*b[0], a[1]*b[1]]
        return [cast(min(v)), cast(max(v))]

    def sq_i(a):
        sq = [a[0]**2, a[1]**2]
        m_sq = 0 if (a[0] < 0 and a[1] > 0) else min(sq)
        return [cast(m_sq), cast(max(sq))]

    def mul_s(a, s):
        v = [a[0]*s, a[1]*s]
        return [cast(min(v)), cast(max(v))]

    res_r = [cast(o_r[0])] + [cast(o_r[1] * x) for x in i_r[1:]]
    res_i = []
    for i in range(len(i_i_flat) // 2):
        res_i.extend(mul_s([i_i_flat[2*i], i_i_flat[2*i+1]], o_r[1]))

    for t in range(len(meta["targets"])):
        target = meta["targets"][t]
        acc = [cast(0), cast(0)]
        for i in range(meta["starts"][t], meta["starts"][t+1]):
            m = meta["m"][i]
            p = [cast(1), cast(1)]
            for j in range(N_total - 1):
                exp = meta["k_flat"][i * (N_total - 1) + j]
                if exp > 0:
                    idx = j + 1
                    if idx < N_r_inner:
                        p = mul_s(p, cast(i_r[idx]**exp))
                    else:
                        j_adj = idx - N_r_inner
                        bv = [i_i_flat[2*j_adj], i_i_flat[2*j_adj+1]]
                        p = mul_i(p, bv if exp == 1 else sq_i(bv))
            term = mul_s(p, cast(m))
            acc = [acc[0] + term[0], acc[1] + term[1]]
        carry = mul_i(o_i_v, acc)
        for d in range(dim):
            exp = meta["z_flat"][t * dim + d]
            if exp == 1:
                carry = mul_i(carry, [tr_flat[2*d], tr_flat[2*d+1]])
            elif exp == 2:
                carry = mul_i(carry, sq_i([tr_flat[2*d], tr_flat[2*d+1]]))
        res_i[target*2] += carry[0]
        res_i[target*2+1] += carry[1]

    return res_r, res_i


# ---------------------------------------------------------------------------
# Test: Warp kernel vs Python reference
# ---------------------------------------------------------------------------

def test_compose_correctness(dim, np_dtype, wp_dtype, jnp_dtype, batch, bench=False):
    """Verify Warp compose kernel against Python reference."""
    use_int = np.issubdtype(np_dtype, np.integer)
    tag = f"dim={dim} {np_dtype.__name__} batch={batch}"
    device = "cuda:0"

    meta, N_r_inner, N_total = _build_composition_metadata(dim)
    num_intv_inner = N_total - N_r_inner

    if use_int:
        o_r_v = [2, 3]
        o_i_v = [1, 2]
        tr_l, tr_u = [-1] * dim, [1] * dim
        i_r_v = [0] + [2] * (N_r_inner - 1)
        i_i_v = [1] * num_intv_inner
    else:
        o_r_v = [2.0, 3.0]
        o_i_v = [4.0, 5.0]
        tr_l, tr_u = [-2.0] * dim, [2.0] * dim
        i_r_v = [1.0, 2.0, 3.0, 4.0][:N_r_inner]
        i_i_v = list(range(10, 10 + num_intv_inner))
        i_i_v = [float(x) for x in i_i_v]

    # Build flat representations for reference
    i_i_flat = []
    for x in i_i_v:
        i_i_flat.extend([x, x])
    tr_flat = []
    for d in range(dim):
        tr_flat.extend([tr_l[d], tr_u[d]])

    ref_r, ref_i = python_compose_reference(
        o_r_v, o_i_v, i_r_v, i_i_flat, tr_flat, meta,
        N_r_inner, dim, N_total, use_int=use_int)

    # Warp kernel
    args = [
        wp.array(np.array(tr_l, dtype=np_dtype), dtype=wp_dtype, device=device),
        wp.array(np.array(tr_u, dtype=np_dtype), dtype=wp_dtype, device=device),
        wp.array(np.repeat(np.array(o_r_v, dtype=np_dtype)[:, None], batch, 1),
                 dtype=wp_dtype, device=device),
        wp.array(np.repeat(np.array([o_i_v[0]], dtype=np_dtype)[:, None], batch, 1),
                 dtype=wp_dtype, device=device),
        wp.array(np.repeat(np.array([o_i_v[1]], dtype=np_dtype)[:, None], batch, 1),
                 dtype=wp_dtype, device=device),
        wp.array(np.repeat(np.array(i_r_v, dtype=np_dtype)[:, None], batch, 1),
                 dtype=wp_dtype, device=device),
        wp.array(np.repeat(np.array(i_i_v, dtype=np_dtype)[:, None], batch, 1),
                 dtype=wp_dtype, device=device),
        wp.array(np.repeat(np.array(i_i_v, dtype=np_dtype)[:, None], batch, 1),
                 dtype=wp_dtype, device=device),
    ]

    kernel = kernel_compose_degree2_polynomials(
        (batch,), jnp_dtype, dim, return_jax_ffi_flag=False)
    wp.launch(kernel, dim=batch, inputs=args, device=device)
    wp.synchronize()

    gpu_r = args[5].numpy()[:, 0]
    l, u = args[6].numpy()[:, 0], args[7].numpy()[:, 0]
    gpu_i = []
    for i in range(len(l)):
        gpu_i.extend([l[i], u[i]])

    cmp = np.array_equal if use_int else np.allclose
    real_ok = cmp(gpu_r, ref_r)
    intv_ok = cmp(gpu_i, ref_i)
    passed = real_ok and intv_ok
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] compose {tag}")
    if not passed:
        print(f"  GPU Real: {gpu_r}")
        print(f"  Ref Real: {ref_r}")
        print(f"  GPU Intv: {gpu_i[:12]}")
        print(f"  Ref Intv: {ref_i[:12]}")

    if bench and passed:
        iters = 100
        t0 = time.perf_counter()
        for _ in range(iters):
            wp.launch(kernel, dim=batch, inputs=args, device=device)
        wp.synchronize()
        dur = (time.perf_counter() - t0) / iters
        print(f"  Throughput: {batch/dur/1e9:.2f} B poly/sec  ({dur*1e6:.0f} us)")

    return passed


# ---------------------------------------------------------------------------
# Test: multi-shape smoke test
# ---------------------------------------------------------------------------

def test_multi_shape(dim=2):
    """Verify kernel compiles and launches for various batch shapes."""
    device = "cuda:0"
    all_ok = True

    for data_shape in [(), (4,), (4, 4)]:
        total = 1
        for s in data_shape:
            total *= s
        N_r = dim_degree_to_coeff_len_cache[(dim, 1)]
        N_i = dim_degree_to_coeff_len_cache[(dim, 2)] - N_r

        def mk(rows):
            return wp.array(np.zeros((rows,) + data_shape, dtype=np.float32),
                            dtype=wp.float32, device=device)

        args = [
            wp.array(np.zeros(dim, dtype=np.float32), dtype=wp.float32, device=device),
            wp.array(np.zeros(dim, dtype=np.float32), dtype=wp.float32, device=device),
            mk(2), mk(1), mk(1), mk(N_r), mk(N_i), mk(N_i),
        ]
        try:
            kernel = kernel_compose_degree2_polynomials(
                data_shape, jnp.float32, dim, return_jax_ffi_flag=False)
            wp.launch(kernel, dim=max(total, 1), inputs=args, device=device)
            wp.synchronize()
            print(f"[PASS] multi-shape {data_shape}")
        except Exception as e:
            print(f"[FAIL] multi-shape {data_shape}: {e}")
            all_ok = False

    return all_ok


# ---------------------------------------------------------------------------
# Test: JAX vs Warp vs Fused-Warp end-to-end
# ---------------------------------------------------------------------------

def test_jax_vs_warp(dim=3, batch_size=10000, bench=False, n_bench_iters=20):
    """Compare JAX, Warp-compose, and Fused-Warp pipelines."""
    from jnp_bounds.warp_kernels.compose_polynomials.fused_elementwise_compose_degree2 import (
        kernel_fused_elementwise_compose_degree2,
    )
    from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic
    from jnp_bounds.types import Interval, MixedIntervalPolynomial
    from jnp_bounds.elementwise_functions import (
        SIGMOID, SOFTPLUS, EXP, SWISH, FUNCTION_NAME_MAP,
    )
    from jnp_bounds.primitive_enclosures import get_elementwise_taylor_enclosure
    from jnp_bounds import mixed_polynomials_arithmetic as ipoly

    dtype = jnp.float32
    num_real = dim_degree_to_coeff_len_cache[(dim, 1)]
    num_total = dim_degree_to_coeff_len_cache[(dim, 2)]
    num_intv = num_total - num_real

    tr = Interval(
        lower=jnp.full((dim,), -0.5, dtype=dtype),
        upper=jnp.full((dim,), 0.5, dtype=dtype),
    )
    ea = TaylorEnclosureArithmetic(max_degree=2, trust_region=tr)
    compose_ffi = kernel_compose_degree2_polynomials((batch_size,), dtype, dim)

    def _jax_pipeline(ea, encl_fn, poly, tr, func):
        x0 = poly.real_coeffs[0]
        arg_range = ipoly.enclose_in_trust_region(poly, tr, max_degree=0).interval_coeffs[0]
        enc = jax.vmap(encl_fn, in_axes=(None, 0, 0, None), out_axes=1)(func, x0, arg_range, 2)
        return ipoly.enclose_in_trust_region(
            ipoly.compose_polynomials(enc, poly, dim_inner=ea.dim), tr, max_degree=2)

    def _warp_pipeline(ea, encl_fn, poly, tr, compose_ffi, func):
        x0 = poly.real_coeffs[0]
        arg_range = ipoly.enclose_in_trust_region(poly, tr, max_degree=0).interval_coeffs[0]
        enc = jax.vmap(encl_fn, in_axes=(None, 0, 0, None), out_axes=1)(func, x0, arg_range, 2)
        r, il, iu = compose_ffi(
            tr.lower, tr.upper,
            enc.real_coeffs, enc.interval_coeffs.lower, enc.interval_coeffs.upper,
            poly.real_coeffs, poly.interval_coeffs.lower, poly.interval_coeffs.upper)
        return MixedIntervalPolynomial(real_coeffs=r, interval_coeffs=Interval(lower=il, upper=iu))

    def _fused_pipeline(poly, tr, fused_ffi):
        r, il, iu = fused_ffi(
            tr.lower, tr.upper,
            poly.real_coeffs, poly.interval_coeffs.lower, poly.interval_coeffs.upper)
        return MixedIntervalPolynomial(real_coeffs=r, interval_coeffs=Interval(lower=il, upper=iu))

    funcs = [(SIGMOID, "sigmoid"), (SOFTPLUS, "softplus"), (EXP, "exp"), (SWISH, "swish")]
    key = jax.random.PRNGKey(0)
    all_ok = True

    for target_func, func_name in funcs:
        key, k1, k2 = jax.random.split(key, 3)
        real_coeffs = jax.random.normal(k1, shape=(num_real, batch_size), dtype=dtype) * 0.1
        real_coeffs = real_coeffs.at[0].set(0.0)
        intv_mid = jax.random.normal(k2, shape=(num_intv, batch_size), dtype=dtype) * 0.1
        intv_hw = jax.random.uniform(k2, shape=(num_intv, batch_size), dtype=dtype) * 0.01
        input_poly = MixedIntervalPolynomial(
            real_coeffs=real_coeffs,
            interval_coeffs=Interval(intv_mid - intv_hw, intv_mid + intv_hw))

        fused_ffi = kernel_fused_elementwise_compose_degree2(
            (batch_size,), dtype, dim, function_index=FUNCTION_NAME_MAP[func_name])

        jax_fn = jax.jit(lambda p: _jax_pipeline(ea, get_elementwise_taylor_enclosure, p, tr, func=target_func))
        warp_fn = jax.jit(lambda p: _warp_pipeline(ea, get_elementwise_taylor_enclosure, p, tr, compose_ffi, func=target_func))
        fused_fn = jax.jit(lambda p: _fused_pipeline(p, tr, fused_ffi))

        # Warmup + correctness
        res_jax = jax_fn(input_poly);  res_jax.real_coeffs.block_until_ready()
        res_warp = warp_fn(input_poly); res_warp.real_coeffs.block_until_ready()
        res_fused = fused_fn(input_poly); res_fused.real_coeffs.block_until_ready()

        d_real = float(jnp.abs(res_jax.real_coeffs - res_warp.real_coeffs).max())
        d_il   = float(jnp.abs(res_jax.interval_coeffs.lower - res_warp.interval_coeffs.lower).max())
        d_iu   = float(jnp.abs(res_jax.interval_coeffs.upper - res_warp.interval_coeffs.upper).max())
        d_real_f = float(jnp.abs(res_jax.real_coeffs - res_fused.real_coeffs).max())
        d_il_f   = float(jnp.abs(res_jax.interval_coeffs.lower - res_fused.interval_coeffs.lower).max())
        d_iu_f   = float(jnp.abs(res_jax.interval_coeffs.upper - res_fused.interval_coeffs.upper).max())

        tol = 1e-4
        warp_ok = d_real < tol and d_il < tol and d_iu < tol
        fused_ok = d_real_f < tol and d_il_f < tol and d_iu_f < tol
        ok = warp_ok and fused_ok
        if not ok:
            all_ok = False
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] jax-vs-warp {func_name:10s}"
              f"  compose=[{d_real:.1e},{d_il:.1e},{d_iu:.1e}]"
              f"  fused=[{d_real_f:.1e},{d_il_f:.1e},{d_iu_f:.1e}]")

        if bench:
            for label, fn in [("JAX", jax_fn), ("Warp", warp_fn), ("Fused", fused_fn)]:
                t0 = time.perf_counter()
                for _ in range(n_bench_iters):
                    r = fn(input_poly); r.real_coeffs.block_until_ready()
                dur = (time.perf_counter() - t0) / n_bench_iters
                print(f"    {label:6s}: {dur*1000:.3f} ms  ({batch_size/dur/1e6:.1f} M/sec)")

    return all_ok


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Unified compose-polynomial tests")
    parser.add_argument("--bench", action="store_true", help="Run benchmarks")
    args = parser.parse_args()

    wp.init()
    results = {}

    print("\n" + "=" * 50)
    print("  Compose correctness (Warp vs Python reference)")
    print("=" * 50)
    for dim in [2, 3]:
        results[("f32", dim)] = test_compose_correctness(
            dim, np.float32, wp.float32, jnp.float32, batch=1024, bench=args.bench)
        results[("i32", dim)] = test_compose_correctness(
            dim, np.int32, wp.int32, jnp.int32, batch=1024, bench=args.bench)

    print("\n" + "=" * 50)
    print("  Multi-shape smoke test")
    print("=" * 50)
    results[("shapes",)] = test_multi_shape(dim=2)

    print("\n" + "=" * 50)
    print("  JAX vs Warp vs Fused-Warp (end-to-end)")
    print("=" * 50)
    results[("jax-vs-warp",)] = test_jax_vs_warp(
        dim=3, batch_size=10000, bench=args.bench)

    # Summary
    n_pass = sum(results.values())
    n_total = len(results)
    print(f"\n{'=' * 50}")
    print(f"SUMMARY  {n_pass}/{n_total} passed")
    print("=" * 50)
    for k, v in results.items():
        if not v:
            print(f"  FAILED: {k}")
    if n_pass == n_total:
        print("All tests passed.")


if __name__ == "__main__":
    main()
