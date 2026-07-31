# mypy: ignore-errors
"""
DIAGNOSTIC SCRIPT — not pytest-collected.

The dtype-matrix gates (storage × compute_dtype matrix on every
compose kernel + cache-key distinctness on the lru_cached helpers in
``enclosure_arithmetic``) have been migrated to the hardened pytest
battery at:

  ``tests/integration/test_compose_kernels_dtype_matrix.py``

Original purpose of this file (correctness vs Python reference,
multi-shape smoke, JAX-vs-Warp pipeline comparison, and benchmarks)
remains for ad-hoc inspection during kernel development.

Unified tests for polynomial composition kernels.

Groups:
  A: inner=1 x outer={2,3} -- exact, no reduction
  B: inner=outer=N for N in {1,2,3}

Coverage per group:
  1. Warp kernel correctness vs Python reference
  2. Multi-shape smoke test
  3. JAX vs Warp vs Fused-Warp (Group B N=2)
  4. Optional benchmarks (--bench)

Usage:
  python test_compose_unified.py          # correctness only
  python test_compose_unified.py --bench  # + benchmarks
"""

import os
import sys
import time
import argparse
from math import factorial
import numpy as np

import jax
import jax.numpy as jnp
import pytest
import warp as wp

pytestmark = pytest.mark.warp

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))

from jnp_bounds.utils.dim_degree_coefficients import (
    dim_degree_to_coeff_len_cache,
    dim_degree_to_exponents_cache,
)
from jnp_bounds.utils.integer_power import integer_power_helper_cache
from jnp_bounds.utils.degree_reduction import degree_reduction_cache
from jnp_bounds.warp_kernels.compose_polynomials.builder import build_compose_kernel


def _as_int(value):
    try:
        return int(value)
    except Exception as exc:
        raise ValueError(
            f"expected an integer-compatible value, got {value!r}"
        ) from exc


def _as_float(value):
    try:
        return float(value)
    except Exception as exc:
        raise ValueError(f"expected a float-compatible value, got {value!r}") from exc


def _mul_ii(a, b, cast=float):
    """Interval x interval multiplication."""
    v = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]]
    return [cast(min(v)), cast(max(v))]


def _mul_si(s, a, cast=float):
    """Scalar x interval multiplication."""
    v = [a[0] * s, a[1] * s]
    return [cast(min(v)), cast(max(v))]


def _sq_i(a, cast=float):
    """Interval squared (tight)."""
    sq = [a[0] ** 2, a[1] ** 2]
    m = 0 if (a[0] < 0 and a[1] > 0) else min(sq)
    return [cast(m), cast(max(sq))]


def _pow_i(a, n, cast=float):
    """Interval raised to integer power (matching kernel cascaded-squaring strategy)."""
    if n == 0:
        return [cast(1), cast(1)]
    if n == 1:
        return [cast(a[0]), cast(a[1])]
    if n == 2:
        return _sq_i(a, cast)
    if n == 3:
        return _mul_ii(_sq_i(a, cast), a, cast)
    if n == 4:
        sq = _sq_i(a, cast)
        return _sq_i(sq, cast)
    if n == 5:
        sq = _sq_i(a, cast)
        return _mul_ii(_sq_i(sq, cast), a, cast)
    if n == 6:
        cube = _mul_ii(_sq_i(a, cast), a, cast)
        return _sq_i(cube, cast)
    raise ValueError(f"Unsupported exponent {n} in _pow_i")


# ===================================================================
# Python references: Group A (inner deg1 x outer deg{2,3})
# ===================================================================


def python_compose_inner_deg1(outer_real, outer_intv, inner_real, dim, outer_degree):
    """
    Group A: linear inner x degree-N outer -> degree-N result (exact).

    outer_real: [p0, ..., p_{N-1}] (N = outer_degree values)
    outer_intv: [pN_l, pN_u]
    inner_real: [c0, c_{δ_dim}, c_{δ_{dim-1}}, ..., c_{δ_1}]  (grlex storage:
                positions 1..dim hold δ_dim..δ_1 in REVERSE variable order,
                matching ``dim_degree_to_exponents_cache``).  c0 forced to 0.

    Returns: (result_real, result_intv_flat)
      result_real: list of real coefficients for degrees 0..N-1
      result_intv_flat: flat [lower, upper, lower, upper, ...] for degree-N monomials
    """
    c = list(inner_real)
    c[0] = 0.0

    exps_all = dim_degree_to_exponents_cache.static[(dim, outer_degree)][0]
    num_real_out = dim_degree_to_coeff_len_cache[(dim, outer_degree - 1)]
    num_total_out = dim_degree_to_coeff_len_cache[(dim, outer_degree)]
    num_intv_out = num_total_out - num_real_out

    result_real = [0.0] * num_real_out
    result_intv = [0.0] * (num_intv_out * 2)

    for idx in range(num_total_out):
        exp_vec = exps_all[idx]
        deg = _as_int(sum(exp_vec))

        if deg == 0:
            result_real[0] = outer_real[0]
            continue

        # Multinomial coefficient: deg! / product(e_j!)
        mc = factorial(deg)
        for e in exp_vec:
            mc //= factorial(_as_int(e))

        # Product of c_{δ_{j+1}} ^ e_{j+1}.  Storage: δ_{j+1}'s coefficient
        # is at position ``dim - j`` (reverse-linear grlex).
        prod = 1.0
        for j in range(dim):
            if exp_vec[j] > 0:
                prod *= c[dim - j] ** _as_int(exp_vec[j])

        scalar = mc * prod

        if deg < outer_degree:
            result_real[idx] = outer_real[deg] * scalar
        else:
            intv_idx = idx - num_real_out
            if scalar >= 0:
                result_intv[2 * intv_idx] = outer_intv[0] * scalar
                result_intv[2 * intv_idx + 1] = outer_intv[1] * scalar
            else:
                result_intv[2 * intv_idx] = outer_intv[1] * scalar
                result_intv[2 * intv_idx + 1] = outer_intv[0] * scalar

    return result_real, result_intv


# ===================================================================
# Python references: Group B (inner=outer=N)
# ===================================================================


def python_compose_degree1_ref(outer_real, outer_intv, inner_intv_flat, dim):
    """
    Group B N=1: deg1 inner x deg1 outer -> deg1 result (exact).

    outer_real: [p0]
    outer_intv: [p1_l, p1_u]
    inner_intv_flat: [c1_0_l, c1_0_u, c1_1_l, c1_1_u, ...] (dim intervals, c0 forced to 0)

    Returns: (result_real, result_intv_flat)
    """
    result_real = [outer_real[0]]
    result_intv = []
    p1 = [outer_intv[0], outer_intv[1]]
    for i in range(dim):
        c1_i = [inner_intv_flat[2 * i], inner_intv_flat[2 * i + 1]]
        result_intv.extend(_mul_ii(p1, c1_i))
    return result_real, result_intv


def _build_power_metadata(dim, N, power):
    """Build grouped-task metadata for inner^power with degree-N reduction."""
    N_r_inner = dim_degree_to_coeff_len_cache[(dim, N - 1)]
    k_vec_all, _, inv_idx, m_coeff_all = integer_power_helper_cache.static[
        (dim, N, power)
    ]

    active = [i for i, k in enumerate(k_vec_all) if k[0] == 0]
    contribs = {
        c: [i for i, v in enumerate([inv_idx[j] for j in active]) if v == c]
        for c in {inv_idx[j] for j in active}
    }
    _, ind_exp_list = degree_reduction_cache.static[(dim, N * power, N)]

    grouped = {}
    for rule in ind_exp_list:
        target = _as_int(rule[0] - N_r_inner)
        for i in range(len(rule[1])):
            key = (target, tuple(_as_int(x) for x in rule[2][i]))
            if key not in grouped:
                grouped[key] = []
            for k_idx in contribs.get(rule[1][i], []):
                grouped[key].append(
                    {
                        "k": k_vec_all[active[k_idx]],
                        "m": m_coeff_all[active[k_idx]],
                    }
                )

    meta = {"targets": [], "starts": [0], "m": [], "k_flat": [], "z_flat": []}
    for (t, z), terms in grouped.items():
        meta["targets"].append(t)
        meta["z_flat"].extend(z)
        for term in terms:
            meta["m"].append(term["m"])
            meta["k_flat"].extend(term["k"][1:])
        meta["starts"].append(len(meta["m"]))

    return meta


def _build_composition_metadata(dim, N=2):
    """Build grouped-task metadata dict for all powers k=2..N in the composition."""
    N_r_inner = dim_degree_to_coeff_len_cache[(dim, N - 1)]
    N_total = dim_degree_to_coeff_len_cache[(dim, N)]
    meta_dict = {}
    for k in range(2, N + 1):
        meta_dict[k] = _build_power_metadata(dim, N, k)
    return meta_dict, N_r_inner, N_total


def _apply_grouped_tasks(
    meta,
    outer_coeff,
    is_interval,
    i_r,
    i_i_flat,
    tr_flat,
    N_r_inner,
    N_total,
    dim,
    res_i,
    cast,
):
    """Apply grouped task contributions to result interval coefficients.

    If is_interval, outer_coeff is [l, u] and uses _mul_ii.
    Otherwise, outer_coeff is a scalar and uses _mul_si.
    """
    for t in range(len(meta["targets"])):
        target = meta["targets"][t]
        acc = [cast(0), cast(0)]
        for i in range(meta["starts"][t], meta["starts"][t + 1]):
            m = meta["m"][i]
            p = [cast(1), cast(1)]
            for j in range(N_total - 1):
                exp = meta["k_flat"][i * (N_total - 1) + j]
                if exp > 0:
                    idx = j + 1
                    if idx < N_r_inner:
                        val = cast(i_r[idx] ** exp)
                        p = _mul_si(val, p, cast)
                    else:
                        j_adj = idx - N_r_inner
                        bv = [i_i_flat[2 * j_adj], i_i_flat[2 * j_adj + 1]]
                        p = _mul_ii(p, _pow_i(bv, exp, cast), cast)
            term = _mul_si(cast(m), p, cast)
            acc = [acc[0] + term[0], acc[1] + term[1]]

        if is_interval:
            carry = _mul_ii(outer_coeff, acc, cast)
        else:
            carry = _mul_si(outer_coeff, acc, cast)

        for d in range(dim):
            exp = meta["z_flat"][t * dim + d]
            if exp >= 1:
                z_intv = [tr_flat[2 * d], tr_flat[2 * d + 1]]
                carry = _mul_ii(carry, _pow_i(z_intv, exp, cast), cast)
        res_i[target * 2] += carry[0]
        res_i[target * 2 + 1] += carry[1]


def python_compose_degN_ref(
    o_r,
    o_i_v,
    i_r,
    i_i_flat,
    tr_flat,
    meta_dict,
    N_r_inner,
    dim,
    N_total,
    N,
    use_int=False,
):
    """
    Group B N={2,3} reference: composition with trust region reduction.

    Handles all powers:
      p0 + p1*inner + p2*inner^2 + ... + [pN]*inner^N

    meta_dict: {k: grouped_task_meta} for k=2..N from _build_composition_metadata.
    N: degree of the composition.
    """
    cast = int if use_int else float
    exps = dim_degree_to_exponents_cache.static[(dim, N)][0]

    # Degree 0 and 1: p0 + p1 * inner
    res_r = [cast(o_r[0])] + [cast(o_r[1] * x) for x in i_r[1:]]
    res_i = []
    for i in range(len(i_i_flat) // 2):
        v = _mul_si(o_r[1], [i_i_flat[2 * i], i_i_flat[2 * i + 1]], cast)
        res_i.extend(v)

    # Intermediate powers k = 2..N-1: p_k (real scalar) * inner^k
    for k in range(2, N):
        # Low-degree contributions (degree k < N): products of degree-1 real coeffs
        for m_idx in range(N_r_inner):
            exp_vec = exps[m_idx]
            total_deg = sum(_as_int(e) for e in exp_vec)
            if total_deg != k:
                continue
            mc = factorial(k)
            for e in exp_vec:
                mc //= factorial(_as_int(e))
            prod = 1.0
            for j in range(dim):
                if exp_vec[j] > 0:
                    prod *= i_r[j + 1] ** _as_int(exp_vec[j])
            res_r[m_idx] += cast(o_r[k] * mc * prod)

        # High-degree contributions (degree >= N): via grouped tasks
        _apply_grouped_tasks(
            meta_dict[k],
            o_r[k],
            False,
            i_r,
            i_i_flat,
            tr_flat,
            N_r_inner,
            N_total,
            dim,
            res_i,
            cast,
        )

    # Highest power k = N: [p_N] (interval) * inner^N via grouped tasks
    _apply_grouped_tasks(
        meta_dict[N],
        o_i_v,
        True,
        i_r,
        i_i_flat,
        tr_flat,
        N_r_inner,
        N_total,
        dim,
        res_i,
        cast,
    )

    return res_r, res_i


# ===================================================================
# Test: Group A — inner deg1 x outer deg{2,3}
# ===================================================================


def _check_group_a_correctness(dim, outer_degree, batch=1024, bench=False):
    """Verify Group A Warp kernel against Python reference."""
    tag = f"GroupA inner=1 outer={outer_degree} dim={dim}"
    device = "cuda:0"

    # Test data
    np.random.seed(42 + dim + outer_degree)
    inner_real = np.zeros(1 + dim, dtype=np.float64)
    inner_real[1:] = np.random.uniform(-2, 2, dim)

    outer_real = np.random.uniform(0.5, 3.0, outer_degree).astype(np.float64)
    outer_intv = np.sort(np.random.uniform(0.1, 2.0, 2)).astype(np.float64)

    # Python reference
    ref_r, ref_i = python_compose_inner_deg1(
        list(outer_real), list(outer_intv), list(inner_real), dim, outer_degree
    )

    # Warp kernel
    num_real_out = dim_degree_to_coeff_len_cache[(dim, outer_degree - 1)]
    num_total_out = dim_degree_to_coeff_len_cache[(dim, outer_degree)]
    num_intv_out = num_total_out - num_real_out
    wp_dtype = wp.float64

    kernel = build_compose_kernel(
        (batch,),
        jnp.float64,
        dim,
        inner_degree=1,
        outer_degree=outer_degree,
        return_jax_ffi_flag=False,
    )

    args = [
        wp.array(
            np.repeat(outer_real[:, None], batch, 1), dtype=wp_dtype, device=device
        ),
        wp.array(
            np.repeat(np.array([outer_intv[0]])[:, None], batch, 1),
            dtype=wp_dtype,
            device=device,
        ),
        wp.array(
            np.repeat(np.array([outer_intv[1]])[:, None], batch, 1),
            dtype=wp_dtype,
            device=device,
        ),
        wp.array(
            np.repeat(inner_real[:, None], batch, 1), dtype=wp_dtype, device=device
        ),
        wp.zeros((num_real_out, batch), dtype=wp_dtype, device=device),
        wp.zeros((num_intv_out, batch), dtype=wp_dtype, device=device),
        wp.zeros((num_intv_out, batch), dtype=wp_dtype, device=device),
    ]

    wp.launch(kernel, dim=batch, inputs=args, device=device)
    wp.synchronize()

    gpu_r = args[4].numpy()[:, 0]
    gpu_il = args[5].numpy()[:, 0]
    gpu_iu = args[6].numpy()[:, 0]
    gpu_i = []
    for k in range(len(gpu_il)):
        gpu_i.extend([gpu_il[k], gpu_iu[k]])

    real_ok = np.allclose(gpu_r, ref_r, atol=1e-10)
    intv_ok = np.allclose(gpu_i, ref_i, atol=1e-10)
    passed = real_ok and intv_ok
    print(f"[{'PASS' if passed else 'FAIL'}] {tag}")
    if not passed:
        print(f"  Ref Real:  {ref_r}")
        print(f"  GPU Real:  {list(gpu_r)}")
        print(f"  Ref Intv:  {ref_i}")
        print(f"  GPU Intv:  {gpu_i}")

    if bench and passed:
        iters = 100
        t0 = time.perf_counter()
        for _ in range(iters):
            wp.launch(kernel, dim=batch, inputs=args, device=device)
        wp.synchronize()
        dur = (time.perf_counter() - t0) / iters
        print(f"  Throughput: {batch / dur / 1e9:.2f} B poly/sec  ({dur * 1e6:.0f} us)")

    return passed


# ===================================================================
# Test: Group B N=1 — inner deg1 x outer deg1
# ===================================================================


def _check_group_b_n1_correctness(dim, batch=1024, bench=False):
    """Verify Group B N=1 Warp kernel against Python reference."""
    tag = f"GroupB N=1 dim={dim}"
    device = "cuda:0"

    np.random.seed(100 + dim)
    outer_real = np.random.uniform(1.0, 3.0, 1).astype(np.float64)
    outer_intv_l = np.random.uniform(0.5, 1.5, 1).astype(np.float64)
    outer_intv_u = outer_intv_l + np.random.uniform(0.5, 2.0, 1).astype(np.float64)
    inner_intv_l = np.random.uniform(-2.0, 0.0, dim).astype(np.float64)
    inner_intv_u = inner_intv_l + np.random.uniform(0.1, 2.0, dim).astype(np.float64)
    tr_l = np.full(dim, -1.0, dtype=np.float64)
    tr_u = np.full(dim, 1.0, dtype=np.float64)

    # Flat inner interval for reference
    inner_intv_flat = []
    for i in range(dim):
        inner_intv_flat.extend([inner_intv_l[i], inner_intv_u[i]])

    ref_r, ref_i = python_compose_degree1_ref(
        list(outer_real), [outer_intv_l[0], outer_intv_u[0]], inner_intv_flat, dim
    )

    wp_dtype = wp.float64
    kernel = build_compose_kernel(
        (batch,),
        jnp.float64,
        dim,
        inner_degree=1,
        outer_degree=1,
        return_jax_ffi_flag=False,
    )

    args = [
        wp.array(tr_l, dtype=wp_dtype, device=device),
        wp.array(tr_u, dtype=wp_dtype, device=device),
        wp.array(
            np.repeat(outer_real[:, None], batch, 1), dtype=wp_dtype, device=device
        ),
        wp.array(
            np.repeat(outer_intv_l[:, None], batch, 1), dtype=wp_dtype, device=device
        ),
        wp.array(
            np.repeat(outer_intv_u[:, None], batch, 1), dtype=wp_dtype, device=device
        ),
        wp.array(
            np.repeat(np.zeros((1,), dtype=np.float64)[:, None], batch, 1),
            dtype=wp_dtype,
            device=device,
        ),
        wp.array(
            np.repeat(inner_intv_l[:, None], batch, 1), dtype=wp_dtype, device=device
        ),
        wp.array(
            np.repeat(inner_intv_u[:, None], batch, 1), dtype=wp_dtype, device=device
        ),
    ]

    wp.launch(kernel, dim=batch, inputs=args, device=device)
    wp.synchronize()

    gpu_r = args[5].numpy()[:, 0]
    gpu_il = args[6].numpy()[:, 0]
    gpu_iu = args[7].numpy()[:, 0]
    gpu_i = []
    for k in range(len(gpu_il)):
        gpu_i.extend([gpu_il[k], gpu_iu[k]])

    real_ok = np.allclose(gpu_r, ref_r, atol=1e-10)
    intv_ok = np.allclose(gpu_i, ref_i, atol=1e-10)
    passed = real_ok and intv_ok
    print(f"[{'PASS' if passed else 'FAIL'}] {tag}")
    if not passed:
        print(f"  Ref Real:  {ref_r}")
        print(f"  GPU Real:  {list(gpu_r)}")
        print(f"  Ref Intv:  {ref_i}")
        print(f"  GPU Intv:  {gpu_i}")

    if bench and passed:
        iters = 100
        t0 = time.perf_counter()
        for _ in range(iters):
            wp.launch(kernel, dim=batch, inputs=args, device=device)
        wp.synchronize()
        dur = (time.perf_counter() - t0) / iters
        print(f"  Throughput: {batch / dur / 1e9:.2f} B poly/sec  ({dur * 1e6:.0f} us)")

    return passed


# ===================================================================
# Test: Group B N=2 — existing degree2 kernel
# ===================================================================


def _check_group_b_n2_correctness(
    dim, np_dtype, wp_dtype, jnp_dtype, batch, bench=False
):
    """Verify Group B N=2 Warp compose kernel against Python reference."""
    use_int = np.issubdtype(np_dtype, np.integer)
    tag = f"GroupB N=2 dim={dim} {np_dtype.__name__} batch={batch}"
    device = "cuda:0"

    meta, N_r_inner, N_total = _build_composition_metadata(dim, N=2)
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
        i_i_v = [_as_float(x) for x in range(10, 10 + num_intv_inner)]

    i_i_flat = []
    for x in i_i_v:
        i_i_flat.extend([x, x])
    tr_flat = []
    for d in range(dim):
        tr_flat.extend([tr_l[d], tr_u[d]])

    ref_r, ref_i = python_compose_degN_ref(
        o_r_v,
        o_i_v,
        i_r_v,
        i_i_flat,
        tr_flat,
        meta,
        N_r_inner,
        dim,
        N_total,
        N=2,
        use_int=use_int,
    )

    args = [
        wp.array(np.array(tr_l, dtype=np_dtype), dtype=wp_dtype, device=device),
        wp.array(np.array(tr_u, dtype=np_dtype), dtype=wp_dtype, device=device),
        wp.array(
            np.repeat(np.array(o_r_v, dtype=np_dtype)[:, None], batch, 1),
            dtype=wp_dtype,
            device=device,
        ),
        wp.array(
            np.repeat(np.array([o_i_v[0]], dtype=np_dtype)[:, None], batch, 1),
            dtype=wp_dtype,
            device=device,
        ),
        wp.array(
            np.repeat(np.array([o_i_v[1]], dtype=np_dtype)[:, None], batch, 1),
            dtype=wp_dtype,
            device=device,
        ),
        wp.array(
            np.repeat(np.array(i_r_v, dtype=np_dtype)[:, None], batch, 1),
            dtype=wp_dtype,
            device=device,
        ),
        wp.array(
            np.repeat(np.array(i_i_v, dtype=np_dtype)[:, None], batch, 1),
            dtype=wp_dtype,
            device=device,
        ),
        wp.array(
            np.repeat(np.array(i_i_v, dtype=np_dtype)[:, None], batch, 1),
            dtype=wp_dtype,
            device=device,
        ),
    ]

    kernel = build_compose_kernel(
        (batch,),
        jnp_dtype,
        dim,
        inner_degree=2,
        outer_degree=2,
        return_jax_ffi_flag=False,
    )
    wp.launch(kernel, dim=batch, inputs=args, device=device)
    wp.synchronize()

    gpu_r = args[5].numpy()[:, 0]
    lower_values = args[6].numpy()[:, 0]
    upper_values = args[7].numpy()[:, 0]
    gpu_i = []
    for i in range(len(lower_values)):
        gpu_i.extend([lower_values[i], upper_values[i]])

    cmp = np.array_equal if use_int else np.allclose
    real_ok = cmp(gpu_r, ref_r)
    intv_ok = cmp(gpu_i, ref_i)
    passed = real_ok and intv_ok
    print(f"[{'PASS' if passed else 'FAIL'}] {tag}")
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
        print(f"  Throughput: {batch / dur / 1e9:.2f} B poly/sec  ({dur * 1e6:.0f} us)")

    return passed


# ===================================================================
# Test: Group B N=3 — degree3 kernel
# ===================================================================


def _check_group_b_n3_correctness(dim, batch=1024, bench=False):
    """Verify Group B N=3 Warp kernel against Python reference."""
    tag = f"GroupB N=3 dim={dim}"
    device = "cuda:0"

    meta, N_r_inner, N_total = _build_composition_metadata(dim, N=3)
    num_intv_inner = N_total - N_r_inner

    np.random.seed(200 + dim)
    o_r_v = list(np.random.uniform(0.5, 3.0, 3).astype(np.float64))
    o_i_v = sorted(np.random.uniform(0.1, 2.0, 2).astype(np.float64).tolist())
    tr_l = [-1.0] * dim
    tr_u = [1.0] * dim
    i_r_v = [0.0] + list(np.random.uniform(-1.0, 1.0, N_r_inner - 1).astype(np.float64))
    i_i_mid = np.random.uniform(-1.0, 1.0, num_intv_inner).astype(np.float64)
    i_i_hw = np.random.uniform(0.01, 0.3, num_intv_inner).astype(np.float64)
    i_i_l = (i_i_mid - i_i_hw).tolist()
    i_i_u = (i_i_mid + i_i_hw).tolist()

    i_i_flat = []
    for k in range(num_intv_inner):
        i_i_flat.extend([i_i_l[k], i_i_u[k]])
    tr_flat = []
    for d in range(dim):
        tr_flat.extend([tr_l[d], tr_u[d]])

    ref_r, ref_i = python_compose_degN_ref(
        o_r_v, o_i_v, i_r_v, i_i_flat, tr_flat, meta, N_r_inner, dim, N_total, N=3
    )

    wp_dtype = wp.float64
    kernel = build_compose_kernel(
        (batch,),
        jnp.float64,
        dim,
        inner_degree=3,
        outer_degree=3,
        return_jax_ffi_flag=False,
    )

    args = [
        wp.array(np.array(tr_l, dtype=np.float64), dtype=wp_dtype, device=device),
        wp.array(np.array(tr_u, dtype=np.float64), dtype=wp_dtype, device=device),
        wp.array(
            np.repeat(np.array(o_r_v, dtype=np.float64)[:, None], batch, 1),
            dtype=wp_dtype,
            device=device,
        ),
        wp.array(
            np.repeat(np.array([o_i_v[0]], dtype=np.float64)[:, None], batch, 1),
            dtype=wp_dtype,
            device=device,
        ),
        wp.array(
            np.repeat(np.array([o_i_v[1]], dtype=np.float64)[:, None], batch, 1),
            dtype=wp_dtype,
            device=device,
        ),
        wp.array(
            np.repeat(np.array(i_r_v, dtype=np.float64)[:, None], batch, 1),
            dtype=wp_dtype,
            device=device,
        ),
        wp.array(
            np.repeat(np.array(i_i_l, dtype=np.float64)[:, None], batch, 1),
            dtype=wp_dtype,
            device=device,
        ),
        wp.array(
            np.repeat(np.array(i_i_u, dtype=np.float64)[:, None], batch, 1),
            dtype=wp_dtype,
            device=device,
        ),
    ]

    wp.launch(kernel, dim=batch, inputs=args, device=device)
    wp.synchronize()

    gpu_r = args[5].numpy()[:, 0]
    gpu_il = args[6].numpy()[:, 0]
    gpu_iu = args[7].numpy()[:, 0]
    gpu_i = []
    for k in range(len(gpu_il)):
        gpu_i.extend([gpu_il[k], gpu_iu[k]])

    real_ok = np.allclose(gpu_r, ref_r, atol=1e-10)
    intv_ok = np.allclose(gpu_i, ref_i, atol=1e-10)
    passed = real_ok and intv_ok
    print(f"[{'PASS' if passed else 'FAIL'}] {tag}")
    if not passed:
        print(f"  Ref Real:  {ref_r[:6]}")
        print(f"  GPU Real:  {list(gpu_r[:6])}")
        print(f"  Ref Intv:  {ref_i[:12]}")
        print(f"  GPU Intv:  {gpu_i[:12]}")

    if bench and passed:
        iters = 100
        t0 = time.perf_counter()
        for _ in range(iters):
            wp.launch(kernel, dim=batch, inputs=args, device=device)
        wp.synchronize()
        dur = (time.perf_counter() - t0) / iters
        print(f"  Throughput: {batch / dur / 1e9:.2f} B poly/sec  ({dur * 1e6:.0f} us)")

    return passed


# ===================================================================
# Test: Multi-shape smoke test
# ===================================================================


def _check_multi_shape_n2(dim=2):
    """Verify Group B N=2 kernel for various batch shapes."""
    device = "cuda:0"
    all_ok = True

    for data_shape in [(), (4,), (4, 4)]:
        total = 1
        for s in data_shape:
            total *= s
        N_r = dim_degree_to_coeff_len_cache[(dim, 1)]
        N_i = dim_degree_to_coeff_len_cache[(dim, 2)] - N_r

        def mk(rows):
            return wp.array(
                np.zeros((rows,) + data_shape, dtype=np.float32),
                dtype=wp.float32,
                device=device,
            )

        args = [
            wp.array(np.zeros(dim, dtype=np.float32), dtype=wp.float32, device=device),
            wp.array(np.zeros(dim, dtype=np.float32), dtype=wp.float32, device=device),
            mk(2),
            mk(1),
            mk(1),
            mk(N_r),
            mk(N_i),
            mk(N_i),
        ]
        try:
            kernel = build_compose_kernel(
                data_shape,
                jnp.float32,
                dim,
                inner_degree=2,
                outer_degree=2,
                return_jax_ffi_flag=False,
            )
            wp.launch(kernel, dim=max(total, 1), inputs=args, device=device)
            wp.synchronize()
            print(f"[PASS] multi-shape N=2 {data_shape}")
        except Exception as e:
            print(f"[FAIL] multi-shape N=2 {data_shape}: {e}")
            all_ok = False

    return all_ok


# ===================================================================
# Test: JAX vs Warp vs Fused-Warp (Group B N=2)
# ===================================================================


def _check_jax_vs_warp(dim=3, batch_size=10000, bench=False, n_bench_iters=20):
    """Compare JAX, Warp-compose, and Fused-Warp pipelines for N=2."""
    from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic
    from jnp_bounds.types import Interval, MixedIntervalPolynomial
    from jnp_bounds.elementwise_functions import (
        SIGMOID,
        SOFTPLUS,
        EXP,
        SWISH,
        FUNCTION_NAME_MAP,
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
    compose_ffi = build_compose_kernel(
        (batch_size,), dtype, dim, inner_degree=2, outer_degree=2
    )

    def _jax_pipeline(ea, encl_fn, poly, tr, func):
        x0 = poly.real_coeffs[0]
        arg_range = ipoly.enclose_in_trust_region(
            poly, tr, max_degree=0
        ).interval_coeffs[0]
        enc = jax.vmap(encl_fn, in_axes=(None, 0, 0, None), out_axes=1)(
            func, x0, arg_range, 2
        )
        return ipoly.enclose_in_trust_region(
            ipoly.compose_polynomials(enc, poly, dim_inner=ea.dim), tr, max_degree=2
        )

    def _warp_pipeline(ea, encl_fn, poly, tr, compose_ffi, func):
        x0 = poly.real_coeffs[0]
        arg_range = ipoly.enclose_in_trust_region(
            poly, tr, max_degree=0
        ).interval_coeffs[0]
        enc = jax.vmap(encl_fn, in_axes=(None, 0, 0, None), out_axes=1)(
            func, x0, arg_range, 2
        )
        r, il, iu = compose_ffi(
            tr.lower,
            tr.upper,
            enc.real_coeffs,
            enc.interval_coeffs.lower,
            enc.interval_coeffs.upper,
            poly.real_coeffs,
            poly.interval_coeffs.lower,
            poly.interval_coeffs.upper,
        )
        return MixedIntervalPolynomial(
            real_coeffs=r, interval_coeffs=Interval(lower=il, upper=iu)
        )

    def _fused_pipeline(poly, tr, fused_ffi):
        r, il, iu = fused_ffi(
            tr.lower,
            tr.upper,
            poly.real_coeffs,
            poly.interval_coeffs.lower,
            poly.interval_coeffs.upper,
        )
        return MixedIntervalPolynomial(
            real_coeffs=r, interval_coeffs=Interval(lower=il, upper=iu)
        )

    funcs = [
        (SIGMOID, "sigmoid"),
        (SOFTPLUS, "softplus"),
        (EXP, "exp"),
        (SWISH, "swish"),
    ]
    key = jax.random.PRNGKey(0)
    all_ok = True

    for target_func, func_name in funcs:
        key, k1, k2 = jax.random.split(key, 3)
        real_coeffs = (
            jax.random.normal(k1, shape=(num_real, batch_size), dtype=dtype) * 0.1
        )
        real_coeffs = real_coeffs.at[0].set(0.0)
        intv_mid = (
            jax.random.normal(k2, shape=(num_intv, batch_size), dtype=dtype) * 0.1
        )
        intv_hw = (
            jax.random.uniform(k2, shape=(num_intv, batch_size), dtype=dtype) * 0.01
        )
        input_poly = MixedIntervalPolynomial(
            real_coeffs=real_coeffs,
            interval_coeffs=Interval(intv_mid - intv_hw, intv_mid + intv_hw),
        )

        fused_ffi = build_compose_kernel(
            (batch_size,),
            dtype,
            dim,
            inner_degree=2,
            outer_degree=2,
            function_index=FUNCTION_NAME_MAP[func_name],
        )

        jax_fn = jax.jit(
            lambda p: _jax_pipeline(
                ea, get_elementwise_taylor_enclosure, p, tr, func=target_func
            )
        )
        warp_fn = jax.jit(
            lambda p: _warp_pipeline(
                ea,
                get_elementwise_taylor_enclosure,
                p,
                tr,
                compose_ffi,
                func=target_func,
            )
        )
        fused_fn = jax.jit(lambda p: _fused_pipeline(p, tr, fused_ffi))

        res_jax = jax_fn(input_poly)
        res_jax.real_coeffs.block_until_ready()
        res_warp = warp_fn(input_poly)
        res_warp.real_coeffs.block_until_ready()
        res_fused = fused_fn(input_poly)
        res_fused.real_coeffs.block_until_ready()

        d_real = _as_float(jnp.abs(res_jax.real_coeffs - res_warp.real_coeffs).max())
        d_il = _as_float(
            jnp.abs(
                res_jax.interval_coeffs.lower - res_warp.interval_coeffs.lower
            ).max()
        )
        d_iu = _as_float(
            jnp.abs(
                res_jax.interval_coeffs.upper - res_warp.interval_coeffs.upper
            ).max()
        )
        d_real_f = _as_float(jnp.abs(res_jax.real_coeffs - res_fused.real_coeffs).max())
        d_il_f = _as_float(
            jnp.abs(
                res_jax.interval_coeffs.lower - res_fused.interval_coeffs.lower
            ).max()
        )
        d_iu_f = _as_float(
            jnp.abs(
                res_jax.interval_coeffs.upper - res_fused.interval_coeffs.upper
            ).max()
        )

        tol = 1e-4
        warp_ok = d_real < tol and d_il < tol and d_iu < tol
        fused_ok = d_real_f < tol and d_il_f < tol and d_iu_f < tol
        ok = warp_ok and fused_ok
        if not ok:
            all_ok = False
        print(
            f"[{'PASS' if ok else 'FAIL'}] jax-vs-warp {func_name:10s}"
            f"  compose=[{d_real:.1e},{d_il:.1e},{d_iu:.1e}]"
            f"  fused=[{d_real_f:.1e},{d_il_f:.1e},{d_iu_f:.1e}]"
        )

        if bench:
            for label, fn in [("JAX", jax_fn), ("Warp", warp_fn), ("Fused", fused_fn)]:
                t0 = time.perf_counter()
                for _ in range(n_bench_iters):
                    r = fn(input_poly)
                    r.real_coeffs.block_until_ready()
                dur = (time.perf_counter() - t0) / n_bench_iters
                print(
                    f"    {label:6s}: {dur * 1000:.3f} ms  ({batch_size / dur / 1e6:.1f} M/sec)"
                )

    return all_ok


# ===================================================================
# Test: FFI-wrapped kernel correctness under jax.vmap
# -------------------------------------------------------------------
# Regression test for the vmap bug fixed in commit 527db15: under
# jax.vmap with `vmap_method='broadcast_all'`, the FFI collapsed the
# batch dim into the leading array axis, but ArrayAccessor's 2D
# reader indexed ``input[coef_idx, tid]`` ignoring that collapse and
# only touched the first batch element's rows. Silently-wrong output
# for every batch element except batch[0]; compounded to NaN on
# multi-layer pipelines.
#
# This test exercises the exact combination that triggered the bug:
#   (a) kernel built via build_compose_kernel(return_jax_ffi_flag=True)
#   (b) wrapped in jax.vmap over a fresh batch axis
#   (c) data_shape smaller than the vmap batch size (so the FFI really
#       does collapse a batch dim rather than just treating the vmap
#       axis as already-present batching).
# ===================================================================


def _vmap_check_group_b(
    dim, dtype, inner_degree, function_name, batch=8, features=16, tol=None
):
    """Run fused Group B (inner=outer=N) under jax.vmap, compare per
    batch element against ipoly.compose_polynomials. Returns bool pass.
    """
    from jnp_bounds.elementwise_functions import FUNCTION_NAME_MAP, FunctionId
    from jnp_bounds import mixed_polynomials_arithmetic as ipoly
    from jnp_bounds.primitive_enclosures import get_elementwise_taylor_enclosure
    from jnp_bounds.types import MixedIntervalPolynomial
    from jnp_bounds.interval_arithmetic import Interval

    N = inner_degree
    num_real = dim_degree_to_coeff_len_cache[(dim, N - 1)]
    num_intv = dim_degree_to_coeff_len_cache[(dim, N)] - num_real
    fid = FunctionId(function_name, 0)
    func_index = FUNCTION_NAME_MAP[function_name]

    tr = Interval(
        lower=jnp.full((dim,), -0.3, dtype=dtype),
        upper=jnp.full((dim,), 0.3, dtype=dtype),
    )

    key = jax.random.PRNGKey(7 + N + dim)
    k1, k2, k3 = jax.random.split(key, 3)
    real_coeffs = jax.random.normal(k1, (batch, num_real, features), dtype) * 0.1
    intv_mid = jax.random.normal(k2, (batch, num_intv, features), dtype) * 0.1
    intv_hw = jax.random.uniform(k3, (batch, num_intv, features), dtype) * 0.02

    warp_ffi = build_compose_kernel(
        (features,),
        dtype,
        dim,
        inner_degree=N,
        outer_degree=N,
        function_index=func_index,
        return_jax_ffi_flag=True,
    )

    def warp_per_sample(real, ilow, ihigh):
        return warp_ffi(tr.lower, tr.upper, real, ilow, ihigh)

    def jax_ref(real, ilow, ihigh):
        poly = MixedIntervalPolynomial(
            real_coeffs=real, interval_coeffs=Interval(lower=ilow, upper=ihigh)
        )
        x0 = poly.real_coeffs[0]
        arg_rng = ipoly.enclose_in_trust_region(poly, tr, 0).interval_coeffs[0]
        enc = jax.vmap(
            lambda xx, rr: get_elementwise_taylor_enclosure(fid, xx, rr, N),
            in_axes=(0, 0),
            out_axes=1,
        )(x0, arg_rng)
        return ipoly.enclose_in_trust_region(
            ipoly.compose_polynomials(enc, poly, dim_inner=dim), tr, N
        )

    ref_fn = jax.jit(jax.vmap(jax_ref, in_axes=(0, 0, 0)))
    warp_fn = jax.jit(jax.vmap(warp_per_sample, in_axes=(0, 0, 0)))
    ref = ref_fn(real_coeffs, intv_mid - intv_hw, intv_mid + intv_hw)
    r, il, iu = warp_fn(real_coeffs, intv_mid - intv_hw, intv_mid + intv_hw)
    jax.block_until_ready((ref, r, il, iu))

    worst_real = _as_float(jnp.max(jnp.abs(ref.real_coeffs - r)))
    # bounds tolerance: fp32 compose has ~1e-3 drift, fp64 ~1e-10
    if tol is None:
        tol = 1e-3 if dtype == jnp.float32 else 1e-10
    # across-batch std of the leading coef proves outputs aren't aliasing
    cross_std = _as_float(jnp.std(r[:, 0, 0]))
    ok = worst_real < tol and cross_std > 1e-6

    label = f"B{N} dim={dim} {dtype.dtype.name:>7s}"
    print(
        f"[{'PASS' if ok else 'FAIL'}] {label}  "
        f"real diff={worst_real:.2e}  cross-batch std={cross_std:.2e}"
    )
    return ok


def _vmap_check_group_a(
    dim, dtype, outer_degree, function_name, batch=8, features=16, tol=None
):
    """Run fused Group A (inner=1, outer>1) under jax.vmap."""
    from jnp_bounds.elementwise_functions import FUNCTION_NAME_MAP, FunctionId
    from jnp_bounds import mixed_polynomials_arithmetic as ipoly
    from jnp_bounds.primitive_enclosures import get_elementwise_taylor_enclosure
    from jnp_bounds.types import MixedIntervalPolynomial
    from jnp_bounds.interval_arithmetic import Interval

    num_real_in = dim_degree_to_coeff_len_cache[(dim, 1)]
    num_real_out = dim_degree_to_coeff_len_cache[(dim, outer_degree - 1)]
    num_intv_out = dim_degree_to_coeff_len_cache[(dim, outer_degree)] - num_real_out
    fid = FunctionId(function_name, 0)
    func_index = FUNCTION_NAME_MAP[function_name]

    tr = Interval(
        lower=jnp.full((dim,), -0.3, dtype=dtype),
        upper=jnp.full((dim,), 0.3, dtype=dtype),
    )

    key = jax.random.PRNGKey(11 + outer_degree + dim)
    real_coeffs = jax.random.normal(key, (batch, num_real_in, features), dtype) * 0.1

    warp_ffi = build_compose_kernel(
        (features,),
        dtype,
        dim,
        inner_degree=1,
        outer_degree=outer_degree,
        function_index=func_index,
        return_jax_ffi_flag=True,
    )

    def warp_per_sample(real):
        out_r_init = jnp.zeros((num_real_out, features), dtype)
        out_il_init = jnp.zeros((num_intv_out, features), dtype)
        out_iu_init = jnp.zeros((num_intv_out, features), dtype)
        return warp_ffi(tr.lower, tr.upper, real, out_r_init, out_il_init, out_iu_init)

    def jax_ref(real):
        poly = MixedIntervalPolynomial(
            real_coeffs=real,
            interval_coeffs=Interval(
                jnp.zeros((0, features), dtype), jnp.zeros((0, features), dtype)
            ),
        )
        x0 = poly.real_coeffs[0]
        arg_rng = ipoly.enclose_in_trust_region(poly, tr, 0).interval_coeffs[0]
        enc = jax.vmap(
            lambda xx, rr: get_elementwise_taylor_enclosure(fid, xx, rr, outer_degree),
            in_axes=(0, 0),
            out_axes=1,
        )(x0, arg_rng)
        return ipoly.enclose_in_trust_region(
            ipoly.compose_polynomials(enc, poly, dim_inner=dim), tr, outer_degree
        )

    ref_fn = jax.jit(jax.vmap(jax_ref, in_axes=(0,)))
    warp_fn = jax.jit(jax.vmap(warp_per_sample, in_axes=(0,)))
    ref = ref_fn(real_coeffs)
    r, il, iu = warp_fn(real_coeffs)
    jax.block_until_ready((ref, r, il, iu))

    worst_real = _as_float(jnp.max(jnp.abs(ref.real_coeffs - r)))
    if tol is None:
        tol = 1e-3 if dtype == jnp.float32 else 1e-10
    cross_std = _as_float(jnp.std(r[:, 0, 0]))
    ok = worst_real < tol and cross_std > 1e-6

    label = f"A outer={outer_degree} dim={dim} {dtype.dtype.name:>7s}"
    print(
        f"[{'PASS' if ok else 'FAIL'}] {label}  "
        f"real diff={worst_real:.2e}  cross-batch std={cross_std:.2e}"
    )
    return ok


def _check_jax_vmap_correctness(batch=8, features=16, bench=False):
    """Vmap regression matrix: (Group, dim, degree).

    Exercises the fused compose kernels through ``jax.vmap`` to guard
    against the FFI+vmap+ArrayAccessor indexing bug fixed in 527db15.

    Scope chosen to keep compile time bounded (<5 min total):
      * Group B at N ∈ {1, 2} and dim ∈ {1, 2, 3}
      * Group A at outer=2 and dim ∈ {1, 2, 3}
      * A sparse check at N=3 (Group B dim=1, Group A outer=3 dim=3)
        to surface vmap breakage if it exists at degree 3; fuller
        degree-3 numerical validation lives in test_group_b_n3_correctness
        (which exercises the same kernel body directly without FFI).
      * fp32 only; the reader fix is dtype-agnostic (static integer
        index arithmetic) and fp64 would require enabling jax_enable_x64
        which triggers an unrelated pre-existing dtype-promotion bug
        in ``primitive_enclosures.get_elementwise_taylor_enclosure``.

    The key regression guard is the cross-batch std check: the pre-fix
    bug made every batch element equal to batch[0], so ``std > 1e-6``
    catches aliasing even when numerical drift would mask tolerance
    failures.
    """
    all_ok = True
    dtype = jnp.float32

    # Group B: inner == outer == N
    for N in [1, 2]:
        for dim in [1, 2, 3]:
            ok = _vmap_check_group_b(
                dim=dim,
                dtype=dtype,
                inner_degree=N,
                function_name="swish",
                batch=batch,
                features=features,
            )
            all_ok = all_ok and ok

    # Group B degree-3: sparse check (full matrix too slow to compile).
    ok = _vmap_check_group_b(
        dim=1,
        dtype=dtype,
        inner_degree=3,
        function_name="swish",
        batch=batch,
        features=features,
    )
    all_ok = all_ok and ok

    # Group A outer=2 (hot-path first-layer case): all dims.
    for dim in [1, 2, 3]:
        ok = _vmap_check_group_a(
            dim=dim,
            dtype=dtype,
            outer_degree=2,
            function_name="swish",
            batch=batch,
            features=features,
        )
        all_ok = all_ok and ok

    # Group A outer=3: sparse check.
    ok = _vmap_check_group_a(
        dim=3,
        dtype=dtype,
        outer_degree=3,
        function_name="swish",
        batch=batch,
        features=features,
    )
    all_ok = all_ok and ok

    return all_ok


# ===================================================================
# Test: Fused smoke tests — all variants
# ===================================================================


def _check_fused_b1(dim, batch=64, bench=False):
    """Smoke test for fused Group B N=1 kernel (zero-input correctness)."""
    from jnp_bounds.elementwise_functions import FUNCTION_NAME_MAP

    tag = f"Fused B1 dim={dim}"
    device = "cuda:0"

    wp_dtype = wp.float64
    tr_l = np.full(dim, -1.0, dtype=np.float64)
    tr_u = np.full(dim, 1.0, dtype=np.float64)

    test_cases = [
        ("exp", 0.0, 1.0),
        ("exp", 1.0, np.exp(1.0)),
        ("sigmoid", 0.0, 0.5),
        ("softplus", 0.0, np.log(2.0)),
    ]

    all_ok = True
    for func_name, x0, expected_p0 in test_cases:
        func_idx = FUNCTION_NAME_MAP[func_name]
        kernel = build_compose_kernel(
            (batch,),
            jnp.float64,
            dim,
            inner_degree=1,
            outer_degree=1,
            function_index=func_idx,
            return_jax_ffi_flag=False,
        )

        inner_real = np.full((1, batch), x0, dtype=np.float64)
        inner_intv_l = np.zeros((dim, batch), dtype=np.float64)
        inner_intv_u = np.zeros((dim, batch), dtype=np.float64)

        args = [
            wp.array(tr_l, dtype=wp_dtype, device=device),
            wp.array(tr_u, dtype=wp_dtype, device=device),
            wp.array(inner_real, dtype=wp_dtype, device=device),
            wp.array(inner_intv_l, dtype=wp_dtype, device=device),
            wp.array(inner_intv_u, dtype=wp_dtype, device=device),
        ]

        wp.launch(kernel, dim=batch, inputs=args, device=device)
        wp.synchronize()

        result_real = args[2].numpy()
        result_intv_l = args[3].numpy()
        result_intv_u = args[4].numpy()

        p0 = result_real[0, 0]
        p0_ok = np.isclose(p0, expected_p0, atol=1e-10)
        intv_zero = np.allclose(result_intv_l[:, 0], 0, atol=1e-10) and np.allclose(
            result_intv_u[:, 0], 0, atol=1e-10
        )
        finite = (
            np.all(np.isfinite(result_real))
            and np.all(np.isfinite(result_intv_l))
            and np.all(np.isfinite(result_intv_u))
        )

        if not (p0_ok and intv_zero and finite):
            all_ok = False
            print(
                f"  {func_name}(x0={x0}): p0={p0:.10f} expected={expected_p0:.10f}"
                f" intv_zero={intv_zero} finite={finite}"
            )

    print(f"[{'PASS' if all_ok else 'FAIL'}] {tag}")
    return all_ok


def _check_fused_b3(dim, batch=64, bench=False):
    """Smoke test for fused Group B N=3 kernel (zero-input correctness)."""
    from jnp_bounds.elementwise_functions import FUNCTION_NAME_MAP

    tag = f"Fused B3 dim={dim}"
    device = "cuda:0"

    wp_dtype = wp.float64
    num_real = dim_degree_to_coeff_len_cache[(dim, 2)]
    num_intv = dim_degree_to_coeff_len_cache[(dim, 3)] - num_real

    tr_l = np.full(dim, -1.0, dtype=np.float64)
    tr_u = np.full(dim, 1.0, dtype=np.float64)

    test_cases = [
        ("exp", 0.0, 1.0),
        ("sigmoid", 0.0, 0.5),
        ("softplus", 0.0, np.log(2.0)),
    ]

    all_ok = True
    for func_name, x0, expected_p0 in test_cases:
        func_idx = FUNCTION_NAME_MAP[func_name]
        kernel = build_compose_kernel(
            (batch,),
            jnp.float64,
            dim,
            inner_degree=3,
            outer_degree=3,
            function_index=func_idx,
            return_jax_ffi_flag=False,
        )

        inner_real = np.zeros((num_real, batch), dtype=np.float64)
        inner_real[0, :] = x0
        inner_intv_l = np.zeros((num_intv, batch), dtype=np.float64)
        inner_intv_u = np.zeros((num_intv, batch), dtype=np.float64)

        args = [
            wp.array(tr_l, dtype=wp_dtype, device=device),
            wp.array(tr_u, dtype=wp_dtype, device=device),
            wp.array(inner_real, dtype=wp_dtype, device=device),
            wp.array(inner_intv_l, dtype=wp_dtype, device=device),
            wp.array(inner_intv_u, dtype=wp_dtype, device=device),
        ]

        wp.launch(kernel, dim=batch, inputs=args, device=device)
        wp.synchronize()

        result_real = args[2].numpy()
        result_intv_l = args[3].numpy()
        result_intv_u = args[4].numpy()

        p0 = result_real[0, 0]
        p0_ok = np.isclose(p0, expected_p0, atol=1e-10)
        other_real_zero = np.allclose(result_real[1:, 0], 0, atol=1e-10)
        intv_zero = np.allclose(result_intv_l[:, 0], 0, atol=1e-10) and np.allclose(
            result_intv_u[:, 0], 0, atol=1e-10
        )
        finite = (
            np.all(np.isfinite(result_real))
            and np.all(np.isfinite(result_intv_l))
            and np.all(np.isfinite(result_intv_u))
        )

        if not (p0_ok and other_real_zero and intv_zero and finite):
            all_ok = False
            print(
                f"  {func_name}(x0={x0}): p0={p0:.10f} expected={expected_p0:.10f}"
                f" real0={other_real_zero} intv0={intv_zero}"
            )

    print(f"[{'PASS' if all_ok else 'FAIL'}] {tag}")
    return all_ok


def _check_fused_a(dim, outer_degree, batch=64, bench=False):
    """Smoke test for fused Group A kernel (zero-input correctness)."""
    from jnp_bounds.elementwise_functions import FUNCTION_NAME_MAP

    tag = f"Fused A outer={outer_degree} dim={dim}"
    device = "cuda:0"

    wp_dtype = wp.float64
    num_inner = 1 + dim
    num_real_out = dim_degree_to_coeff_len_cache[(dim, outer_degree - 1)]
    num_total_out = dim_degree_to_coeff_len_cache[(dim, outer_degree)]
    num_intv_out = num_total_out - num_real_out

    tr_l = np.full(dim, -1.0, dtype=np.float64)
    tr_u = np.full(dim, 1.0, dtype=np.float64)

    test_cases = [
        ("exp", 0.0, 1.0),
        ("sigmoid", 0.0, 0.5),
        ("softplus", 0.0, np.log(2.0)),
    ]

    all_ok = True
    for func_name, x0, expected_p0 in test_cases:
        func_idx = FUNCTION_NAME_MAP[func_name]
        kernel = build_compose_kernel(
            (batch,),
            jnp.float64,
            dim,
            inner_degree=1,
            outer_degree=outer_degree,
            function_index=func_idx,
            return_jax_ffi_flag=False,
        )

        inner_real = np.zeros((num_inner, batch), dtype=np.float64)
        inner_real[0, :] = x0
        result_real = np.zeros((num_real_out, batch), dtype=np.float64)
        result_intv_l = np.zeros((num_intv_out, batch), dtype=np.float64)
        result_intv_u = np.zeros((num_intv_out, batch), dtype=np.float64)

        args = [
            wp.array(tr_l, dtype=wp_dtype, device=device),
            wp.array(tr_u, dtype=wp_dtype, device=device),
            wp.array(inner_real, dtype=wp_dtype, device=device),
            wp.array(result_real, dtype=wp_dtype, device=device),
            wp.array(result_intv_l, dtype=wp_dtype, device=device),
            wp.array(result_intv_u, dtype=wp_dtype, device=device),
        ]

        wp.launch(kernel, dim=batch, inputs=args, device=device)
        wp.synchronize()

        out_real = args[3].numpy()
        out_intv_l = args[4].numpy()
        out_intv_u = args[5].numpy()

        p0 = out_real[0, 0]
        p0_ok = np.isclose(p0, expected_p0, atol=1e-10)
        other_real_zero = (
            np.allclose(out_real[1:, 0], 0, atol=1e-10) if num_real_out > 1 else True
        )
        intv_zero = np.allclose(out_intv_l[:, 0], 0, atol=1e-10) and np.allclose(
            out_intv_u[:, 0], 0, atol=1e-10
        )
        finite = (
            np.all(np.isfinite(out_real))
            and np.all(np.isfinite(out_intv_l))
            and np.all(np.isfinite(out_intv_u))
        )

        if not (p0_ok and other_real_zero and intv_zero and finite):
            all_ok = False
            print(
                f"  {func_name}(x0={x0}): p0={p0:.10f} expected={expected_p0:.10f}"
                f" real0={other_real_zero} intv0={intv_zero}"
            )

    print(f"[{'PASS' if all_ok else 'FAIL'}] {tag}")
    return all_ok


# ===================================================================
# Entry point
# ===================================================================


@pytest.mark.parametrize("dim,outer_degree", [(1, 2), (2, 3)])
def test_group_a_python_oracle(dim, outer_degree):
    assert _check_group_a_correctness(dim, outer_degree, batch=64), (
        f"Group A mismatch: dim={dim}, outer_degree={outer_degree}"
    )


@pytest.mark.parametrize("dim", [1, 2])
def test_group_b_n1_python_oracle(dim):
    assert _check_group_b_n1_correctness(dim, batch=64), (
        f"Group B N=1 mismatch: dim={dim}"
    )


@pytest.mark.parametrize(
    "dim,np_dtype,wp_dtype,jnp_dtype",
    [
        (1, np.float32, wp.float32, jnp.float32),
        (2, np.float64, wp.float64, jnp.float64),
    ],
)
def test_group_b_n2_python_oracle(dim, np_dtype, wp_dtype, jnp_dtype):
    assert _check_group_b_n2_correctness(
        dim, np_dtype, wp_dtype, jnp_dtype, batch=64
    ), f"Group B N=2 mismatch: dim={dim}, dtype={np_dtype}"


def test_group_b_n3_python_oracle():
    assert _check_group_b_n3_correctness(1, batch=64), "Group B N=3 mismatch: dim=1"


def main():
    parser = argparse.ArgumentParser(description="Unified compose-polynomial tests")
    parser.add_argument("--bench", action="store_true", help="Run benchmarks")
    args = parser.parse_args()

    wp.init()
    results = {}

    # --- Group A: inner=1, outer={2,3} ---
    print("\n" + "=" * 60)
    print("  Group A: inner deg1 x outer deg{2,3} (exact)")
    print("=" * 60)
    for outer_deg in [2, 3]:
        for dim in [1, 2, 3]:
            results[("A", outer_deg, dim)] = _check_group_a_correctness(
                dim, outer_deg, batch=1024, bench=args.bench
            )

    # --- Group B N=1 ---
    print("\n" + "=" * 60)
    print("  Group B N=1: inner=outer=deg1")
    print("=" * 60)
    for dim in [1, 2, 3]:
        results[("B1", dim)] = _check_group_b_n1_correctness(
            dim, batch=1024, bench=args.bench
        )

    # --- Group B N=2 (existing) ---
    print("\n" + "=" * 60)
    print("  Group B N=2: inner=outer=deg2 (existing)")
    print("=" * 60)
    for dim in [2, 3]:
        results[("B2", "f32", dim)] = _check_group_b_n2_correctness(
            dim, np.float32, wp.float32, jnp.float32, batch=1024, bench=args.bench
        )
        results[("B2", "i32", dim)] = _check_group_b_n2_correctness(
            dim, np.int32, wp.int32, jnp.int32, batch=1024, bench=args.bench
        )

    # --- Group B N=3 ---
    print("\n" + "=" * 60)
    print("  Group B N=3: inner=outer=deg3")
    print("=" * 60)
    for dim in [2, 3]:
        results[("B3", dim)] = _check_group_b_n3_correctness(
            dim, batch=1024, bench=args.bench
        )

    # --- Multi-shape ---
    print("\n" + "=" * 60)
    print("  Multi-shape smoke test (N=2)")
    print("=" * 60)
    results[("shapes",)] = _check_multi_shape_n2(dim=2)

    # --- JAX vs Warp vs Fused ---
    print("\n" + "=" * 60)
    print("  JAX vs Warp vs Fused-Warp (N=2)")
    print("=" * 60)
    results[("jax-vs-warp",)] = _check_jax_vs_warp(
        dim=3, batch_size=10000, bench=args.bench
    )

    # --- vmap correctness regression test ---
    print("\n" + "=" * 60)
    print("  JAX vmap over FFI-wrapped kernels (regression)")
    print("=" * 60)
    results[("vmap",)] = _check_jax_vmap_correctness(
        batch=8, features=16, bench=args.bench
    )

    # --- Fused Group B N=1 ---
    print("\n" + "=" * 60)
    print("  Fused Group B N=1 (smoke)")
    print("=" * 60)
    for dim in [1, 2, 3]:
        results[("fused_B1", dim)] = _check_fused_b1(dim, bench=args.bench)

    # --- Fused Group B N=3 ---
    print("\n" + "=" * 60)
    print("  Fused Group B N=3 (smoke)")
    print("=" * 60)
    for dim in [2]:
        results[("fused_B3", dim)] = _check_fused_b3(dim, bench=args.bench)

    # --- Fused Group A ---
    print("\n" + "=" * 60)
    print("  Fused Group A (smoke)")
    print("=" * 60)
    for outer_deg in [2, 3]:
        for dim in [1, 2, 3]:
            results[("fused_A", outer_deg, dim)] = _check_fused_a(
                dim, outer_deg, bench=args.bench
            )

    # --- Summary ---
    n_pass = sum(1 for v in results.values() if isinstance(v, bool) and v)
    n_fail = sum(1 for v in results.values() if isinstance(v, bool) and not v)
    n_skip = sum(1 for v in results.values() if v is None)
    n_total = len(results)
    print(f"\n{'=' * 60}")
    print(
        f"SUMMARY  {n_pass} passed / {n_fail} failed / {n_skip} skipped  (of {n_total})"
    )
    print("=" * 60)
    for k, v in results.items():
        if isinstance(v, bool) and not v:
            print(f"  FAILED: {k}")
    for k, v in results.items():
        if v is None:
            print(f"  SKIPPED: {k}")
    if n_fail == 0:
        print("All implemented tests passed.")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
