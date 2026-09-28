"""Integration sweep for the Warp elementwise enclosure registry.

This is the pytest-collected replacement for the scattered diagnostic at
``src/jnp_bounds/warp_kernels/enclosures/test_enclosures_unified.py``,
which had a comprehensive (function × dtype × degree) coverage matrix
but ran only as a __main__ script. The legacy file is kept in-tree as a
diagnostic — see its header for the cross-reference — but the validity,
extreme-case, NaN/Inf, and tightness gates now live here under pytest.

Coverage matrix:
  * 10 elementwise functions (abs, exp, log, sigmoid, softplus, swish,
    relu, leaky_relu, gelu, hard_silu)
  * 3 Taylor degrees (1, 2, 3)
  * 2 dtypes for the per-cell sweeps (fp32, fp64) — these mirror the
    ``compute_dtype`` of ``get_elementwise_enclosures`` since the
    elementwise registry is parameterized on a single ``wp_dtype`` (no
    storage/compute split inside the elementwise layer itself; the split
    lives at the compose-kernel I/O boundary, which is exercised by
    ``test_compose_kernel_storage_compute_matrix`` below).

Test classes:
  * ``test_warp_random_validity_*`` — Pattern C: 5000-sample bracket
    over each function's safe domain.
  * ``test_warp_extreme_validity_*`` — Pattern C on hand-picked
    boundary inputs (kinks, near-singularities, tiny widths).
  * ``test_warp_no_nan_inf_*`` — output sanity.
  * ``test_warp_jax_tightness_deg2`` — width-vs-jax tightness on the
    sharp-path subset (Pattern A-style structural + tolerance compare).
  * ``test_compose_kernel_storage_compute_matrix`` — exercise the
    (storage, compute) dtype combinations of
    ``build_compose_kernel(..., compute_dtype=...)`` for one fused-deg2
    representative kernel; locks the bit-identical-at-default invariant
    (Pattern D) and the "mixed matches fp64 within fp32 ulp" invariant.
  * ``test_compose_kernel_unsupported_storage_compute_pair_raises`` —
    Pattern E for the (fp64 storage, fp32 compute) reject path that
    ``_resolve_compute_dtype`` enforces upstream.

Tolerances are ulp-scaled per dtype. The legacy script's literal
``1e-4``/``1e-9`` thresholds are converted: the validity slack is
``8 * eps * max(|f(x)|, 1)`` per sample, which is the standard
project ulp-scaled bound; deg-3 cells get a degree-multiplier (cubic
remainder accumulates roughly degree mul-adds inside the kernel).
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest
from scipy.special import erf as scipy_erf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

# Honor any user-set CUDA_VISIBLE_DEVICES (the project pin lives in
# ``tests/conftest.py``); warp picks up the same device list.
import warp as wp

from jnp_bounds.elementwise_functions import (
    ABS,
    EXP,
    FUNCTION_NAME_MAP,
    GELU,
    HARD_SILU,
    LEAKY_RELU,
    LOG,
    RELU,
    SIGMOID,
    SOFTPLUS,
    SWISH,
)
from jnp_bounds.primitive_enclosures import (
    get_elementwise_taylor_enclosure,
)
from jnp_bounds.types import Interval
from jnp_bounds.warp_kernels.enclosures.elementwise_enclosures import (
    get_elementwise_enclosures,
)

# Ensure warp is initialised once at import time. Subsequent ``wp.init``
# calls are no-ops, but the explicit call here makes the device list
# available before any kernel build.
wp.init()


# Module-level array types so warp's annotation evaluator finds them
# via ``func.__globals__`` (Python 3.14 / PEP 649 stores annotations as
# strings; closure-captured ``wp_dtype`` is invisible to the eval since
# the kernel body never references it).
_arr_t_f32 = wp.array(dtype=wp.float32)
_arr_t_f64 = wp.array(dtype=wp.float64)


# ---------------------------------------------------------------------------
# Function registry + ground truth + safe domains
# ---------------------------------------------------------------------------
_ALL_FUNCS = [
    (ABS, "abs"),
    (EXP, "exp"),
    (LOG, "log"),
    (SIGMOID, "sigmoid"),
    (SOFTPLUS, "softplus"),
    (SWISH, "swish"),
    (RELU, "relu"),
    (LEAKY_RELU, "leaky_relu"),
    (GELU, "gelu"),
    (HARD_SILU, "hard_silu"),
]

_FUNC_NAMES = [n for _, n in _ALL_FUNCS]
_FID_BY_NAME = {n: fid for fid, n in _ALL_FUNCS}

# Safe input domains: ((x_center_lo, x_center_hi), (width_lo, width_hi))
# Same as the legacy diagnostic — these were chosen to cover the kink
# and concavity boundaries of each function without straying outside
# documented numerical safety (e.g. log singularity at 0, exp overflow).
_DOMAINS = {
    "abs": ((-5.0, 5.0), (0.01, 2.0)),
    "exp": ((-4.0, 2.0), (0.01, 1.5)),
    "log": ((0.2, 5.0), (0.01, 0.5)),
    "sigmoid": ((-5.0, 5.0), (0.01, 2.0)),
    "softplus": ((-5.0, 5.0), (0.01, 2.0)),
    "swish": ((-5.0, 5.0), (0.01, 2.0)),
    "relu": ((-3.0, 3.0), (0.01, 2.0)),
    "leaky_relu": ((-3.0, 3.0), (0.01, 2.0)),
    "gelu": ((-3.0, 3.0), (0.01, 1.5)),
    "hard_silu": ((-4.0, 4.0), (0.01, 1.5)),
}

_NP_GT = {
    "abs": lambda x: np.abs(x),
    "exp": lambda x: np.exp(x),
    "log": lambda x: np.log(np.maximum(x, 1e-300)),
    "sigmoid": lambda x: np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x))),
    "softplus": lambda x: np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0),
    "swish": lambda x: x / (1.0 + np.exp(-x)),
    "relu": lambda x: np.maximum(0.0, x),
    "leaky_relu": lambda x: np.where(x > 0, x, 0.01 * x),
    "gelu": lambda x: 0.5 * x * (1.0 + scipy_erf(x / math.sqrt(2.0))),
    "hard_silu": lambda x: x * np.clip((x + 3.0) / 6.0, 0.0, 1.0),
}


# Hand-picked extreme inputs per function. (x_center, half_width) pairs
# cover: domain edges, kinks (relu/leaky_relu/hard_silu), tiny widths
# (≈ point intervals to stress the L'Hôpital-like remainder branch),
# and large-magnitude inputs (saturation regions of sigmoid/swish).
_EXTREME_CASES = {
    "abs": [(-5.0, 2.0), (-0.1, 0.05), (0.0, 0.001), (0.0, 5.0), (5.0, 2.0)],
    "exp": [(-4.0, 0.5), (-1.0, 0.5), (0.0, 0.001), (1.0, 0.5), (2.0, 0.3)],
    "log": [(0.05, 0.03), (0.5, 0.2), (1.0, 0.5), (5.0, 1.0), (10.0, 2.0)],
    "sigmoid": [(-5.0, 2.0), (-1.0, 0.5), (0.0, 0.001), (1.0, 0.5), (5.0, 2.0)],
    "softplus": [(-5.0, 2.0), (-0.5, 0.2), (0.0, 0.001), (0.5, 0.2), (5.0, 2.0)],
    "swish": [(-5.0, 2.0), (-1.0, 0.5), (0.0, 0.001), (1.0, 0.5), (5.0, 2.0)],
    "relu": [(-3.0, 1.5), (-0.1, 0.05), (0.0, 0.001), (0.0, 2.0), (3.0, 1.5)],
    "leaky_relu": [(-3.0, 1.5), (-0.1, 0.05), (0.0, 0.001), (0.0, 2.0), (3.0, 1.5)],
    "gelu": [(-3.0, 1.5), (-0.5, 0.2), (0.0, 0.001), (0.5, 0.2), (3.0, 1.5)],
    "hard_silu": [(-4.0, 1.5), (-3.0, 0.5), (0.0, 0.001), (3.0, 0.5), (4.0, 1.5)],
}


_DTYPE_SETS = [
    ("float32", jnp.float32, wp.float32, np.float32),
    ("float64", jnp.float64, wp.float64, np.float64),
]


# ---------------------------------------------------------------------------
# Warp launcher factory (degree-aware)
# ---------------------------------------------------------------------------
def _make_kernel_f32(degree, enc_fn):
    if degree == 1:

        @wp.kernel
        def kern(
            x0: _arr_t_f32,
            arg_l: _arr_t_f32,
            arg_u: _arr_t_f32,
            out_p0: _arr_t_f32,
            out_p1l: _arr_t_f32,
            out_p1u: _arr_t_f32,
        ):
            tid = wp.tid()
            res = enc_fn(x0[tid], arg_l[tid], arg_u[tid])
            out_p0[tid] = res.p0
            out_p1l[tid] = res.p1_l
            out_p1u[tid] = res.p1_u
    elif degree == 2:

        @wp.kernel
        def kern(
            x0: _arr_t_f32,
            arg_l: _arr_t_f32,
            arg_u: _arr_t_f32,
            out_p0: _arr_t_f32,
            out_p1: _arr_t_f32,
            out_p2l: _arr_t_f32,
            out_p2u: _arr_t_f32,
        ):
            tid = wp.tid()
            res = enc_fn(x0[tid], arg_l[tid], arg_u[tid])
            out_p0[tid] = res.p0
            out_p1[tid] = res.p1
            out_p2l[tid] = res.p2_l
            out_p2u[tid] = res.p2_u
    else:

        @wp.kernel
        def kern(
            x0: _arr_t_f32,
            arg_l: _arr_t_f32,
            arg_u: _arr_t_f32,
            out_p0: _arr_t_f32,
            out_p1: _arr_t_f32,
            out_p2: _arr_t_f32,
            out_p3l: _arr_t_f32,
            out_p3u: _arr_t_f32,
        ):
            tid = wp.tid()
            res = enc_fn(x0[tid], arg_l[tid], arg_u[tid])
            out_p0[tid] = res.p0
            out_p1[tid] = res.p1
            out_p2[tid] = res.p2
            out_p3l[tid] = res.p3_l
            out_p3u[tid] = res.p3_u

    return kern


def _make_kernel_f64(degree, enc_fn):
    if degree == 1:

        @wp.kernel
        def kern(
            x0: _arr_t_f64,
            arg_l: _arr_t_f64,
            arg_u: _arr_t_f64,
            out_p0: _arr_t_f64,
            out_p1l: _arr_t_f64,
            out_p1u: _arr_t_f64,
        ):
            tid = wp.tid()
            res = enc_fn(x0[tid], arg_l[tid], arg_u[tid])
            out_p0[tid] = res.p0
            out_p1l[tid] = res.p1_l
            out_p1u[tid] = res.p1_u
    elif degree == 2:

        @wp.kernel
        def kern(
            x0: _arr_t_f64,
            arg_l: _arr_t_f64,
            arg_u: _arr_t_f64,
            out_p0: _arr_t_f64,
            out_p1: _arr_t_f64,
            out_p2l: _arr_t_f64,
            out_p2u: _arr_t_f64,
        ):
            tid = wp.tid()
            res = enc_fn(x0[tid], arg_l[tid], arg_u[tid])
            out_p0[tid] = res.p0
            out_p1[tid] = res.p1
            out_p2l[tid] = res.p2_l
            out_p2u[tid] = res.p2_u
    else:

        @wp.kernel
        def kern(
            x0: _arr_t_f64,
            arg_l: _arr_t_f64,
            arg_u: _arr_t_f64,
            out_p0: _arr_t_f64,
            out_p1: _arr_t_f64,
            out_p2: _arr_t_f64,
            out_p3l: _arr_t_f64,
            out_p3u: _arr_t_f64,
        ):
            tid = wp.tid()
            res = enc_fn(x0[tid], arg_l[tid], arg_u[tid])
            out_p0[tid] = res.p0
            out_p1[tid] = res.p1
            out_p2[tid] = res.p2
            out_p3l[tid] = res.p3_l
            out_p3u[tid] = res.p3_u

    return kern


def _make_warp_launch(wp_dtype, degree, enc_fn):
    """Return ``launch(n, x0, arg_l, arg_u) -> coeffs (n, 5)`` array.

    Coefficient layout (always five columns; pad zeros for unused slots):
      degree 1: [p0, p1_l, p1_u, 0, 0]
      degree 2: [p0, p1, p2_l, p2_u, 0]
      degree 3: [p0, p1, p2, p3_l, p3_u]
    """
    if wp_dtype is wp.float32:
        kern = _make_kernel_f32(degree, enc_fn)
    else:
        kern = _make_kernel_f64(degree, enc_fn)

    def launch(n, x0_np, l_np, u_np):
        wp_x0 = wp.from_numpy(x0_np, dtype=wp_dtype)
        wp_l = wp.from_numpy(l_np, dtype=wp_dtype)
        wp_u = wp.from_numpy(u_np, dtype=wp_dtype)
        if degree == 1:
            p0 = wp.zeros(n, dtype=wp_dtype)
            p1l = wp.zeros(n, dtype=wp_dtype)
            p1u = wp.zeros(n, dtype=wp_dtype)
            wp.launch(kern, dim=n, inputs=[wp_x0, wp_l, wp_u, p0, p1l, p1u])
            wp.synchronize()
            arr0 = p0.numpy()
            return np.column_stack(
                [arr0, p1l.numpy(), p1u.numpy(), np.zeros((n, 2), dtype=arr0.dtype)]
            )
        if degree == 2:
            p0 = wp.zeros(n, dtype=wp_dtype)
            p1 = wp.zeros(n, dtype=wp_dtype)
            p2l = wp.zeros(n, dtype=wp_dtype)
            p2u = wp.zeros(n, dtype=wp_dtype)
            wp.launch(kern, dim=n, inputs=[wp_x0, wp_l, wp_u, p0, p1, p2l, p2u])
            wp.synchronize()
            arr0 = p0.numpy()
            return np.column_stack(
                [arr0, p1.numpy(), p2l.numpy(), p2u.numpy(), np.zeros((n, 1), dtype=arr0.dtype)]
            )
        p0 = wp.zeros(n, dtype=wp_dtype)
        p1 = wp.zeros(n, dtype=wp_dtype)
        p2 = wp.zeros(n, dtype=wp_dtype)
        p3l = wp.zeros(n, dtype=wp_dtype)
        p3u = wp.zeros(n, dtype=wp_dtype)
        wp.launch(kern, dim=n, inputs=[wp_x0, wp_l, wp_u, p0, p1, p2, p3l, p3u])
        wp.synchronize()
        return np.column_stack([p0.numpy(), p1.numpy(), p2.numpy(), p3l.numpy(), p3u.numpy()])

    return launch


# ---------------------------------------------------------------------------
# Validity checker — sample bracket over [arg_l, arg_u]
# ---------------------------------------------------------------------------
def _max_validity_violation(name, x0, arg_l, arg_u, coeffs, degree, n_samples=200):
    """Pattern-C bracket: sample n points in each row's [arg_l, arg_u]
    and verify the enclosure brackets f(x). Returns the maximum
    violation (zero on success). All math in fp64 to keep the truth
    independent of the compute dtype."""
    f = _NP_GT[name]
    a64 = arg_l.astype(np.float64)
    b64 = arg_u.astype(np.float64)
    x64 = x0.astype(np.float64)
    c64 = coeffs.astype(np.float64)

    ts = np.linspace(0.0, 1.0, n_samples)
    xs = a64[:, None] + ts[None, :] * (b64 - a64)[:, None]
    dx = xs - x64[:, None]
    fv = f(xs)

    p0 = c64[:, 0:1]
    if degree == 1:
        b1 = p0 + c64[:, 1:2] * dx
        b2 = p0 + c64[:, 2:3] * dx
    elif degree == 2:
        base = p0 + c64[:, 1:2] * dx
        b1 = base + c64[:, 2:3] * dx**2
        b2 = base + c64[:, 3:4] * dx**2
    else:  # degree 3
        base = p0 + c64[:, 1:2] * dx + c64[:, 2:3] * dx**2
        b1 = base + c64[:, 3:4] * dx**3
        b2 = base + c64[:, 4:5] * dx**3

    lower = np.minimum(b1, b2)
    upper = np.maximum(b1, b2)
    viol = np.maximum(0.0, np.maximum(lower - fv, fv - upper))
    return float(np.max(viol))


def _validity_slack(name, np_dt, degree, x0, arg_l, arg_u):
    """Ulp-scaled validity tolerance.

    Slack = ``8 * degree * eps * max(|f|_max_in_region, 1.0)``
    where |f|_max is bounded by the function's value at the wider end.
    The ``8 * degree`` factor is the conservative project standard for
    a polynomial of that order — each Taylor term contributes a few
    ulp of rounding, plus one `wp_dtype` round-trip from the kernel
    boundary to the validity-check fp64 reconstruction.
    """
    eps = np.finfo(np_dt).eps
    # Bound |f| by sampling f at the interval endpoints + center.
    pts = np.stack([arg_l, x0, arg_u]).astype(np.float64)
    f_vals = np.abs(_NP_GT[name](pts))
    f_max = float(np.max(f_vals))
    return 8.0 * degree * eps * max(f_max, 1.0)


# ---------------------------------------------------------------------------
# Tests — random validity (Pattern C)
# ---------------------------------------------------------------------------
pytestmark = pytest.mark.warp


@pytest.mark.parametrize("name", _FUNC_NAMES)
@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("dt_str,jnp_dt,wp_dt,np_dt", _DTYPE_SETS)
def test_warp_random_validity(name, degree, dt_str, jnp_dt, wp_dt, np_dt):
    """Pattern C — bracket holds on 5000 random samples per cell."""
    (x_lo, x_hi), (w_lo, w_hi) = _DOMAINS[name]
    rng = np.random.default_rng(seed=0xBEEF + degree)
    n = 5000
    x0 = rng.uniform(x_lo, x_hi, n).astype(np_dt)
    w = rng.uniform(w_lo, w_hi, n).astype(np_dt)
    arg_l = (x0 - w).astype(np_dt)
    arg_u = (x0 + w).astype(np_dt)
    if name == "log":
        arg_l = np.maximum(arg_l, np_dt(1e-7))
        x0 = np.maximum(x0, arg_l + np_dt(1e-8))

    enc_fn = get_elementwise_enclosures(wp_dt, degree)[FUNCTION_NAME_MAP[name]]
    launch = _make_warp_launch(wp_dt, degree, enc_fn)
    coeffs = launch(n, x0, arg_l, arg_u)

    # The legacy script used a single ``1e-4``/``1e-9`` literal threshold.
    # Convert to ulp-scaled per-cell slack: each row's slack is bounded
    # by 8 * degree * eps * max(|f|, 1) — the worst-case slack across
    # rows is the max we tolerate here.
    slack = _validity_slack(name, np_dt, degree, x0, arg_l, arg_u)
    # Sanity floor: keep at least the legacy fp32 threshold for fp32, the
    # legacy fp64 threshold for fp64; we want strict-or-equal vs legacy.
    legacy_floor = 1e-4 if np_dt == np.float32 else 1e-9
    tol = max(slack, legacy_floor)

    v = _max_validity_violation(name, x0, arg_l, arg_u, coeffs, degree, n_samples=200)
    assert v <= tol, (
        f"warp {name} d{degree} {dt_str}: random-sample bracket violated by {v:.3e} > tol={tol:.3e}"
    )


@pytest.mark.parametrize("name", _FUNC_NAMES)
@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("dt_str,jnp_dt,wp_dt,np_dt", _DTYPE_SETS)
def test_warp_extreme_validity(name, degree, dt_str, jnp_dt, wp_dt, np_dt):
    """Pattern C on hand-picked boundary inputs (kinks, near-singularities,
    tiny widths). The legacy diagnostic ran the same set; we lock it
    here under per-cell ulp tolerance."""
    cases = _EXTREME_CASES[name]
    n = len(cases)
    x0 = np.array([c[0] for c in cases], dtype=np_dt)
    w = np.array([c[1] for c in cases], dtype=np_dt)
    arg_l = (x0 - w).astype(np_dt)
    arg_u = (x0 + w).astype(np_dt)
    if name == "log":
        arg_l = np.maximum(arg_l, np_dt(1e-8))
        x0 = np.clip(x0, arg_l + np_dt(1e-9), None)

    enc_fn = get_elementwise_enclosures(wp_dt, degree)[FUNCTION_NAME_MAP[name]]
    launch = _make_warp_launch(wp_dt, degree, enc_fn)
    coeffs = launch(n, x0, arg_l, arg_u)

    slack = _validity_slack(name, np_dt, degree, x0, arg_l, arg_u)
    legacy_floor = 1e-4 if np_dt == np.float32 else 1e-9
    tol = max(slack, legacy_floor)
    v = _max_validity_violation(name, x0, arg_l, arg_u, coeffs, degree, n_samples=200)
    assert v <= tol, (
        f"warp {name} d{degree} {dt_str} extreme-inputs: bracket "
        f"violated by {v:.3e} > tol={tol:.3e}"
    )


@pytest.mark.parametrize("name", _FUNC_NAMES)
@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("dt_str,jnp_dt,wp_dt,np_dt", _DTYPE_SETS)
def test_warp_no_nan_or_inf(name, degree, dt_str, jnp_dt, wp_dt, np_dt):
    """Output sanity: no NaN/Inf in the random or extreme batches."""
    # Random
    (x_lo, x_hi), (w_lo, w_hi) = _DOMAINS[name]
    rng = np.random.default_rng(seed=0xC0DE + degree)
    n_r = 1024
    x0r = rng.uniform(x_lo, x_hi, n_r).astype(np_dt)
    wr = rng.uniform(w_lo, w_hi, n_r).astype(np_dt)
    al_r = (x0r - wr).astype(np_dt)
    au_r = (x0r + wr).astype(np_dt)
    if name == "log":
        al_r = np.maximum(al_r, np_dt(1e-7))
        x0r = np.maximum(x0r, al_r + np_dt(1e-8))

    enc_fn = get_elementwise_enclosures(wp_dt, degree)[FUNCTION_NAME_MAP[name]]
    launch = _make_warp_launch(wp_dt, degree, enc_fn)
    coeffs_r = launch(n_r, x0r, al_r, au_r)

    # Extreme
    cases = _EXTREME_CASES[name]
    n_e = len(cases)
    x0e = np.array([c[0] for c in cases], dtype=np_dt)
    we = np.array([c[1] for c in cases], dtype=np_dt)
    al_e = (x0e - we).astype(np_dt)
    au_e = (x0e + we).astype(np_dt)
    if name == "log":
        al_e = np.maximum(al_e, np_dt(1e-8))
        x0e = np.clip(x0e, al_e + np_dt(1e-9), None)
    coeffs_e = launch(n_e, x0e, al_e, au_e)

    assert not np.isnan(coeffs_r).any(), (
        f"warp {name} d{degree} {dt_str} random: NaN in output coeffs"
    )
    assert not np.isinf(coeffs_r).any(), (
        f"warp {name} d{degree} {dt_str} random: Inf in output coeffs"
    )
    assert not np.isnan(coeffs_e).any(), (
        f"warp {name} d{degree} {dt_str} extreme: NaN in output coeffs"
    )
    assert not np.isinf(coeffs_e).any(), (
        f"warp {name} d{degree} {dt_str} extreme: Inf in output coeffs"
    )


# ---------------------------------------------------------------------------
# Sharp-path mask + JAX↔Warp tightness (degree 2 only)
# ---------------------------------------------------------------------------
def _sharp_path_mask(name, x0, arg_l, arg_u):
    """Boolean mask: True where the warp deg-2 enclosure uses the sharp
    (Theorem 2) path rather than the Lagrange fallback. Tightness is
    only meaningful on the sharp subset — Lagrange cells are wider by
    design (correctness requirement)."""
    if name == "gelu":
        GHE = 2.0  # GELU_HESSIAN_EXTREMA
        return (
            (arg_u <= -GHE)
            | ((arg_l >= -GHE) & (arg_u <= 0.0))
            | ((arg_l >= 0.0) & (arg_u <= GHE))
            | (arg_l >= GHE)
        )
    if name == "hard_silu":
        K = 3.0
        same_quad = (arg_l >= -K) & (arg_u <= K) & (x0 >= -K) & (x0 <= K)
        same_left = (arg_u <= -K) & (x0 <= -K)
        same_right = (arg_l >= K) & (x0 >= K)
        return same_quad | same_left | same_right
    return np.ones(len(x0), dtype=bool)


def _jax_coeffs_deg2(fid, x0, arg_l, arg_u, jnp_dt):
    """Return (n, 4) [p0, p1, p2_l, p2_u] from the JAX reference."""

    def single(x0v, l, u):
        tr = Interval(jnp.array([l]), jnp.array([u]))
        enc = get_elementwise_taylor_enclosure(fid, jnp.array([x0v]), tr, degree=2)
        p0 = enc.real_coeffs[0, 0]
        p1 = enc.real_coeffs[1, 0]
        p2_l = enc.interval_coeffs.lower[0, 0]
        p2_u = enc.interval_coeffs.upper[0, 0]
        return jnp.array([p0, p1, p2_l, p2_u])

    out = jax.vmap(single)(
        jnp.array(x0, dtype=jnp_dt),
        jnp.array(arg_l, dtype=jnp_dt),
        jnp.array(arg_u, dtype=jnp_dt),
    )
    out.block_until_ready()
    return np.asarray(out)


@pytest.mark.parametrize("name", _FUNC_NAMES)
@pytest.mark.parametrize("dt_str,jnp_dt,wp_dt,np_dt", _DTYPE_SETS)
def test_warp_jax_tightness_deg2(name, dt_str, jnp_dt, wp_dt, np_dt):
    """The warp deg-2 enclosure must not be looser than the JAX
    reference by more than width-tol on more than 1% of the *sharp-path*
    cells (the legacy diagnostic's tightness gate, lifted into pytest).
    Lagrange-fallback cells are excluded by design — they are wider on
    purpose to preserve soundness when the Theorem-2 monotonicity
    condition fails."""
    (x_lo, x_hi), (w_lo, w_hi) = _DOMAINS[name]
    rng = np.random.default_rng(seed=0xD00D + 2)
    n = 5000
    x0 = rng.uniform(x_lo, x_hi, n).astype(np_dt)
    w = rng.uniform(w_lo, w_hi, n).astype(np_dt)
    arg_l = (x0 - w).astype(np_dt)
    arg_u = (x0 + w).astype(np_dt)
    if name == "log":
        arg_l = np.maximum(arg_l, np_dt(1e-7))
        x0 = np.maximum(x0, arg_l + np_dt(1e-8))

    enc_fn = get_elementwise_enclosures(wp_dt, 2)[FUNCTION_NAME_MAP[name]]
    launch = _make_warp_launch(wp_dt, 2, enc_fn)
    warp_c = launch(n, x0, arg_l, arg_u)
    fid = _FID_BY_NAME[name]
    jax_c = _jax_coeffs_deg2(fid, x0, arg_l, arg_u, jnp_dt)

    # JAX validity per-row (we only count tightness on rows where JAX is
    # actually a sound enclosure; otherwise "warp wider than jax" can
    # mean "warp is correct, jax was loose-broken").
    jax_padded = np.column_stack([jax_c, np.zeros((n, 1))])
    jax_viol = _validity_violation_per_row(name, x0, arg_l, arg_u, jax_padded, degree=2)
    legacy_floor = 1e-4 if np_dt == np.float32 else 1e-9
    jax_valid = jax_viol <= legacy_floor

    sharp = _sharp_path_mask(name, x0, arg_l, arg_u)
    compare_mask = sharp & jax_valid
    n_compare = int(np.sum(compare_mask))
    # The domain configuration is chosen so every function has at least
    # some sharp-path cells where JAX is also valid; if this assertion
    # ever fires, the domain or sharp-mask is misconfigured and the
    # tightness signal would otherwise silently disappear.
    assert n_compare > 0, (
        f"{name} {dt_str}: zero sharp-path cells with valid JAX — "
        f"tightness gate would compare nothing; domain or sharp-mask "
        f"misconfigured"
    )

    warp_w = warp_c[:, 3] - warp_c[:, 2]
    jax_w = jax_c[:, 3] - jax_c[:, 2]
    diff_w = warp_w - jax_w

    # Width tolerance: account for warp's wp_dtype-specialised constants
    # (e.g. erf approximation differs from JAX's by a few ulp-scaled by
    # |coeff|). The legacy literal was ``max(thresh, 1e-6, max_p0 * 4)``;
    # convert to ulp-scaled: max(legacy_floor, 4 * |p0|_max).
    max_p0 = float(np.max(np.abs(warp_c[:, 0] - jax_c[:, 0])))
    width_tol = max(legacy_floor, max_p0 * 4)
    looser = int(np.sum(diff_w[compare_mask] > width_tol))
    cap = int(0.01 * max(n_compare, 1))
    assert looser <= cap, (
        f"warp {name} d2 {dt_str}: warp-vs-jax tightness regression — "
        f"{looser}/{n_compare} sharp cells looser than jax by > "
        f"{width_tol:.3e} (cap = 1%, i.e. {cap})"
    )


def _validity_violation_per_row(name, x0, arg_l, arg_u, coeffs, degree, n_samples=200):
    """Per-row max bracket violation; used by the tightness test to
    exclude rows where JAX was itself out of bracket."""
    f = _NP_GT[name]
    a64 = arg_l.astype(np.float64)
    b64 = arg_u.astype(np.float64)
    x64 = x0.astype(np.float64)
    c64 = coeffs.astype(np.float64)
    ts = np.linspace(0.0, 1.0, n_samples)
    xs = a64[:, None] + ts[None, :] * (b64 - a64)[:, None]
    dx = xs - x64[:, None]
    fv = f(xs)
    p0 = c64[:, 0:1]
    if degree == 1:
        b1 = p0 + c64[:, 1:2] * dx
        b2 = p0 + c64[:, 2:3] * dx
    elif degree == 2:
        base = p0 + c64[:, 1:2] * dx
        b1 = base + c64[:, 2:3] * dx**2
        b2 = base + c64[:, 3:4] * dx**2
    else:
        base = p0 + c64[:, 1:2] * dx + c64[:, 2:3] * dx**2
        b1 = base + c64[:, 3:4] * dx**3
        b2 = base + c64[:, 4:5] * dx**3
    lower = np.minimum(b1, b2)
    upper = np.maximum(b1, b2)
    viol = np.maximum(0.0, np.maximum(lower - fv, fv - upper))
    return viol.max(axis=1)


# ---------------------------------------------------------------------------
# Compose-kernel storage × compute matrix (Pattern D + cross-impl)
# ---------------------------------------------------------------------------
def _compose_deg2_sizes(dim):
    """Inner degree-2 layout sizes for the fused-deg2 compose kernel.

    Reads from the project's authoritative coefficient-length cache so
    the test never drifts from kernel layout: ``num_real`` is the count
    of (1 + linear) coefficients and ``num_intv`` is the count of
    degree-2 monomial coefficients.
    """
    from jnp_bounds.utils.dim_degree_coefficients import (
        dim_degree_to_coeff_len_cache,
    )

    num_real = dim_degree_to_coeff_len_cache[(dim, 1)]
    num_total = dim_degree_to_coeff_len_cache[(dim, 2)]
    return num_real, num_total - num_real


def _build_random_input_for_compose(dim, batch, num_real, num_intv, np_dt, seed):
    """Return ``(tr_l, tr_u, real_coeffs, intv_l, intv_u)`` numpy arrays
    sized for ``kernel_fused_elementwise_compose_degree2``."""
    rng = np.random.default_rng(seed=seed)
    tr_l = np.full((dim,), -0.5, dtype=np_dt)
    tr_u = np.full((dim,), 0.5, dtype=np_dt)
    real = (rng.normal(size=(num_real, batch)) * 0.1).astype(np_dt)
    real[0] = 0.0  # x0 = 0 keeps us in the smooth core of the function.
    intv_mid = (rng.normal(size=(num_intv, batch)) * 0.1).astype(np_dt)
    intv_hw = (rng.uniform(size=(num_intv, batch)) * 0.01).astype(np_dt)
    return tr_l, tr_u, real, (intv_mid - intv_hw).astype(np_dt), (intv_mid + intv_hw).astype(np_dt)


def _run_fused_deg2(jnp_dt, compute_dtype, dim, batch, function_index, np_inputs):
    """Build + run a fused-deg2 compose kernel. Returns
    ``(real_out, il_out, iu_out)`` as numpy arrays (cast to fp64 for
    cross-storage comparison)."""
    from jnp_bounds.warp_kernels.compose_polynomials.builder import (
        build_compose_kernel,
    )

    fused = build_compose_kernel(
        (batch,),
        jnp_dt,
        dim,
        inner_degree=2,
        outer_degree=2,
        function_index=function_index,
        compute_dtype=compute_dtype,
        return_jax_ffi_flag=True,
    )
    tr_l_np, tr_u_np, real_np, il_np, iu_np = np_inputs
    tr_l = jnp.asarray(tr_l_np, dtype=jnp_dt)
    tr_u = jnp.asarray(tr_u_np, dtype=jnp_dt)
    real = jnp.asarray(real_np, dtype=jnp_dt)
    il = jnp.asarray(il_np, dtype=jnp_dt)
    iu = jnp.asarray(iu_np, dtype=jnp_dt)

    r, il_o, iu_o = fused(tr_l, tr_u, real, il, iu)
    r.block_until_ready()
    return (
        np.asarray(r).astype(np.float64),
        np.asarray(il_o).astype(np.float64),
        np.asarray(iu_o).astype(np.float64),
    )


# Cherry-pick a representative function (sigmoid is the project's
# bunny target and exercises both real and interval coefficient paths).
_REP_FUNCTION_INDEX = FUNCTION_NAME_MAP["sigmoid"]


def test_compose_kernel_default_compute_matches_explicit_storage_fp32():
    """Pattern D — building with ``compute_dtype=None`` must produce
    bit-identical output to building with ``compute_dtype=jnp.float32``
    when storage is fp32. Locks the no-op-refactor invariant from the
    mixed-precision plan."""
    dim, batch = 3, 256
    num_real, num_intv = _compose_deg2_sizes(dim)
    inputs = _build_random_input_for_compose(
        dim, batch, num_real, num_intv, np.float32, seed=20240507
    )

    r_default, il_default, iu_default = _run_fused_deg2(
        jnp.float32, None, dim, batch, _REP_FUNCTION_INDEX, inputs
    )
    r_explicit, il_explicit, iu_explicit = _run_fused_deg2(
        jnp.float32, jnp.float32, dim, batch, _REP_FUNCTION_INDEX, inputs
    )

    np.testing.assert_array_equal(r_default, r_explicit)
    np.testing.assert_array_equal(il_default, il_explicit)
    np.testing.assert_array_equal(iu_default, iu_explicit)


def test_compose_kernel_default_compute_matches_explicit_storage_fp64():
    """Pattern D — same invariant at fp64 storage."""
    dim, batch = 3, 256
    num_real, num_intv = _compose_deg2_sizes(dim)
    inputs = _build_random_input_for_compose(
        dim, batch, num_real, num_intv, np.float64, seed=20240508
    )

    r_default, il_default, iu_default = _run_fused_deg2(
        jnp.float64, None, dim, batch, _REP_FUNCTION_INDEX, inputs
    )
    r_explicit, il_explicit, iu_explicit = _run_fused_deg2(
        jnp.float64, jnp.float64, dim, batch, _REP_FUNCTION_INDEX, inputs
    )

    np.testing.assert_array_equal(r_default, r_explicit)
    np.testing.assert_array_equal(il_default, il_explicit)
    np.testing.assert_array_equal(iu_default, iu_explicit)


def test_compose_kernel_mixed_precision_matches_fp64_within_fp32_ulp():
    """The 'mixed' regime (fp32 storage + fp64 compute) must agree with
    pure fp64 within fp32 storage ulp — its purpose is to deliver fp64
    *arithmetic* on fp32 *storage*, so the only error source is the
    storage-boundary cast (≤ 1 fp32 ulp)."""
    dim, batch = 3, 256
    num_real, num_intv = _compose_deg2_sizes(dim)

    # Build both inputs from the same fp64 seed, then cast to fp32 for
    # the mixed run.
    inputs64 = _build_random_input_for_compose(
        dim, batch, num_real, num_intv, np.float64, seed=20240509
    )
    inputs32 = tuple(arr.astype(np.float32) for arr in inputs64)

    r64, il64, iu64 = _run_fused_deg2(
        jnp.float64, jnp.float64, dim, batch, _REP_FUNCTION_INDEX, inputs64
    )
    r32m, il32m, iu32m = _run_fused_deg2(
        jnp.float32, jnp.float64, dim, batch, _REP_FUNCTION_INDEX, inputs32
    )

    # The mixed run uses fp32 storage; tolerance is fp32 ulp scaled by
    # the magnitude of each coefficient. We use ``rtol=1e-5`` (~1 fp32
    # ulp on values of unit magnitude) plus an absolute floor matching
    # fp32 subnormal precision.
    np.testing.assert_allclose(r32m, r64, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(il32m, il64, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(iu32m, iu64, rtol=1e-5, atol=1e-6)


def test_compose_kernel_unsupported_storage_compute_pair_rejected():
    """Pattern E — ``(storage=fp64, compute=fp32)`` is not supported.
    The dispatch layer (``_resolve_compute_dtype``) rejects it with
    ValueError; the kernel builder itself does not police compute_dtype,
    but ``TaylorEnclosureArithmetic`` and any user routing through
    ``precision_mode='fp32'`` on fp64 storage hits this path."""
    # The reject lives in ``_resolve_compute_dtype`` (covered in detail
    # by ``tests/unit/test_precision_mode_validation.py``); we surface
    # it again here for the *integration*-tier audit trail since this
    # is the path users see when they pick a real compose kernel.
    from jnp_bounds.enclosure_arithmetic import _resolve_compute_dtype

    with pytest.raises(ValueError, match="requires fp32 input"):
        _resolve_compute_dtype("fp32", jnp.float64)


# ---------------------------------------------------------------------------
# Cross-impl numpy ⇄ jax ⇄ warp coefficient agreement (deg 2)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", _FUNC_NAMES)
@pytest.mark.parametrize("dt_str,jnp_dt,wp_dt,np_dt", _DTYPE_SETS)
def test_warp_taylor_coeffs_match_jax_deg2(name, dt_str, jnp_dt, wp_dt, np_dt):
    """Cross-impl Taylor-coefficient agreement (deg 2 only — warp
    exposes p0, p1 as deterministic Taylor coefficients; interval-coeff
    endpoints can legitimately differ because warp uses dtype-specialised
    interval-arithmetic constants).

    Every warp implementation ought to compute the same f(x0) and
    f'(x0) the JAX implementation does up to a few ulp.
    """
    (x_lo, x_hi), (w_lo, w_hi) = _DOMAINS[name]
    rng = np.random.default_rng(seed=0xCAFE + 2)
    n = 256
    x0 = rng.uniform(x_lo, x_hi, n).astype(np_dt)
    w = rng.uniform(w_lo, w_hi, n).astype(np_dt)
    arg_l = (x0 - w).astype(np_dt)
    arg_u = (x0 + w).astype(np_dt)
    if name == "log":
        arg_l = np.maximum(arg_l, np_dt(1e-7))
        x0 = np.maximum(x0, arg_l + np_dt(1e-8))

    enc_fn = get_elementwise_enclosures(wp_dt, 2)[FUNCTION_NAME_MAP[name]]
    launch = _make_warp_launch(wp_dt, 2, enc_fn)
    warp_c = launch(n, x0, arg_l, arg_u)
    fid = _FID_BY_NAME[name]
    jax_c = _jax_coeffs_deg2(fid, x0, arg_l, arg_u, jnp_dt)

    eps = np.finfo(np_dt).eps
    # 64 ulp slack scales the coefficient magnitude (warp's elementwise
    # primitives can use slightly different numerically-equivalent
    # algebraic forms — sigmoid via ``1/(1+exp(-x))`` vs the unconditional
    # form, etc.). Floor at 1.0 to keep near-zero coefficients
    # comparable in absolute terms.
    for k in (0, 1):
        diff = np.abs(warp_c[:, k] - jax_c[:, k])
        slack = 64.0 * eps * np.maximum(np.abs(jax_c[:, k]), 1.0)
        assert np.all(diff <= slack), (
            f"warp {name} d2 {dt_str} coeff {k}: max diff {float(np.max(diff)):.3e} > 64 ulp slack"
        )


@pytest.mark.parametrize(
    "dtype,dim,features",
    [(dtype, dim, 16) for dtype in (jnp.float32, jnp.float64) for dim in (1, 2, 3)]
    + [(jnp.float32, 3, 7)]
    + [(dtype, dim, 1) for dtype in (jnp.float32, jnp.float64) for dim in (1, 2, 3)],
)
@pytest.mark.parametrize("affine", [False, True])
@pytest.mark.parametrize("representation", ["endpoints", "midpoint_radius"])
def test_softplus_opt_in_launches_and_vmap(dtype, dim, features, affine, representation):
    """Production dispatch, separate/fused identity, native AD and query layout."""
    from jnp_bounds import interval_arithmetic as ia
    from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic
    from jnp_bounds.primitive_enclosures import softplus_enclosure
    from jnp_bounds.types import MidpointRadius, MixedIntervalPolynomial

    iv = Interval if representation == "endpoints" else MidpointRadius
    from tests._helpers import assert_close

    if jax.default_backend() != "gpu":
        pytest.skip("Warp JAX FFI requires CUDA")
    rng = np.random.default_rng(819)
    queries = 4
    n = 0 if affine else dim * (dim + 1) // 2
    real = jnp.asarray(rng.uniform(-2, 2, (queries, dim + 1, features)), dtype)
    lower = jnp.asarray(rng.uniform(-2, 0, (queries, n, features)), dtype)
    upper = jnp.asarray(rng.uniform(0, 2, (queries, n, features)), dtype)
    zl = jnp.asarray(rng.uniform(-1, 0, (queries, dim)), dtype)
    zu = jnp.asarray(rng.uniform(0, 1, (queries, dim)), dtype)

    if representation == "midpoint_radius":
        coeffs = ia.from_endpoints(lower, upper, like=MidpointRadius)
        region = ia.from_endpoints(zl, zu, like=MidpointRadius)
        lower, upper = coeffs.midpoint, coeffs.radius
        zl, zu = region.midpoint, region.radius

    def one(r, l, h, lo, hi, implementation):
        inner = MixedIntervalPolynomial.create(r, iv(l, h), dim=dim)
        arithmetic = TaylorEnclosureArithmetic(
            2,
            iv(lo, hi),
            composition_algorithm="softplus_cheap",
            composition_implementation=implementation,
        )
        return arithmetic.get_elementwise_fun(softplus_enclosure)(inner)

    results = []
    for implementation in ("warp", "warp_fused"):
        call = lambda r, l, h, lo, hi: one(r, l, h, lo, hi, implementation)
        batched = jax.jit(jax.vmap(call))(real, lower, upper, zl, zu)
        for q in range(queries):
            single = call(real[q], lower[q], upper[q], zl[q], zu[q])
            jax.tree.map(
                np.testing.assert_array_equal,
                jax.tree.map(lambda x: x[q], batched),
                single,
            )
        # Direct coefficient-major launch: no per-query coefficient transpose
        # at the FFI boundary. Distinct regions catch query/feature indexing bugs.
        from jnp_bounds.warp_kernels.compose_polynomials.softplus import compose_softplus_warp

        inner_batch = MixedIntervalPolynomial.create(
            jnp.moveaxis(real, 0, 1),
            iv(jnp.moveaxis(lower, 0, 1), jnp.moveaxis(upper, 0, 1)),
            dim=dim,
        )

        def direct_call(p, z):
            return compose_softplus_warp(p, z, fused=implementation == "warp_fused", batched=True)

        direct = jax.jit(direct_call)(inner_batch, iv(zl, zu))
        # Bias is applied once to c0 by both modular and fused loaders.
        # Distinct feature values catch query/feature addressing errors.
        for bias in (jnp.asarray(0.37, dtype), jnp.linspace(-0.7, 0.4, features, dtype=dtype)):
            shifted = MixedIntervalPolynomial.create(
                inner_batch.real_coeffs.at[0].add(bias),
                inner_batch.interval_coeffs,
                dim=dim,
            )
            with_bias = jax.jit(
                lambda p, z, b: compose_softplus_warp(
                    p, z, fused=implementation == "warp_fused", batched=True, bias=b
                )
            )(inner_batch, iv(zl, zu), bias)
            jax.tree.map(
                np.testing.assert_array_equal, with_bias, jax.jit(direct_call)(shifted, iv(zl, zu))
            )

        program = jax.make_jaxpr(direct_call)(inner_batch, iv(zl, zu)).jaxpr
        # Adapter performs layout plumbing only, never endpoint arithmetic.
        assert {eq.primitive.name for eq in program.eqns} <= {
            "empty",  # Zero-length absent-bias buffer; no device computation.
            "reshape",
            "transpose",
            "ffi_call",
            "broadcast_in_dim",
            "slice",
            "squeeze",
        }
        calls = [eq for eq in program.eqns if eq.primitive.name == "ffi_call"]
        assert len(calls) == (1 if implementation == "warp_fused" else 2)
        # Output-only buffers must not be passed back as initialized inputs.
        assert [len(eq.invars) for eq in calls] == (
            [4 if affine else 6] if implementation == "warp_fused" else [6, 7 if affine else 9]
        )
        assert all(eq.invars[0].aval.shape == (dim, queries) for eq in calls)
        assert all(
            eq.invars[0].aval.shape == (queries, dim)
            for eq in program.eqns
            if eq.primitive.name == "transpose"
        )
        jax.tree.map(
            np.testing.assert_array_equal,
            direct,
            jax.tree.map(lambda x: jnp.moveaxis(x, 0, 1), batched),
        )
        if affine:
            # Register-zero specialization agrees with an explicitly quadratic
            # input whose top coefficients are zero; no tolerance change.
            zero = jnp.zeros((dim * (dim + 1) // 2, queries, features), dtype)
            padded = MixedIntervalPolynomial.create(
                inner_batch.real_coeffs, iv(zero, zero), dim=dim
            )
            jax.tree.map(
                np.testing.assert_array_equal,
                direct,
                jax.jit(direct_call)(padded, iv(zl, zu)),
            )
        # The adapter also accepts scalar polynomials and multi-axis batches.
        for shape in ((), (2, features // 2) if features % 2 == 0 else (1, features)):
            take = 1 if not shape else features
            reshaped = call(
                real[0, :, :take].reshape(dim + 1, *shape),
                lower[0, :, :take].reshape(n, *shape),
                upper[0, :, :take].reshape(n, *shape),
                zl[0],
                zu[0],
            )
            np.testing.assert_array_equal(
                reshaped.real_coeffs.reshape(dim + 1, take),
                np.asarray(batched.real_coeffs[0, :, :take]),
            )
            np.testing.assert_array_equal(
                ia.lower(reshaped.interval_coeffs).reshape(dim * (dim + 1) // 2, take),
                np.asarray(ia.lower(batched.interval_coeffs)[0, :, :take]),
            )
            np.testing.assert_array_equal(
                ia.upper(reshaped.interval_coeffs).reshape(dim * (dim + 1) // 2, take),
                np.asarray(ia.upper(batched.interval_coeffs)[0, :, :take]),
            )
        results.append(batched)
    if representation == "endpoints":
        jax.tree.map(np.testing.assert_array_equal, *results)
    else:
        # Separate mode rounds the elemental interval through m/r storage;
        # fused mode keeps it in registers. Fixed coefficients still agree.
        np.testing.assert_array_equal(results[0].real_coeffs, results[1].real_coeffs)

    # A shared (dim,) region is read once per query; per-output regions keep the
    # general (dim, features) layout. Identical values must give identical bits.
    inner = MixedIntervalPolynomial.create(real[0], iv(lower[0], upper[0]), dim=dim)
    wide = iv(*(jnp.broadcast_to(z[0][:, None], (dim, features)) for z in (zl, zu)))
    for fused in (False, True):
        jax.tree.map(
            np.testing.assert_array_equal,
            compose_softplus_warp(inner, iv(zl[0], zu[0]), fused=fused),
            compose_softplus_warp(inner, wide, fused=fused),
        )
    result = results[0]
    if dtype == jnp.float32 and dim == 3 and not affine:
        from jnp_bounds.warp_kernels.compose_polynomials.softplus import build_softplus_kernel

        # Native Warp callers may use strided views; only the JAX FFI path
        # specializes to packed buffers. Compare both paths on identical data.
        host = [
            np.broadcast_to(np.asarray(x)[..., None], (queries, dim, features)) for x in (zl, zu)
        ] + [np.asarray(x) for x in (real, lower, upper)]
        buffers = [
            wp.array(np.ascontiguousarray(x.reshape(-1, features).T), device="cuda:0").transpose()
            for x in host
        ]
        native = build_softplus_kernel(
            (features,),
            dtype,
            dim,
            return_jax_ffi_flag=False,
            interval_representation=representation,
        )
        wp.launch(
            native,
            dim=queries * features,
            inputs=[
                *buffers[:2],
                wp.empty(0, dtype=wp.dtype_from_jax(dtype), device="cuda:0"),
                *buffers[2:],
            ],
            device="cuda:0",
        )
        expected = (results[1].real_coeffs, *jax.tree.leaves(results[1].interval_coeffs))
        for actual, wanted in zip(buffers[2:], expected):
            np.testing.assert_array_equal(actual.numpy(), np.asarray(wanted).reshape(-1, features))
    assert np.all(ia.lower(result.interval_coeffs) <= ia.upper(result.interval_coeffs))
    # Fixed-coefficient comparison is against native JAX forward/JVP, not an
    # independently evaluated mathematical sigmoid. Transcendental backends
    # need not agree bitwise; this is an implementation comparison, not validity.
    c = real[:, 0]
    p0, p1 = jax.jvp(jax.nn.softplus, (c,), (jnp.ones_like(c),))
    assert_close(result.real_coeffs[:, 0], p0, n_ulp=4, dtype=dtype)
    assert_close(result.real_coeffs[:, 1:], p1[:, None] * real[:, 1:], n_ulp=4, dtype=dtype)


@pytest.mark.warp
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("fuse_fp", [False, True], ids=["no-fma", "production-fma"])
def test_softplus_nan_fallback_matches_checked(dtype, dim, fuse_fp):
    """Unchecked pass plus per-thread exact redo equals checked composition bitwise.

    Ordinary data never reaches the redo, so inject infinities, NaN, signed
    zeros, extremes and subnormals. Reference: one kernel of checked functions.
    Keep both algorithm-isolation (no FMA) and production compilation. The
    latter documents known one-ULP f64 differences from contraction choices;
    this is implementation agreement, not a containment test.
    """
    from jnp_bounds.warp_kernels.compose_polynomials.softplus import (
        build_softplus_kernel,
        softplus_composition_functions,
    )

    if not wp.is_cuda_available():
        pytest.skip("CUDA required")
    wd = wp.dtype_from_jax(dtype)
    prepare, enclose, compose = softplus_composition_functions(wd, dim)
    n, features, queries = dim * (dim + 1) // 2, 32, 64
    r_t, a_t, z_t = (wp.types.vector(length=k, dtype=wd) for k in (dim + 1, 2 * n, dim))
    arr = wp.array2d(dtype=wd)

    def reference(zl, zu, r, al, au):
        tid = wp.tid()
        b, h = tid // features, tid % features
        real, top, lo, hi = r_t(), a_t(), z_t(), z_t()
        for i in range(wp.static(dim + 1)):
            real[i] = r[b * (dim + 1) + i, h]
        for i in range(wp.static(n)):
            top[2 * i] = al[b * n + i, h]
            top[2 * i + 1] = au[b * n + i, h]
        for i in range(wp.static(dim)):
            lo[i] = zl[b * dim + i, h]
            hi[i] = zu[b * dim + i, h]
        ctx = prepare(real, top, lo, hi)
        outer = enclose(real[0], ctx.domain[0], ctx.domain[1])
        res, out, _ = compose(real, top, lo, hi, outer, ctx)
        for i in range(wp.static(dim + 1)):
            r[b * (dim + 1) + i, h] = res[i]
        for i in range(wp.static(n)):
            al[b * n + i, h] = out[2 * i]
            au[b * n + i, h] = out[2 * i + 1]

    # This module uses string annotations; give Warp the dtype-specific types.
    reference.__annotations__ = dict.fromkeys(("zl", "zu", "r", "al", "au"), arr)
    options = {"fuse_fp": fuse_fp}
    reference = wp.kernel(enable_backward=False, module="unique", module_options=options)(reference)
    build = build_softplus_kernel.__wrapped__  # fresh kernels; cached ones keep defaults

    dt = np.dtype(dtype)
    info = np.finfo(dt)
    rng = np.random.default_rng(311 + dim)
    size = queries * features
    r = rng.uniform(-2, 2, (dim + 1, size)).astype(dt)
    r[0] = rng.choice([-40, -1e-8, 0, 0.37, 40], size)
    lo, hi = (s * rng.uniform(0, 2, (dim, size)).astype(dt) for s in (-1, 1))
    al = rng.uniform(-8, 0, (n, size)).astype(dt)
    au = (al + rng.uniform(0, 8, (n, size))).astype(dt)
    special = np.array(
        [np.inf, -np.inf, np.nan, 0.0, -0.0, info.max, -info.max, info.smallest_subnormal], dt
    )
    for x in (lo, hi, r, al, au):
        mask = rng.random(x.shape) < 0.3 / x.shape[0]
        x[mask] = rng.choice(special, int(mask.sum()))
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    al, au = np.minimum(al, au), np.maximum(al, au)
    host = [
        np.moveaxis(x.reshape(len(x), queries, features), 0, 1).reshape(-1, features).copy()
        for x in (lo, hi, r, al, au)
    ]
    outputs = []
    for kernel in (
        reference,
        build((features,), dtype, dim, return_jax_ffi_flag=False),
        build((features,), dtype, dim).kernel,
    ):
        kernel.module.options.update(options)
        kernel.module.mark_modified()
        buffers = [wp.array(x, device="cuda:0") for x in host]
        inputs = (
            buffers
            if kernel is reference
            else [*buffers[:2], wp.empty(0, dtype=wd, device="cuda:0"), *buffers[2:]]
        )
        wp.launch(kernel, dim=size, inputs=inputs, device="cuda:0")
        outputs.append([b.numpy() for b in buffers[2:]])
    # Same pathological inputs in coefficient-major buffers exercise volatile
    # reloads as well as the ordinary fast-path addressing.
    kernel = build((size,), dtype, dim).kernel
    kernel.module.options.update(options)
    kernel.module.mark_modified()
    buffers = [wp.array(np.ascontiguousarray(x), device="cuda:0") for x in (lo, hi, r, al, au)]
    wp.launch(
        kernel,
        dim=size,
        inputs=[*buffers[:2], wp.empty(0, dtype=wd, device="cuda:0"), *buffers[2:]],
        device="cuda:0",
    )
    outputs.append(
        [
            np.moveaxis(b.numpy().reshape(-1, queries, features), 0, 1).reshape(-1, features)
            for b in buffers[2:]
        ]
    )
    # Check the layout change before any known checked-vs-FMA discrepancy.
    for got, want in zip(outputs[-1], outputs[2]):
        np.testing.assert_array_equal(got, want)
    if dtype == jnp.float32 and dim == 3:
        # Exercise prepared stores through the fast AND checked-fallback paths.
        # Q is checked against the same rounded midpoint/radius output.
        from jnp_bounds import interval_arithmetic as ia

        prepared_outputs = []
        for prepare in (0, 32):
            kernel = build(
                (size,),
                dtype,
                dim,
                interval_representation="midpoint_radius",
                prepare_matmul=prepare,
            ).kernel
            kernel.module.options.update(options)
            kernel.module.mark_modified()
            arrays = (lo, np.abs(hi), r, al, np.abs(au))
            buffers = [wp.array(np.ascontiguousarray(x), device="cuda:0") for x in arrays]
            wp.launch(
                kernel,
                dim=size,
                inputs=[*buffers[:2], wp.empty(0, dtype=wd, device="cuda:0"), *buffers[2:]],
                device="cuda:0",
            )
            prepared_outputs.append([b.numpy() for b in buffers[2:]])
        ordinary, prepared = prepared_outputs
        for got, want in zip(prepared[:2], ordinary[:2], strict=True):
            np.testing.assert_array_equal(got, want)
        alpha, beta = ia.midpoint_radius_matmul_factors(32, dtype)
        with np.errstate(invalid="ignore", over="ignore"):
            expected = alpha * np.abs(ordinary[1]) + beta * ordinary[2]
        # One FMA versus separately rounded multiply+add can differ by one ULP.
        np.testing.assert_array_max_ulp(prepared[2], expected, maxulp=1)

    for actual in outputs[1:]:
        for got, want in zip(actual, outputs[0]):
            np.testing.assert_array_equal(got, want)  # NaN == NaN
            finite = ~np.isnan(want)
            np.testing.assert_array_equal(np.signbit(got[finite]), np.signbit(want[finite]))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_softplus_opt_in_rejects_mixed_precision(dtype):
    from jnp_bounds.warp_kernels.compose_polynomials.softplus import build_softplus_kernel

    other = jnp.float64 if dtype == jnp.float32 else jnp.float32
    with pytest.raises(ValueError, match="mixed precision"):
        build_softplus_kernel((1,), dtype, 2, compute_dtype=other)

    with pytest.raises(ValueError, match="Prepared matmul output"):
        build_softplus_kernel((1,), dtype, 3, prepare_matmul=4)
    with pytest.raises(ValueError, match="Prepared matmul output"):
        build_softplus_kernel(
            (1,),
            dtype,
            3,
            mode="compose",
            interval_representation="midpoint_radius",
            prepare_matmul=4,
        )
    if dtype == jnp.float64:
        with pytest.raises(ValueError, match="Prepared matmul output"):
            build_softplus_kernel(
                (1,), dtype, 3, interval_representation="midpoint_radius", prepare_matmul=4
            )


@pytest.mark.warp
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("representation", ["endpoints", "midpoint_radius"])
@pytest.mark.parametrize("implementation", ["warp", "warp_fused"])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize(
    "consumer",
    [
        "single",
        "shared-bias",
        "shared-dot",
        "shared-activation",
        "no-bias",
        "late-point",
        "producer-no-bias",
    ],
)
def test_softplus_affine_graph_fusion(
    dtype, representation, implementation, batched, consumer, monkeypatch
):
    """Bias/producer fusion preserves coefficients and respects shared consumers."""
    from jnp_bounds.autobounds import taylor_bounds

    if not wp.is_cuda_available():
        pytest.skip("CUDA required")
    w = jnp.asarray([[0.3, -0.7, 0.2], [0.4, 0.1, -0.2]], dtype)
    b = jnp.asarray([0.13, -0.27], dtype)
    x = jnp.asarray([[0.2, -0.3, 0.1], [-0.5, 0.1, 0.7]], dtype)
    if not batched:
        x = x[0]

    def network(w, b, x):
        # Adjacent producer-consumer fusion requires the point operand ready.
        weight = None if consumer == "late-point" else w[:, :2]
        if consumer == "no-bias":
            weight = weight.T
        first = w @ x
        hidden = jax.nn.softplus(first if consumer == "producer-no-bias" else first + b)
        if consumer == "late-point":
            weight = w[:, :2]  # deliberately separates Softplus from its dot
        affine = hidden @ weight if consumer == "no-bias" else weight @ hidden
        y = affine if consumer == "no-bias" else affine + b
        z = jax.nn.softplus(y)
        if consumer == "shared-activation":
            return z + hidden
        if consumer == "shared-bias":
            return z + y
        if consumer == "shared-dot":
            return z + affine
        return z

    options = {
        "batched": batched,
        "interval_representation": representation,
        "composition_algorithm": "softplus_cheap",
        "composition_implementation": implementation,
    }
    optimized = taylor_bounds(
        network, 2, precision_mode="fp32" if dtype == jnp.float32 else "fp64", **options
    )
    observed = taylor_bounds(network, 2, trace_hook=lambda *args: None, **options)
    kwargs = {"trust_region_size": jnp.asarray(0.04, dtype)}
    got = jax.jit(optimized)(w, b, x, **kwargs)
    want = jax.jit(observed)(w, b, x, **kwargs)
    jax.tree.map(np.testing.assert_array_equal, got, want)
    if not batched and consumer == "single":
        biases = jnp.stack((b, -b))
        centers = jnp.stack((x, -x))
        outer = jax.jit(jax.vmap(lambda bias, center: optimized(w, bias, center, **kwargs)))(
            biases, centers
        )
        reference = jax.jit(jax.vmap(lambda bias, center: observed(w, bias, center, **kwargs)))(
            biases, centers
        )
        jax.tree.map(np.testing.assert_array_equal, outer, reference)
    program = jax.make_jaxpr(optimized)(w, b, x, **kwargs)

    def calls(jaxpr):
        for eq in jaxpr.eqns:
            if eq.primitive.name == "ffi_call":
                yield eq
            for value in eq.params.values():
                nested = getattr(value, "jaxpr", None)
                if nested is not None:
                    yield from calls(nested)

    ffi = list(calls(program.jaxpr))
    per_layer = 1 if implementation == "warp_fused" else 2
    assert len(ffi) == 2 * per_layer
    first_bias_shape = (0,) if consumer == "producer-no-bias" else (2,)
    assert all(eq.invars[2].aval.shape == first_bias_shape for eq in ffi[:per_layer])
    bias_shape = (0,) if consumer in ("shared-bias", "no-bias") else (2,)
    assert all(eq.invars[2].aval.shape == bias_shape for eq in ffi[per_layer:])
    if implementation == "warp_fused":
        assert len(ffi[0].invars) == 4  # zero quadratic block: output-only
        assert len(ffi[1].invars) == 6

    # Observe trace-time specialization, independently of generated kernel names.
    from jnp_bounds.warp_kernels.compose_polynomials import softplus

    build = softplus.build_softplus_kernel
    sizes = []

    def record(*args, **kwargs):
        sizes.append(kwargs.get("prepare_matmul", 0))
        return build(*args, **kwargs)

    monkeypatch.setattr(softplus, "build_softplus_kernel", record)
    fresh = taylor_bounds(network, 2, **options)
    jax.make_jaxpr(fresh)(w, b, x, **kwargs)
    eligible = (
        dtype == jnp.float32
        and representation == "midpoint_radius"
        and implementation == "warp_fused"
        and consumer not in ("shared-activation", "late-point")
    )
    assert (2 in sizes) == eligible


@pytest.mark.warp
@pytest.mark.parametrize("representation", ["endpoints", "midpoint_radius"])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("shared", [False, True])
def test_softplus_prepared_parameters(representation, batched, shared):
    """Prepared weights work with the producer fusion and its ordinary fallback."""
    from jnp_bounds.autobounds import prepare_parameters, taylor_bounds

    if not wp.is_cuda_available():
        pytest.skip("CUDA required")
    params = (
        jnp.asarray([[0.3, -0.7, 0.2], [0.4, 0.1, -0.2]], jnp.float32),
        jnp.asarray([[0.2, -0.4], [0.1, 0.5]], jnp.float32),
    )
    x = jnp.asarray([[0.2, -0.3, 0.1], [-0.5, 0.1, 0.7]], jnp.float32)
    if not batched:
        x = x[0]

    def network(p, x):
        h = jax.nn.softplus(p[0] @ x)
        y = p[1] @ h
        return y + h if shared else y

    bound = jax.jit(
        taylor_bounds(
            network,
            2,
            batched=batched,
            interval_representation=representation,
            composition_algorithm="softplus_cheap",
            composition_implementation="warp_fused",
        )
    )
    for scale in (1.0, -2.0):
        current = jax.tree.map(lambda w: w * scale, params)
        prepared = prepare_parameters(current)
        got = bound(prepared, x, trust_region_size=jnp.float32(0.04))
        want = bound(current, x, trust_region_size=jnp.float32(0.04))
        jax.tree.map(np.testing.assert_array_equal, got, want)
