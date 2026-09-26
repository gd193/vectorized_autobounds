"""Unit-tier coverage of ``get_elementwise_enclosures`` (warp registry).

These tests exercise a single launch per (function, degree, dtype)
cell with a 256-sample bracket — the project's documented unit-tier
sample floor (Pattern C). Heavier 5000-sample sweeps and tightness
gates live in ``tests/integration/test_warp_enclosures.py``.

Purpose:
  * ``test_warp_unit_validity`` — Pattern C, 256 samples per cell.
  * ``test_warp_unit_no_nan_inf`` — sanity for the same batch.
  * ``test_warp_registry_contains_all_functions`` — structural check
    that the registry populates all 10 function indices for every
    valid (wp_dtype, degree) combination.

Python-3.14 closure-annotation note:
  Warp's annotation evaluator (``inspect.get_annotations(eval_str=True)``)
  resolves names from ``func.__globals__`` plus ``co_freevars`` — but
  PEP-649 means an annotation like ``wp.array(dtype=wp_dtype)`` is just
  a string at definition time, so ``wp_dtype`` never lands in
  ``co_freevars`` (it isn't referenced in the kernel body). We therefore
  pre-build the array type at module level under stable per-dtype
  globals (``_arr_t_f32`` / ``_arr_t_f64``) and annotate kernels with
  those names directly.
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
import warp as wp

from jnp_bounds.elementwise_functions import FUNCTION_NAME_MAP
from jnp_bounds.warp_kernels.enclosures.elementwise_enclosures import (
    get_elementwise_enclosures,
)

wp.init()


# Module-level array types so warp's annotation evaluator finds them
# via ``func.__globals__`` (see header note about Python 3.14 / PEP 649).
_arr_t_f32 = wp.array(dtype=wp.float32)
_arr_t_f64 = wp.array(dtype=wp.float64)


# ---------------------------------------------------------------------------
# Per-function ground truth + safe domains (unit-tier — small batches)
# ---------------------------------------------------------------------------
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

_DOMAINS = {
    "abs": ((-3.0, 3.0), (0.05, 0.5)),
    "exp": ((-2.0, 2.0), (0.05, 0.5)),
    "log": ((0.5, 3.0), (0.05, 0.3)),
    "sigmoid": ((-3.0, 3.0), (0.05, 0.5)),
    "softplus": ((-3.0, 3.0), (0.05, 0.5)),
    "swish": ((-3.0, 3.0), (0.05, 0.5)),
    "relu": ((-2.0, 2.0), (0.05, 0.3)),
    "leaky_relu": ((-2.0, 2.0), (0.05, 0.3)),
    "gelu": ((-2.0, 2.0), (0.05, 0.3)),
    "hard_silu": ((-2.5, 2.5), (0.05, 0.3)),
}

_FUNC_NAMES = list(_DOMAINS.keys())

# Tuple-of-stuff-per-dtype for the test parametrize. The leading axis name
# `dtype` matches the project-wide `required_axes` gate; the value's
# string form ("float32"/"float64") is what the gate normalizes against.
_DTYPE_SETS = [
    ("float32", jnp.float32, wp.float32, np.float32),
    ("float64", jnp.float64, wp.float64, np.float64),
]


# Coverage-matrix gate: every test in this file must collectively cover
# dtype ∈ {fp32, fp64} via parametrize, OR opt out with
# @pytest.mark.no_required_axes. Enforced at collection time by
# tests/conftest.py::pytest_collection_modifyitems.
pytestmark = [
    pytest.mark.warp,
    pytest.mark.required_axes(dtype={"float32", "float64"}),
]


# ---------------------------------------------------------------------------
# Warp launch factories — one factory per dtype (so the kernel definition
# uses a fixed module-level annotation name).
# ---------------------------------------------------------------------------
def _make_warp_launch_f32(degree, enc_fn):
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


def _make_warp_launch_f64(degree, enc_fn):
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


def _build_launcher(wp_dtype, degree, enc_fn):
    if wp_dtype is wp.float32:
        kern = _make_warp_launch_f32(degree, enc_fn)
    else:
        kern = _make_warp_launch_f64(degree, enc_fn)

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
        # degree 3
        p0 = wp.zeros(n, dtype=wp_dtype)
        p1 = wp.zeros(n, dtype=wp_dtype)
        p2 = wp.zeros(n, dtype=wp_dtype)
        p3l = wp.zeros(n, dtype=wp_dtype)
        p3u = wp.zeros(n, dtype=wp_dtype)
        wp.launch(kern, dim=n, inputs=[wp_x0, wp_l, wp_u, p0, p1, p2, p3l, p3u])
        wp.synchronize()
        return np.column_stack([p0.numpy(), p1.numpy(), p2.numpy(), p3l.numpy(), p3u.numpy()])

    return launch


def _bracket_violation(name, x0, arg_l, arg_u, coeffs, degree, n_samples):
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
    return float(np.max(viol))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", _FUNC_NAMES)
@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("dtype,jnp_dt,wp_dt,np_dt", _DTYPE_SETS)
def test_warp_unit_validity(name, degree, dtype, jnp_dt, wp_dt, np_dt):
    """Pattern C — bracket holds on a 256-input batch (the unit-tier
    sample floor)."""
    (x_lo, x_hi), (w_lo, w_hi) = _DOMAINS[name]
    rng = np.random.default_rng(seed=0xBEAD + degree)
    n = 256
    x0 = rng.uniform(x_lo, x_hi, n).astype(np_dt)
    w = rng.uniform(w_lo, w_hi, n).astype(np_dt)
    arg_l = (x0 - w).astype(np_dt)
    arg_u = (x0 + w).astype(np_dt)
    if name == "log":
        arg_l = np.maximum(arg_l, np_dt(1e-3))
        x0 = np.maximum(x0, arg_l + np_dt(1e-3))

    enc_fn = get_elementwise_enclosures(wp_dt, degree)[FUNCTION_NAME_MAP[name]]
    launch = _build_launcher(wp_dt, degree, enc_fn)
    coeffs = launch(n, x0, arg_l, arg_u)

    eps = np.finfo(np_dt).eps
    pts = np.stack([arg_l, x0, arg_u]).astype(np.float64)
    f_max = float(np.max(np.abs(_NP_GT[name](pts))))
    slack = 8.0 * degree * eps * max(f_max, 1.0)
    legacy_floor = 1e-4 if np_dt == np.float32 else 1e-9
    tol = max(slack, legacy_floor)

    v = _bracket_violation(name, x0, arg_l, arg_u, coeffs, degree, n_samples=128)
    assert v <= tol, f"warp {name} d{degree} {dtype}: bracket violation {v:.3e} > tol={tol:.3e}"


@pytest.mark.parametrize("name", _FUNC_NAMES)
@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("dtype,jnp_dt,wp_dt,np_dt", _DTYPE_SETS)
def test_warp_unit_no_nan_or_inf(name, degree, dtype, jnp_dt, wp_dt, np_dt):
    """No NaN/Inf in the unit-tier batch."""
    (x_lo, x_hi), (w_lo, w_hi) = _DOMAINS[name]
    rng = np.random.default_rng(seed=0xFEED + degree)
    n = 256
    x0 = rng.uniform(x_lo, x_hi, n).astype(np_dt)
    w = rng.uniform(w_lo, w_hi, n).astype(np_dt)
    arg_l = (x0 - w).astype(np_dt)
    arg_u = (x0 + w).astype(np_dt)
    if name == "log":
        arg_l = np.maximum(arg_l, np_dt(1e-3))
        x0 = np.maximum(x0, arg_l + np_dt(1e-3))

    enc_fn = get_elementwise_enclosures(wp_dt, degree)[FUNCTION_NAME_MAP[name]]
    launch = _build_launcher(wp_dt, degree, enc_fn)
    coeffs = launch(n, x0, arg_l, arg_u)
    assert not np.isnan(coeffs).any(), f"warp {name} d{degree} {dtype}: NaN in output coeffs"
    assert not np.isinf(coeffs).any(), f"warp {name} d{degree} {dtype}: Inf in output coeffs"


@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("dtype", [wp.float32, wp.float64])
def test_warp_registry_contains_all_functions(degree, dtype):
    """Structural — the registry returned by ``get_elementwise_enclosures``
    must populate every (function_name → function_index) slot in
    FUNCTION_NAME_MAP for every valid (wp_dtype, degree) combination."""
    registry = get_elementwise_enclosures(dtype, degree)
    for name, idx in FUNCTION_NAME_MAP.items():
        assert idx in registry, (
            f"warp registry missing function {name} (idx={idx}) for "
            f"wp_dtype={dtype} degree={degree}"
        )


# ---------------------------------------------------------------------------
# Boundary-branch coverage that the random-width test cannot reach.
# ---------------------------------------------------------------------------
# `_DOMAINS` widths are in (0.05, 0.5) — orders of magnitude wider than the
# `EPS_RATIO = 1e-7` guard that gates the "delta-too-small" limit branch in
# every `taylor_remainder_ratio_*` helper (see prod lines 84, 208, 312, 410,
# 542, 605, 674, 745, 832, 1006). Degenerate intervals (`arg_l == arg_u ==
# x0`) drive every call site of those helpers through the limit branch.
@pytest.mark.parametrize("name", _FUNC_NAMES)
@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("dtype,jnp_dt,wp_dt,np_dt", _DTYPE_SETS)
def test_warp_degenerate_interval_p0_matches_truth(name, degree, dtype, jnp_dt, wp_dt, np_dt):
    """Degenerate interval — `arg_l == arg_u == x0` so the enclosure
    collapses to evaluating `p0` at `x0`, and the only valid scalar
    value is `f(x0)` itself. Pattern A-style identity check that
    exercises the EPS_RATIO limit branch in every prod `taylor_remainder_
    ratio_*` helper, which the random-width validity test cannot reach.

    Truth: for any sample in the (degenerate) interval, only `x0` is
    in the interval, so `lower == upper == p0` and we require
    `|p0 - f(x0)| <= ulp_slack`.
    """
    (x_lo, x_hi), _ = _DOMAINS[name]
    rng = np.random.default_rng(seed=0xCAFE + degree)
    n = 64
    x0 = rng.uniform(x_lo, x_hi, n).astype(np_dt)
    if name == "log":
        x0 = np.maximum(x0, np_dt(1e-2))
    # Also include hand-picked anchors that hit piecewise kinks / sign
    # boundaries so the degenerate branch is exercised at the worst case
    # for each function.
    anchors = {
        "abs": [0.0, 1e-8, -1e-8, 1.0, -1.0],
        "relu": [0.0, 1e-8, -1e-8, 1.0, -1.0],
        "leaky_relu": [0.0, 1e-8, -1e-8, 1.0, -1.0],
        "hard_silu": [-3.0, -3.0 + 1e-6, 0.0, 3.0 - 1e-6, 3.0],
        "gelu": [0.0, 1.0, -1.0, 2.0, -2.0],
        "sigmoid": [0.0, 1.0, -1.0, 2.0, -2.0],
        "swish": [0.0, 1.0, -1.0, 2.0, -2.0],
        "softplus": [0.0, 1.0, -1.0, 2.0, -2.0],
        "exp": [0.0, 1.0, -1.0, 2.0, -2.0],
        "log": [1e-2, 0.1, 0.5, 1.0, 2.0],
    }[name]
    anchors_np = np.asarray(anchors, dtype=np_dt)
    x0 = np.concatenate([anchors_np, x0[: n - anchors_np.size]]).astype(np_dt)
    n = x0.size
    arg_l = x0.copy()
    arg_u = x0.copy()

    enc_fn = get_elementwise_enclosures(wp_dt, degree)[FUNCTION_NAME_MAP[name]]
    launch = _build_launcher(wp_dt, degree, enc_fn)
    coeffs = launch(n, x0, arg_l, arg_u)

    # p0 column is always at index 0 across all three layouts.
    p0 = coeffs[:, 0].astype(np.float64)
    truth = _NP_GT[name](x0.astype(np.float64))

    eps = np.finfo(np_dt).eps
    f_max = float(np.max(np.abs(truth))) if truth.size else 1.0
    # Only the leading p0 evaluation contributes here — no accumulation
    # over the polynomial body, so depth=1 ulp scaling suffices.
    slack = 8.0 * eps * max(f_max, 1.0)
    legacy_floor = 1e-5 if np_dt == np.float32 else 1e-12
    tol = max(slack, legacy_floor)

    err = np.max(np.abs(p0 - truth))
    assert err <= tol, (
        f"warp {name} d{degree} {dtype} degenerate-interval: |p0 - f(x0)|={err:.3e} > tol={tol:.3e}"
    )

    # Bracket cells must also bracket the truth in the degenerate case.
    # Coeff layout: see `_build_launcher`. Worst-case column-pair indices:
    if degree == 1:
        lo_idx, hi_idx = 1, 2
    elif degree == 2:
        lo_idx, hi_idx = 2, 3
    else:
        lo_idx, hi_idx = 3, 4
    bound_lo = np.minimum(coeffs[:, lo_idx], coeffs[:, hi_idx])
    bound_hi = np.maximum(coeffs[:, lo_idx], coeffs[:, hi_idx])
    # At x = x0 the higher-order term contributes zero, so the bracket
    # in coefficient space must still be finite.
    assert np.all(np.isfinite(bound_lo))
    assert np.all(np.isfinite(bound_hi))


@pytest.mark.parametrize("name", ["relu", "leaky_relu", "abs", "hard_silu"])
@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("dtype,jnp_dt,wp_dt,np_dt", _DTYPE_SETS)
def test_warp_piecewise_kink_bracket_holds(name, degree, dtype, jnp_dt, wp_dt, np_dt):
    """Pattern C — bracket validity at the kinks of piecewise functions.

    The random-width validity test sets `x0 = uniform(x_lo, x_hi)`; the
    probability of straddling the kink at 0 (for relu/leaky_relu/abs) or
    at +/-3 (for hard_silu) is small, so the `is_kink` branch in
    ``enclosure_abs`` (line 567) and the QUAD_EPS guards in
    ``enclosure_hard_silu`` (lines 1128, 1132) are not exercised.
    """
    kinks = {
        "abs": [0.0],
        "relu": [0.0],
        "leaky_relu": [0.0],
        "hard_silu": [-3.0, 3.0],
    }[name]
    rng = np.random.default_rng(seed=0xC0DE + degree)
    # For each kink, place `x0` slightly off it and pick the interval so
    # that the kink lies strictly inside (arg_l, arg_u).
    rows = []
    for k in kinks:
        for off, w in [(-0.5, 1.0), (0.5, 1.0), (-1e-3, 0.5), (1e-3, 0.5), (0.0, 0.8)]:
            x0_v = k + off
            rows.append((x0_v, x0_v - w, x0_v + w))
            # And a degenerate-interval sample exactly at the kink to
            # hit the limit branch when x0 == kink.
            rows.append((float(k), float(k), float(k)))
    arr = np.asarray(rows, dtype=np_dt)
    x0 = arr[:, 0].copy()
    arg_l = arr[:, 1].copy()
    arg_u = arr[:, 2].copy()
    # Clip hard_silu samples to a domain that the prod kernel handles
    # (the kernel itself supports all reals, but we keep `_NP_GT` valid
    # by keeping the inputs finite — already the case here).
    n = x0.size

    enc_fn = get_elementwise_enclosures(wp_dt, degree)[FUNCTION_NAME_MAP[name]]
    launch = _build_launcher(wp_dt, degree, enc_fn)
    coeffs = launch(n, x0, arg_l, arg_u)

    assert not np.isnan(coeffs).any(), f"warp {name} d{degree} {dtype} kink: NaN in coeffs"
    assert not np.isinf(coeffs).any(), f"warp {name} d{degree} {dtype} kink: Inf in coeffs"

    eps = np.finfo(np_dt).eps
    pts = np.stack([arg_l, x0, arg_u]).astype(np.float64)
    f_max = float(np.max(np.abs(_NP_GT[name](pts))))
    # Higher slack at the kink — the C^1-discontinuity forces the
    # remainder ratio probes to bracket a non-smooth function; one
    # extra factor of degree absorbs the worst-case one-sided cancel.
    slack = 32.0 * degree * eps * max(f_max, 1.0)
    legacy_floor = 1e-4 if np_dt == np.float32 else 1e-9
    tol = max(slack, legacy_floor)

    v = _bracket_violation(name, x0, arg_l, arg_u, coeffs, degree, n_samples=257)
    assert v <= tol, (
        f"warp {name} d{degree} {dtype} kink: bracket violation {v:.3e} > tol={tol:.3e}"
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_stable_softplus_primitive(dtype):
    """Audit the port against the existing mathematical quotient oracle."""
    from mpmath import mp

    from jnp_bounds.warp_kernels.enclosures.softplus import softplus_functions
    from tests._containment import ContainmentCheck
    from tests.integration.test_softplus_enclosure_stability import _mp_q_at

    centers = np.repeat(np.array([-120, -100, -40, -2, -0.37, 0, 0.37, 2, 40, 100, 120], dtype), 6)
    radii = np.tile(np.array([0, 0.005, 0.02, 0.5, 2, 100], dtype), 11)
    lo, hi = centers - radii, centers + radii
    wd = wp.float32 if dtype == np.float32 else wp.float64
    enclose, _ = softplus_functions(wd)
    coeffs = _build_launcher(wd, 2, enclose)(len(centers), centers, lo, hi)
    assert np.all(np.isfinite(coeffs)) and np.all(coeffs[:, 2] <= coeffs[:, 3])
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    with mp.workdps(140):
        truths, lowers, uppers = [], [], []
        for c, l, h, row in zip(centers, lo, hi, coeffs):
            for x in [l, c, h, np.clip(-c, l, h)]:
                truths.append(_mp_q_at(float(c), float(x)))
                lowers.append(float(row[2]))
                uppers.append(float(row[3]))
        check.observe(lowers, uppers, truths, msg="Warp Softplus mathematical remainder")
    # Closed-form oracle avoids cancellation for subnormal centers.
    threshold = dtype(2.0 ** (-12 if dtype == np.float32 else -26))
    info = np.finfo(dtype)
    positive = np.concatenate(
        [
            np.array(
                [
                    info.smallest_subnormal,
                    info.tiny,
                    threshold,
                    np.nextafter(threshold, dtype(0)),
                    np.nextafter(threshold, dtype(1)),
                ],
                dtype=dtype,
            ),
            np.geomspace(float(threshold), 120, 513).astype(dtype),
        ]
    )
    peak_centers = np.concatenate([-positive, np.array([0], dtype=dtype), positive])
    extent = np.maximum(dtype(1), dtype(2) * np.abs(peak_centers))
    peaks = _build_launcher(wd, 2, enclose)(len(peak_centers), peak_centers, -extent, extent)[:, 3]
    with mp.workdps(140):
        for c, upper in zip(peak_centers, peaks):
            a = mp.mpf(float(c))
            truth = mp.tanh(a / 2) / (4 * a) if a else mp.mpf(1) / 8
            assert mp.mpf(float(upper)) >= truth, (c, upper, truth)
    assert np.all(peaks <= dtype(0.125))
    # Finish last: a small quotient miss must not skip the peak audit.
    check.finish()
