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
import jax.numpy as jnp  # noqa: E402

import warp as wp  # noqa: E402

from jnp_bounds.elementwise_functions import FUNCTION_NAME_MAP  # noqa: E402
from jnp_bounds.warp_kernels.enclosures.elementwise_enclosures import (  # noqa: E402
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
    "abs":        lambda x: np.abs(x),
    "exp":        lambda x: np.exp(x),
    "log":        lambda x: np.log(np.maximum(x, 1e-300)),
    "sigmoid":    lambda x: np.where(x >= 0, 1.0/(1.0+np.exp(-x)),
                                     np.exp(x)/(1.0+np.exp(x))),
    "softplus":   lambda x: np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0),
    "swish":      lambda x: x / (1.0 + np.exp(-x)),
    "relu":       lambda x: np.maximum(0.0, x),
    "leaky_relu": lambda x: np.where(x > 0, x, 0.01 * x),
    "gelu":       lambda x: 0.5 * x * (1.0 + scipy_erf(x / math.sqrt(2.0))),
    "hard_silu":  lambda x: x * np.clip((x + 3.0) / 6.0, 0.0, 1.0),
}

_DOMAINS = {
    "abs":        ((-3.0,  3.0), (0.05, 0.5)),
    "exp":        ((-2.0,  2.0), (0.05, 0.5)),
    "log":        (( 0.5,  3.0), (0.05, 0.3)),
    "sigmoid":    ((-3.0,  3.0), (0.05, 0.5)),
    "softplus":   ((-3.0,  3.0), (0.05, 0.5)),
    "swish":      ((-3.0,  3.0), (0.05, 0.5)),
    "relu":       ((-2.0,  2.0), (0.05, 0.3)),
    "leaky_relu": ((-2.0,  2.0), (0.05, 0.3)),
    "gelu":       ((-2.0,  2.0), (0.05, 0.3)),
    "hard_silu":  ((-2.5,  2.5), (0.05, 0.3)),
}

_FUNC_NAMES = list(_DOMAINS.keys())

_DTYPE_SETS = [
    ("float32", jnp.float32, wp.float32, np.float32),
    ("float64", jnp.float64, wp.float64, np.float64),
]


# ---------------------------------------------------------------------------
# Warp launch factories — one factory per dtype (so the kernel definition
# uses a fixed module-level annotation name).
# ---------------------------------------------------------------------------
def _make_warp_launch_f32(degree, enc_fn):
    if degree == 1:
        @wp.kernel
        def kern(x0:      _arr_t_f32,
                 arg_l:   _arr_t_f32,
                 arg_u:   _arr_t_f32,
                 out_p0:  _arr_t_f32,
                 out_p1l: _arr_t_f32,
                 out_p1u: _arr_t_f32):
            tid = wp.tid()
            res = enc_fn(x0[tid], arg_l[tid], arg_u[tid])
            out_p0[tid] = res.p0
            out_p1l[tid] = res.p1_l
            out_p1u[tid] = res.p1_u
    elif degree == 2:
        @wp.kernel
        def kern(x0:      _arr_t_f32,
                 arg_l:   _arr_t_f32,
                 arg_u:   _arr_t_f32,
                 out_p0:  _arr_t_f32,
                 out_p1:  _arr_t_f32,
                 out_p2l: _arr_t_f32,
                 out_p2u: _arr_t_f32):
            tid = wp.tid()
            res = enc_fn(x0[tid], arg_l[tid], arg_u[tid])
            out_p0[tid]  = res.p0
            out_p1[tid]  = res.p1
            out_p2l[tid] = res.p2_l
            out_p2u[tid] = res.p2_u
    else:
        @wp.kernel
        def kern(x0:      _arr_t_f32,
                 arg_l:   _arr_t_f32,
                 arg_u:   _arr_t_f32,
                 out_p0:  _arr_t_f32,
                 out_p1:  _arr_t_f32,
                 out_p2:  _arr_t_f32,
                 out_p3l: _arr_t_f32,
                 out_p3u: _arr_t_f32):
            tid = wp.tid()
            res = enc_fn(x0[tid], arg_l[tid], arg_u[tid])
            out_p0[tid]  = res.p0
            out_p1[tid]  = res.p1
            out_p2[tid]  = res.p2
            out_p3l[tid] = res.p3_l
            out_p3u[tid] = res.p3_u
    return kern


def _make_warp_launch_f64(degree, enc_fn):
    if degree == 1:
        @wp.kernel
        def kern(x0:      _arr_t_f64,
                 arg_l:   _arr_t_f64,
                 arg_u:   _arr_t_f64,
                 out_p0:  _arr_t_f64,
                 out_p1l: _arr_t_f64,
                 out_p1u: _arr_t_f64):
            tid = wp.tid()
            res = enc_fn(x0[tid], arg_l[tid], arg_u[tid])
            out_p0[tid] = res.p0
            out_p1l[tid] = res.p1_l
            out_p1u[tid] = res.p1_u
    elif degree == 2:
        @wp.kernel
        def kern(x0:      _arr_t_f64,
                 arg_l:   _arr_t_f64,
                 arg_u:   _arr_t_f64,
                 out_p0:  _arr_t_f64,
                 out_p1:  _arr_t_f64,
                 out_p2l: _arr_t_f64,
                 out_p2u: _arr_t_f64):
            tid = wp.tid()
            res = enc_fn(x0[tid], arg_l[tid], arg_u[tid])
            out_p0[tid]  = res.p0
            out_p1[tid]  = res.p1
            out_p2l[tid] = res.p2_l
            out_p2u[tid] = res.p2_u
    else:
        @wp.kernel
        def kern(x0:      _arr_t_f64,
                 arg_l:   _arr_t_f64,
                 arg_u:   _arr_t_f64,
                 out_p0:  _arr_t_f64,
                 out_p1:  _arr_t_f64,
                 out_p2:  _arr_t_f64,
                 out_p3l: _arr_t_f64,
                 out_p3u: _arr_t_f64):
            tid = wp.tid()
            res = enc_fn(x0[tid], arg_l[tid], arg_u[tid])
            out_p0[tid]  = res.p0
            out_p1[tid]  = res.p1
            out_p2[tid]  = res.p2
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
        wp_l  = wp.from_numpy(l_np,  dtype=wp_dtype)
        wp_u  = wp.from_numpy(u_np,  dtype=wp_dtype)
        if degree == 1:
            p0  = wp.zeros(n, dtype=wp_dtype)
            p1l = wp.zeros(n, dtype=wp_dtype)
            p1u = wp.zeros(n, dtype=wp_dtype)
            wp.launch(kern, dim=n, inputs=[wp_x0, wp_l, wp_u, p0, p1l, p1u])
            wp.synchronize()
            arr0 = p0.numpy()
            return np.column_stack([arr0, p1l.numpy(), p1u.numpy(),
                                    np.zeros((n, 2), dtype=arr0.dtype)])
        if degree == 2:
            p0  = wp.zeros(n, dtype=wp_dtype)
            p1  = wp.zeros(n, dtype=wp_dtype)
            p2l = wp.zeros(n, dtype=wp_dtype)
            p2u = wp.zeros(n, dtype=wp_dtype)
            wp.launch(kern, dim=n, inputs=[wp_x0, wp_l, wp_u, p0, p1, p2l, p2u])
            wp.synchronize()
            arr0 = p0.numpy()
            return np.column_stack([arr0, p1.numpy(), p2l.numpy(),
                                    p2u.numpy(),
                                    np.zeros((n, 1), dtype=arr0.dtype)])
        # degree 3
        p0  = wp.zeros(n, dtype=wp_dtype)
        p1  = wp.zeros(n, dtype=wp_dtype)
        p2  = wp.zeros(n, dtype=wp_dtype)
        p3l = wp.zeros(n, dtype=wp_dtype)
        p3u = wp.zeros(n, dtype=wp_dtype)
        wp.launch(kern, dim=n,
                  inputs=[wp_x0, wp_l, wp_u, p0, p1, p2, p3l, p3u])
        wp.synchronize()
        return np.column_stack([p0.numpy(), p1.numpy(), p2.numpy(),
                                p3l.numpy(), p3u.numpy()])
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
@pytest.mark.parametrize("dt_str,jnp_dt,wp_dt,np_dt", _DTYPE_SETS)
def test_warp_unit_validity(name, degree, dt_str, jnp_dt, wp_dt, np_dt):
    """Pattern C — bracket holds on a 256-input batch (the unit-tier
    sample floor)."""
    (x_lo, x_hi), (w_lo, w_hi) = _DOMAINS[name]
    rng = np.random.default_rng(seed=0xBEAD + degree)
    n = 256
    x0 = rng.uniform(x_lo, x_hi, n).astype(np_dt)
    w  = rng.uniform(w_lo, w_hi, n).astype(np_dt)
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

    v = _bracket_violation(name, x0, arg_l, arg_u, coeffs, degree,
                           n_samples=128)
    assert v <= tol, (
        f"warp {name} d{degree} {dt_str}: bracket violation "
        f"{v:.3e} > tol={tol:.3e}")


@pytest.mark.parametrize("name", _FUNC_NAMES)
@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("dt_str,jnp_dt,wp_dt,np_dt", _DTYPE_SETS)
def test_warp_unit_no_nan_or_inf(name, degree, dt_str, jnp_dt, wp_dt, np_dt):
    """No NaN/Inf in the unit-tier batch."""
    (x_lo, x_hi), (w_lo, w_hi) = _DOMAINS[name]
    rng = np.random.default_rng(seed=0xFEED + degree)
    n = 256
    x0 = rng.uniform(x_lo, x_hi, n).astype(np_dt)
    w  = rng.uniform(w_lo, w_hi, n).astype(np_dt)
    arg_l = (x0 - w).astype(np_dt)
    arg_u = (x0 + w).astype(np_dt)
    if name == "log":
        arg_l = np.maximum(arg_l, np_dt(1e-3))
        x0 = np.maximum(x0, arg_l + np_dt(1e-3))

    enc_fn = get_elementwise_enclosures(wp_dt, degree)[FUNCTION_NAME_MAP[name]]
    launch = _build_launcher(wp_dt, degree, enc_fn)
    coeffs = launch(n, x0, arg_l, arg_u)
    assert not np.isnan(coeffs).any(), \
        f"warp {name} d{degree} {dt_str}: NaN in output coeffs"
    assert not np.isinf(coeffs).any(), \
        f"warp {name} d{degree} {dt_str}: Inf in output coeffs"


@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("wp_dt", [wp.float32, wp.float64])
def test_warp_registry_contains_all_functions(degree, wp_dt):
    """Structural — the registry returned by ``get_elementwise_enclosures``
    must populate every (function_name → function_index) slot in
    FUNCTION_NAME_MAP for every valid (wp_dtype, degree) combination."""
    registry = get_elementwise_enclosures(wp_dt, degree)
    for name, idx in FUNCTION_NAME_MAP.items():
        assert idx in registry, (
            f"warp registry missing function {name} (idx={idx}) for "
            f"wp_dtype={wp_dt} degree={degree}")
