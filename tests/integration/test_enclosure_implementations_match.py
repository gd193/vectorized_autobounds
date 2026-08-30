"""JAX/Warp agreement tests for elementwise enclosures.

The JAX implementation in ``jnp_bounds.primitive_enclosures`` and the Warp
implementation in ``jnp_bounds.warp_kernels.enclosures`` are compared on
Taylor coefficients. Interval endpoints may differ because the backends use
different numerical formulas; endpoint soundness is tested separately.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from jnp_bounds import elementwise_functions as ef
from jnp_bounds import primitive_enclosures as pe
from jnp_bounds.types import Interval

# This module defines Warp kernels at import time, so it belongs wholly to
# the Warp gate.
pytestmark = pytest.mark.warp

# Per-function safe domains: avoid kinks for non-smooth functions and
# the log singularity. Width range is small to keep the truth-sampling
# effort bounded but large enough to actually exercise the enclosure
# (zero-width intervals collapse to L'Hopital edge cases).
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

_NAME_TO_FID = {
    "abs": ef.ABS,
    "exp": ef.EXP,
    "log": ef.LOG,
    "sigmoid": ef.SIGMOID,
    "softplus": ef.SOFTPLUS,
    "swish": ef.SWISH,
    "relu": ef.RELU,
    "leaky_relu": ef.LEAKY_RELU,
    "gelu": ef.GELU,
    "hard_silu": ef.HARD_SILU,
}


def _sample_inputs(name, np_dt, n=64, seed=20240507):
    """Deterministic seed grid in the per-function safe domain."""
    (x_lo, x_hi), (w_lo, w_hi) = _DOMAINS[name]
    rng = np.random.default_rng(seed=seed)
    x0 = rng.uniform(x_lo, x_hi, n).astype(np_dt)
    w = rng.uniform(w_lo, w_hi, n).astype(np_dt)
    arg_l = (x0 - w).astype(np_dt)
    arg_u = (x0 + w).astype(np_dt)
    if name == "log":
        arg_l = np.maximum(arg_l, np_dt(1e-3))
        x0 = np.maximum(x0, arg_l + np_dt(1e-3))
        arg_u = np.maximum(arg_u, x0 + np_dt(1e-3))
    return x0, arg_l, arg_u


def _jax_coeffs(fid, x0_np, arg_l_np, arg_u_np, jnp_dt, degree):
    """Run the jax reference enclosure and return coeffs in numpy layout.

    Each sample must still enter ``get_elementwise_taylor_enclosure`` as a
    one-dimensional scalar input, ``shape == (1,)``. Passing the whole batch
    directly would be interpreted as one higher-dimensional enclosure.  A vmap
    preserves the scalar-input semantics while avoiding 64 separate Python/JAX
    dispatches per parameter cell.
    """
    x0 = jnp.asarray(x0_np, dtype=jnp_dt)
    arg_l = jnp.asarray(arg_l_np, dtype=jnp_dt)
    arg_u = jnp.asarray(arg_u_np, dtype=jnp_dt)

    def one(x0_i, arg_l_i, arg_u_i):
        tr = Interval(arg_l_i[None], arg_u_i[None])
        enc = pe.get_elementwise_taylor_enclosure(fid, x0_i[None], tr, degree)
        return (
            enc.real_coeffs[:, 0],
            enc.interval_coeffs.lower.reshape(-1)[0],
            enc.interval_coeffs.upper.reshape(-1)[0],
        )

    real, lower, upper = jax.vmap(one)(x0, arg_l, arg_u)
    return np.concatenate(
        [
            np.asarray(real[:, :degree], dtype=np.float64),
            np.asarray(lower, dtype=np.float64)[:, None],
            np.asarray(upper, dtype=np.float64)[:, None],
        ],
        axis=1,
    )


_AGREEMENT_FUNCS = [
    "abs",
    "exp",
    "log",
    "sigmoid",
    "softplus",
    "swish",
    "relu",
    "leaky_relu",
    "gelu",
    "hard_silu",
]


# ---------------------------------------------------------------------------
# JAX ↔ Warp Taylor-coefficient agreement
# ---------------------------------------------------------------------------
import warp as wp

from jnp_bounds.elementwise_functions import FUNCTION_NAME_MAP
from jnp_bounds.warp_kernels.enclosures.elementwise_enclosures import (
    get_elementwise_enclosures,
)

wp.init()

# Module-level warp array types — the kernel-annotation evaluator
# (Python 3.14 / PEP 649) resolves names via ``func.__globals__``,
# so the array type must live here, not in a closure.
_arr_t_f32 = wp.array(dtype=wp.float32)
_arr_t_f64 = wp.array(dtype=wp.float64)


def _warp_kern_deg2_f32(enc_fn):
    @wp.kernel  # type: ignore[untyped-decorator]
    def kern(
        x0: _arr_t_f32,  # type: ignore[valid-type]
        arg_l: _arr_t_f32,  # type: ignore[valid-type]
        arg_u: _arr_t_f32,  # type: ignore[valid-type]
        out_p0: _arr_t_f32,  # type: ignore[valid-type]
        out_p1: _arr_t_f32,  # type: ignore[valid-type]
        out_p2l: _arr_t_f32,  # type: ignore[valid-type]
        out_p2u: _arr_t_f32,  # type: ignore[valid-type]
    ):
        tid = wp.tid()
        res = enc_fn(x0[tid], arg_l[tid], arg_u[tid])
        out_p0[tid] = res.p0
        out_p1[tid] = res.p1
        out_p2l[tid] = res.p2_l
        out_p2u[tid] = res.p2_u

    return kern


def _warp_kern_deg2_f64(enc_fn):
    @wp.kernel  # type: ignore[untyped-decorator]
    def kern(
        x0: _arr_t_f64,  # type: ignore[valid-type]
        arg_l: _arr_t_f64,  # type: ignore[valid-type]
        arg_u: _arr_t_f64,  # type: ignore[valid-type]
        out_p0: _arr_t_f64,  # type: ignore[valid-type]
        out_p1: _arr_t_f64,  # type: ignore[valid-type]
        out_p2l: _arr_t_f64,  # type: ignore[valid-type]
        out_p2u: _arr_t_f64,  # type: ignore[valid-type]
    ):
        tid = wp.tid()
        res = enc_fn(x0[tid], arg_l[tid], arg_u[tid])
        out_p0[tid] = res.p0
        out_p1[tid] = res.p1
        out_p2l[tid] = res.p2_l
        out_p2u[tid] = res.p2_u

    return kern


def _warp_coeffs_deg2(name, x0, arg_l, arg_u, wp_dtype):
    enc_fn = get_elementwise_enclosures(wp_dtype, 2)[FUNCTION_NAME_MAP[name]]
    kern = (
        _warp_kern_deg2_f32(enc_fn)
        if wp_dtype is wp.float32
        else _warp_kern_deg2_f64(enc_fn)
    )
    n = len(x0)
    wp_x0 = wp.from_numpy(x0, dtype=wp_dtype)
    wp_l = wp.from_numpy(arg_l, dtype=wp_dtype)
    wp_u = wp.from_numpy(arg_u, dtype=wp_dtype)
    p0 = wp.zeros(n, dtype=wp_dtype)
    p1 = wp.zeros(n, dtype=wp_dtype)
    p2l = wp.zeros(n, dtype=wp_dtype)
    p2u = wp.zeros(n, dtype=wp_dtype)
    wp.launch(kern, dim=n, inputs=[wp_x0, wp_l, wp_u, p0, p1, p2l, p2u])
    wp.synchronize()
    return np.column_stack([p0.numpy(), p1.numpy(), p2l.numpy(), p2u.numpy()]).astype(
        np.float64
    )


_WP_DTYPES = [
    (jnp.float32, np.float32, wp.float32, "float32"),
    (jnp.float64, np.float64, wp.float64, "float64"),
]


# This test executes CUDA kernels.
@pytest.mark.warp
@pytest.mark.parametrize("name", _AGREEMENT_FUNCS)
@pytest.mark.parametrize("jnp_dt,np_dt,wp_dt,dt_str", _WP_DTYPES)
def test_jax_and_warp_enclosures_agree_on_taylor_coeffs_deg2(
    name, jnp_dt, np_dt, wp_dt, dt_str
):
    """The warp-kernel deg-2 enclosure and the JAX reference must agree
    on the deterministic Taylor coefficients (``p0``, ``p1``) — these
    are pinned by ``f(x0)`` and ``f'(x0)``, so any divergence beyond
    ulp-scale indicates a real numerical bug in one backend or a
    silent algebraic divergence (e.g. a swapped sigmoid fast-path).

    Interval-coeff endpoints (``p2_l``, ``p2_u``) are NOT compared —
    the two backends sometimes pick different remainder formulas
    (Theorem 2 sharp vs Lagrange fallback), and that's a heuristic
    choice. The width-tightness comparison on the sharp-path subset
    lives in ``tests/integration/test_warp_enclosures.py``.
    """
    x0, arg_l, arg_u = _sample_inputs(name, np_dt)
    fid = _NAME_TO_FID[name]

    jax_c = _jax_coeffs(fid, x0, arg_l, arg_u, jnp_dt, degree=2)
    warp_c = _warp_coeffs_deg2(name, x0, arg_l, arg_u, wp_dt)

    eps = np.finfo(np_dt).eps
    # 64 ulp of slack scaled by |coeff|, floored at 1.0 — same convention
    # as the JAX comparison convention. Each Taylor coefficient is
    # f^(k)(x0)/k!; the warp implementation may use slightly different
    # numerically-equivalent algebraic forms for f and its derivatives,
    # which can differ by a handful of ulp at fp32. fp64 is tighter.
    for k in (0, 1):
        diff = np.abs(warp_c[:, k] - jax_c[:, k])
        slack = 64.0 * eps * np.maximum(np.abs(jax_c[:, k]), 1.0)
        bad = diff > slack
        if np.any(bad):
            try:
                i = int(np.argmax(diff - slack))
            except (TypeError, ValueError, OverflowError) as exc:
                raise AssertionError(
                    "could not identify the largest JAX↔Warp coefficient divergence"
                ) from exc
            raise AssertionError(
                f"jax↔warp {name} d2 {dt_str} coeff {k} diverges:\n"
                f"  jax  = {jax_c[i, k]:.6e}\n"
                f"  warp = {warp_c[i, k]:.6e}\n"
                f"  diff = {diff[i]:.3e}, slack = {slack[i]:.3e}\n"
                f"  at x0={x0[i]:.4f} arg_l={arg_l[i]:.4f} "
                f"arg_u={arg_u[i]:.4f}"
            )
