"""Drop-in swish enclosure that uses Chebyshev interpolation for [pk_l, pk_u].

Same signature as ``swish_enclosure.swish_enclosure``. Same Taylor-format
output: real coefficients are the Taylor coefficients at x0; the interval
[pk_l, pk_u] bounds the k-th Taylor remainder ratio.

Difference from the MVT (existing) variant: the [pk_l, pk_u] is computed
by Chebyshev interpolation of the ratio function over [arg_l, arg_u] +
analytical root-finding of the interpolant's derivative + tail-safety pad.
This is tighter than sampling at endpoints + analytical critical points
of f^(k), especially when the existing MVT bound is loose (deg 1 ~17×,
deg 3 ~100× for swish).
"""

import numpy as np

from cheb_remainder_bound import cheb_remainder_bound


# ---- Activation + derivatives (identical to swish_enclosure.py) ----------
def _sigmoid(x):
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)),
                    np.exp(x) / (1.0 + np.exp(x)))


def _swish(x):       return x * _sigmoid(x)
def _swish_d1(x):
    s = _sigmoid(x)
    return s + x * s * (1.0 - s)


def _swish_d2(x):
    s = _sigmoid(x)
    s1 = s * (1.0 - s)
    s2 = s1 * (1.0 - 2.0 * s)
    return 2.0 * s1 + x * s2


def _swish_d3(x):
    s = _sigmoid(x)
    s1 = s * (1.0 - s)
    s2 = s1 * (1.0 - 2.0 * s)
    s3 = s2 * (1.0 - 2.0 * s) - 2.0 * s1 * s1
    return 3.0 * s2 + x * s3


# ---- Public entry point ---------------------------------------------------
def swish_enclosure_cheb(
    x0: np.ndarray,
    arg_l: np.ndarray,
    arg_u: np.ndarray,
    degree: int,
    n_nodes: int = 24,
    tail_safety: float = 2.0,
):
    """Same return shape as ``swish_enclosure.swish_enclosure``."""
    if degree not in (1, 2, 3):
        raise ValueError(f"degree must be 1, 2, or 3 (got {degree})")

    is_f32 = (x0.dtype == np.float32)
    x0c   = x0.astype(np.float64)    if is_f32 else x0
    al_c  = arg_l.astype(np.float64) if is_f32 else arg_l
    au_c  = arg_u.astype(np.float64) if is_f32 else arg_u

    p0 = _swish(x0c)
    p1 = _swish_d1(x0c)
    p2 = _swish_d2(x0c) * 0.5

    if degree == 1:
        # r1(x) = (swish(x) - p0) / (x - x0); limit at x0 = swish'(x0) = p1.
        def ratio_fn(x):
            dx = x - x0c[:, None]
            return (_swish(x) - p0[:, None]) / dx
        limit = p1
    elif degree == 2:
        # r2(x) = (swish(x) - p0 - p1*dx) / dx^2; limit = swish''(x0)/2 = p2.
        def ratio_fn(x):
            dx = x - x0c[:, None]
            return (_swish(x) - p0[:, None] - p1[:, None] * dx) / (dx * dx)
        limit = p2
    else:  # degree == 3
        # r3(x) = (swish(x) - p0 - p1*dx - p2*dx^2) / dx^3; limit = swish'''(x0)/6.
        def ratio_fn(x):
            dx = x - x0c[:, None]
            return (_swish(x) - p0[:, None] - p1[:, None] * dx
                    - p2[:, None] * dx * dx) / (dx * dx * dx)
        limit = _swish_d3(x0c) * (1.0 / 6.0)

    pk_l, pk_u = cheb_remainder_bound(
        ratio_fn, x0c, al_c, au_c, limit,
        n_nodes=n_nodes, tail_safety=tail_safety,
    )

    if degree == 1:
        result = np.column_stack([p0, pk_l, pk_u])
    elif degree == 2:
        result = np.column_stack([p0, p1, pk_l, pk_u])
    else:
        result = np.column_stack([p0, p1, p2, pk_l, pk_u])

    return result.astype(x0.dtype) if is_f32 else result
