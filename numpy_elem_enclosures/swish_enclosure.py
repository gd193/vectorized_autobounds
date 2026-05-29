"""Clean, self-contained Taylor enclosure for swish(x) = x * sigmoid(x).

Returns degree-1, -2, -3 enclosures in the same coefficient layout as
``elementwise_enclosures.py`` so a drop-in comparison is trivial:

    degree 1:  [p0, pk_l, pk_u]
    degree 2:  [p0, p1, pk_l, pk_u]
    degree 3:  [p0, p1, p2, pk_l, pk_u]

where ``p0 = f(x0)``, ``p1 = f'(x0)``, ``p2 = f''(x0) / 2`` and
``[pk_l, pk_u]`` is the interval bound on the k-th Taylor remainder ratio
``r_k(x) = (f(x) - taylor_{k-1}(x)) / (x - x0)^k``.

Math.
-----
swish(x)    = x · σ(x)
swish'(x)   = σ(x) + x · σ'(x)               where σ' = σ(1-σ)
swish''(x)  = 2σ'(x) + x · σ''(x)            σ'' = σ'(1-2σ)
swish'''(x) = 3σ''(x) + x · σ'''(x)          σ''' = σ''(1-2σ) - 2σ'·σ'

Even-/odd-symmetry: σ' even, σ'' odd, σ''' even, so swish''(-x)=swish''(x)
and swish'''(-x) = -swish'''(x).

Theorem 2 (TASK.md §1.3) wants ``f''`` even AND monotone-decreasing on
[0, ∞). Swish'' is even but **not** monotone-decreasing — it has a local
minimum near x=±3.436 where it goes negative. So we use a *hybrid*:

  pk_u = max(r2(arg_l), r2(arg_u), r2(clamp(-x0)))   — Theorem-2-style
  pk_l = min(r2(arg_l), r2(arg_u))                   — sharp when swish''
                                                       is monotone over
                                                       [arg_l, arg_u]
       = Lagrange bound on swish''/2 otherwise       — always valid

This matches the existing implementation but is written in one ~80 line
function with no inheritance from the registry.

GPU port note.
--------------
The implementation uses only scalar-mappable NumPy ops (np.exp, np.where,
np.minimum/maximum, np.clip, arithmetic) so each row of (x0, arg_l, arg_u)
is independent and the routine maps 1-to-1 to a single Warp scalar thread.
"""

import numpy as np

# ---- Critical-point constants ---------------------------------------------
# Zeros of swish'' = extrema of swish'  (used at degree 1)
_SWISH_D1_EXTREMA = 2.399357
# Zeros of swish''' = extrema of swish''  (used at degree 2 monotonicity)
_SWISH_D2_EXTREMA = 3.435841
# Zeros of swish'''' = extrema of swish''' (used at degree 3)
_SWISH_D3_EXTREMA_A = 1.031958
_SWISH_D3_EXTREMA_B = 4.429235

_EPS_RATIO = 1e-7  # L'Hôpital cutoff: |x - x0| < this → use exact derivative


# ---- Activation + derivatives (numerically stable) ------------------------
def _sigmoid(x):
    # branch-free, overflow-safe form
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)),
                    np.exp(x) / (1.0 + np.exp(x)))


def _sigmoid_d1(x):
    s = _sigmoid(x)
    return s * (1.0 - s)


def _sigmoid_d2(x):
    s = _sigmoid(x)
    s1 = s * (1.0 - s)
    return s1 * (1.0 - 2.0 * s)


def _sigmoid_d3(x):
    s = _sigmoid(x)
    s1 = s * (1.0 - s)
    s2 = s1 * (1.0 - 2.0 * s)
    return s2 * (1.0 - 2.0 * s) - 2.0 * s1 * s1


def _swish(x):       return x * _sigmoid(x)
def _swish_d1(x):    return _sigmoid(x) + x * _sigmoid_d1(x)
def _swish_d2(x):    return 2.0 * _sigmoid_d1(x) + x * _sigmoid_d2(x)
def _swish_d3(x):    return 3.0 * _sigmoid_d2(x) + x * _sigmoid_d3(x)


# ---- Safe Taylor-remainder ratio at a single test point -------------------
def _safe_r1(x, x0, p0, limit_val):
    dx = x - x0
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = (_swish(x) - p0) / dx
    return np.where(np.abs(dx) < _EPS_RATIO, limit_val, ratio)


def _safe_r2(x, x0, p0, p1, limit_val):
    dx = x - x0
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = (_swish(x) - p0 - p1 * dx) / (dx * dx)
    return np.where(np.abs(dx) < _EPS_RATIO, limit_val, ratio)


def _safe_r3(x, x0, p0, p1, p2, limit_val):
    dx = x - x0
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = (_swish(x) - p0 - p1 * dx - p2 * dx * dx) / (dx * dx * dx)
    return np.where(np.abs(dx) < _EPS_RATIO, limit_val, ratio)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def swish_enclosure(x0, arg_l, arg_u, degree):
    """Degree-`degree` Taylor enclosure of swish over [arg_l, arg_u] at x0.

    Args:
      x0, arg_l, arg_u: NumPy arrays of identical shape (n,) and dtype.
        ``x0`` is the Taylor center; ``[arg_l, arg_u]`` is the trust region
        and must contain ``x0``.
      degree: 1, 2, or 3.

    Returns:
      ``(n, k)`` array where ``k = degree + 2``: ``[p0, ..., p_{degree-1},
      pk_l, pk_u]``.
    """
    if degree not in (1, 2, 3):
        raise ValueError(f"degree must be 1, 2, or 3 (got {degree})")

    # Float32 inputs accumulate cancellation noise in the (f - taylor)/dx^k
    # ratio for small |dx|. Upcast for the entire computation; cast back at
    # the very end so the public dtype contract holds.
    is_f32 = (x0.dtype == np.float32)
    x0c   = x0.astype(np.float64)    if is_f32 else x0
    al_c  = arg_l.astype(np.float64) if is_f32 else arg_l
    au_c  = arg_u.astype(np.float64) if is_f32 else arg_u

    p0 = _swish(x0c)
    p1 = _swish_d1(x0c)
    p2 = _swish_d2(x0c) * 0.5

    if degree == 1:
        result = _enclosure_d1(x0c, al_c, au_c, p0, p1)
    elif degree == 2:
        result = _enclosure_d2(x0c, al_c, au_c, p0, p1, p2)
    else:  # degree == 3
        result = _enclosure_d3(x0c, al_c, au_c, p0, p1, p2)

    return result.astype(x0.dtype) if is_f32 else result


# ---------------------------------------------------------------------------
# Degree-1: Lagrange/MVT — bound swish' over [arg_l, arg_u]
# ---------------------------------------------------------------------------
def _enclosure_d1(x0, arg_l, arg_u, p0, p1):
    """r1(x) = swish'(c) for some c ∈ [arg_l, arg_u]  (Mean Value Thm).
    swish' is unimodal-ish: extrema at ±2.399 (= zeros of swish''). Bound by
    the range of swish' over endpoints + interior critical points + x0.
    """
    d1_l  = _swish_d1(arg_l)
    d1_u  = _swish_d1(arg_u)
    d1_x0 = p1                       # swish'(x0)

    pk_l = np.minimum(np.minimum(d1_l, d1_u), d1_x0)
    pk_u = np.maximum(np.maximum(d1_l, d1_u), d1_x0)

    for cp in (-_SWISH_D1_EXTREMA, _SWISH_D1_EXTREMA):
        is_inside = (arg_l <= cp) & (arg_u >= cp)
        d1_cp = _swish_d1(np.full_like(x0, cp))
        pk_l = np.where(is_inside, np.minimum(pk_l, d1_cp), pk_l)
        pk_u = np.where(is_inside, np.maximum(pk_u, d1_cp), pk_u)

    return np.column_stack([p0, pk_l, pk_u])


# ---------------------------------------------------------------------------
# Degree-2: hybrid Theorem-2 upper, sharp-or-Lagrange lower
# ---------------------------------------------------------------------------
def _enclosure_d2(x0, arg_l, arg_u, p0, p1, p2):
    """Theorem-2-style upper bound: pk_u = max(r2 at arg_l, arg_u, clamp(-x0)).
    Lower bound: sharp endpoint formula when swish'' is monotone over the
    interval; Lagrange fallback (range of swish''/2) otherwise.
    """
    limit = p2  # = swish''(x0)/2  (the L'Hôpital limit of r2 at x = x0)

    r_l = _safe_r2(arg_l, x0, p0, p1, limit)
    r_u = _safe_r2(arg_u, x0, p0, p1, limit)
    c   = np.clip(-x0, arg_l, arg_u)
    r_c = _safe_r2(c, x0, p0, p1, limit)

    # Upper bound: Theorem-2-style — true max over the three canonical points.
    # Note: this is correct for swish only because the additional candidates
    # (arg_l, arg_u) cover the case where -x0 falls outside the interval and
    # the far endpoint carries the actual max of r2.
    pk_u = np.maximum(np.maximum(r_l, r_u), r_c)

    # Lower bound — sharp branch (valid when swish'' is monotone over the
    # interval, i.e. the interval lies entirely in one of the four monotone
    # regions of swish''):
    sharp_l = np.minimum(r_l, r_u)

    # Lagrange branch (always valid, but looser): r2 = swish''(ξ)/2 for some
    # ξ ∈ [arg_l, arg_u], so range of swish''/2 over the interval bounds it.
    d2_l  = _swish_d2(arg_l) * 0.5
    d2_u  = _swish_d2(arg_u) * 0.5
    d2_x0 = p2
    lag_l = np.minimum(np.minimum(d2_l, d2_u), d2_x0)
    for cp in (-_SWISH_D2_EXTREMA, 0.0, _SWISH_D2_EXTREMA):
        is_inside = (arg_l <= cp) & (arg_u >= cp)
        v = _swish_d2(np.full_like(x0, cp)) * 0.5
        lag_l = np.where(is_inside, np.minimum(lag_l, v), lag_l)

    # swish'' is monotone iff [arg_l, arg_u] sits inside one of the four
    # monotone regions: (-∞, -C), (-C, 0), (0, C), (C, ∞), with C ≈ 3.436.
    C = _SWISH_D2_EXTREMA
    is_monotone = ((arg_u <= -C) |
                   ((arg_l >= -C) & (arg_u <=  0.0)) |
                   ((arg_l >=  0.0) & (arg_u <=  C)) |
                   (arg_l >=  C))
    pk_l = np.where(is_monotone, sharp_l, lag_l)

    return np.column_stack([p0, p1, pk_l, pk_u])


# ---------------------------------------------------------------------------
# Degree-3: Lagrange — bound swish'''/6 over [arg_l, arg_u]
# ---------------------------------------------------------------------------
def _enclosure_d3(x0, arg_l, arg_u, p0, p1, p2):
    """r3(x) = swish'''(c)/6 for some c ∈ [arg_l, arg_u]  (Lagrange MVT).
    Bound the range of swish'''/6 by sampling endpoints + x0 + interior
    extrema at ±1.032 (= zeros of swish'''') and ±4.429.
    """
    inv6 = 1.0 / 6.0
    d3_l  = _swish_d3(arg_l)  * inv6
    d3_u  = _swish_d3(arg_u)  * inv6
    d3_x0 = _swish_d3(x0)     * inv6

    pk_l = np.minimum(np.minimum(d3_l, d3_u), d3_x0)
    pk_u = np.maximum(np.maximum(d3_l, d3_u), d3_x0)

    for cp in (-_SWISH_D3_EXTREMA_B, -_SWISH_D3_EXTREMA_A,
               _SWISH_D3_EXTREMA_A,  _SWISH_D3_EXTREMA_B):
        is_inside = (arg_l <= cp) & (arg_u >= cp)
        v = _swish_d3(np.full_like(x0, cp)) * inv6
        pk_l = np.where(is_inside, np.minimum(pk_l, v), pk_l)
        pk_u = np.where(is_inside, np.maximum(pk_u, v), pk_u)

    return np.column_stack([p0, p1, p2, pk_l, pk_u])
