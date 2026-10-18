"""Backend-neutral tanh series tables, error-budget constants and turning points."""

from fractions import Fraction
from math import comb, factorial

import numpy as np

# --- Series --------------------------------------------------------------------

_TANH_T_SERIES = 0.5


def _bernoulli(m: int) -> list[Fraction]:
    numbers = [Fraction(1)]
    for n in range(1, m + 1):
        numbers.append(-sum(comb(n + 1, k) * numbers[k] for k in range(n)) / (n + 1))
    return numbers


def _tail_coefficients(count: int) -> tuple[float, ...]:
    """P with (tanh(t) - t)/t**2 = t*P(t**2), from tanh = sum 4^k(4^k-1)B_2k t^(2k-1)/(2k)!.

    Exact rationals, rounded once to binary64. The radius of convergence is pi/2,
    so at |t| <= _TANH_T_SERIES each term shrinks by about (2t/pi)**2 ~ 0.1.
    Unlike the log1p tail in _softplus_coefficients, plain Taylor is short here.
    """
    numbers = _bernoulli(2 * count + 4)
    return tuple(
        float(Fraction(4**k * (4**k - 1)) * numbers[2 * k] / factorial(2 * k))
        for k in range(2, count + 2)
    )


# Term counts put the truncation tail at |t| = 1/2 below eps/48 (4.1e-10 for
# float32, 4.6e-18 for float64). |P| >= 0.30 there, so truncation stays a small
# fraction of one ulp of |A| and the relative series budget absorbs it.
_P_F32 = _tail_coefficients(9)
_P_F64 = _tail_coefficients(17)


def _series(dtype: np.dtype) -> tuple[float, ...]:
    """P table for the working dtype, resolved at trace time."""
    return _P_F32 if dtype == np.float32 else _P_F64


# --- Padding -------------------------------------------------------------------

# Outward widening in multiples of eps, applied to the summed magnitudes of the
# contributing terms rather than to |R|: the ratio has genuine zeros, where the
# tangent at x0 crosses the inflected curve. A sweep of 33k center/offset pairs
# per dtype (|x0| <= 1000, 1e-12 <= |t| <= 1000) against mpmath measured worst
# errors of 3.5 (series) and 2.5 (direct) on both CPU and GPU, in this unit.
# Sampled evidence, not a rounding proof; keep regression coverage.
_K_TANH_SERIES = 8
_K_TANH_DIRECT = 8

# --- Turning points of the top-coefficient derivative ----------------------------
# The decimals are rounded; callers pad outward.

# Degree 2: zeros of tanh''' are +/- atanh(1/sqrt(3)) = +/- alpha. tanh'' is
# decreasing between them and increasing outside. The peak of tanh''/2 =
# -tanh*sech**2 is 2/(3*sqrt(3)) at -alpha.
_TANH_ALPHA = 0.6584789484624084
_TANH_PEAK = 0.3849001794597505

# Degree 3: nonzero zeros of the fourth derivative are +/- atanh(sqrt(2/3)) =
# +/- beta. The third derivative over 3! ranges over [-1/3, 1/9]: -1/3 at 0 and
# 1/9 at +/- beta.
_TANH_BETA = 1.1462158347805889
_TANH_CUBIC_PEAK = 1 / 9
_TANH_CUBIC_TROUGH = -1 / 3
