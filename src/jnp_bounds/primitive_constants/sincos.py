"""Backend-neutral sin/cos series tables, error-budget constants and guards."""

from fractions import Fraction
from functools import cache
from math import factorial

import numpy as np

# --- Series --------------------------------------------------------------------

_SINCOS_T_SERIES = 1.0

# Terms keep the truncation tail at |t| = 1 below eps/64 of |C| >= 0.45 and of
# |S/t| >= 0.15; the alternating terms shrink by at least 1/12 per step, so the
# Horner chain has no cancellation.
_TERMS = {np.dtype("float32"): 7, np.dtype("float64"): 11}


@cache
def _series(dtype: np.dtype) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Tables in u = t**2 for C = (cos t - 1)/t**2 and S/t = (sin t - t)/t**3.

    C = sum_j (-1)**(j+1) u**j/(2j+2)!,  S/t = sum_j (-1)**(j+1) u**j/(2j+3)!,
    from exact rationals rounded once to binary64.
    """
    terms = range(_TERMS[np.dtype(dtype)])
    c = tuple(float(Fraction((-1) ** (j + 1), factorial(2 * j + 2))) for j in terms)
    s = tuple(float(Fraction((-1) ** (j + 1), factorial(2 * j + 3))) for j in terms)
    return c, s


# --- Padding -------------------------------------------------------------------

# Outward widening in multiples of eps of the summed term magnitudes (e.g.
# |f(x0)*C| + |f'(x0)*S|): the ratio has genuine zeros wherever the secant or
# tangent crosses the curve. Covers native sin/cos (<= 1.4 ulp measured on CPU
# and GPU, including near multiples of pi/2 and |x| up to 1e15) and the rounding
# of t = x - x0. A GPU sweep of 4.6k center/offset pairs per dtype (|x0| <= 1e30,
# |t| <= 1e4) against mpmath measured worst errors of 2.1 in this unit.
# Sampled evidence, not a rounding proof; keep regression coverage.
_K_SINCOS = 4

# Widening, in ulps of the value, of native sin/cos used directly as f^(d) bounds.
_K_RANGE = 1.5

# --- Phase guards ----------------------------------------------------------------

# Strictly below pi by more than the rounding of a width or offset near pi in
# float32, so a region accepted as shorter than pi (or as inside a window of
# half-width pi) is so in exact arithmetic.
_PI_LOWER = 3.14159

# Angle comparisons in the range helper include an extremum when it lies within
# this many eps (times 1 + width) of the region: inclusion only widens the range.
_K_ANGLE = 16
