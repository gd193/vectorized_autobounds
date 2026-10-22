"""Backend-neutral log series tables and error-budget constants."""

from fractions import Fraction
from functools import cache

import numpy as np

# The series arm covers t = (x - x0)/x0 in [_LOG_T_LOW, _LOG_T_HIGH], where
# s = t/(2 + t) satisfies |s| <= 1/2, so its variable w = s**2 is at most 1/4.
_LOG_T_LOW = -2 / 3
_LOG_T_HIGH = 2.0

# Terms keep the truncation tail at w = 1/4, (4/3)*4**-n/(2n + 1), below eps/32
# of the smallest series value 1/3.
_TERMS = {np.dtype("float32"): 14, np.dtype("float64"): 28}

# Outward widening in multiples of eps of the summed term magnitudes. A
# first-order tally of the series arm in float32 (2-ulp GPU division for t,
# 1/(2 + t) and each of the d divisions by x0; m enters cubed) is about 15 eps;
# sampled errors against mpmath stay below 3 eps.
_K_LOG = 16


@cache
def _series(offset: int, dtype: np.dtype) -> tuple[float, ...]:
    """1/(2k + offset) for k < terms, from exact rationals rounded once to binary64.

    offset 1 gives B(w) = atanh(s)/s, offset 3 gives A(w) = (atanh(s) - s)/s**3.
    """
    return tuple(float(Fraction(1, 2 * k + offset)) for k in range(_TERMS[dtype]))
