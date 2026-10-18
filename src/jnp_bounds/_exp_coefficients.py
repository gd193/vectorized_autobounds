"""Backend-neutral exp series tables and error-budget constants."""

from fractions import Fraction
from functools import cache
from math import factorial

import numpy as np

_EXP_T_SERIES = 1.0

# Terms keep the truncation tail at |t| = 1 below eps/16 of E_d(-1) >= 0.13/d!.
_TERMS = {np.dtype("float32"): 13, np.dtype("float64"): 20}

# Outward widening in multiples of eps of the summed term magnitudes.
_K_EXP = 8


@cache
def _series(degree: int, dtype: np.dtype) -> tuple[float, ...]:
    """1/(d+j)! from exact rationals, rounded once to binary64."""
    return tuple(float(Fraction(1, factorial(degree + j))) for j in range(_TERMS[dtype]))
