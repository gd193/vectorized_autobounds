"""Exact rational arithmetic for building constant tables, rounded once by callers."""

from fractions import Fraction
from functools import cache
from math import comb, factorial


def bernoulli(m: int) -> list[Fraction]:
    """B_0..B_m (B_1 = -1/2) by the standard recurrence."""
    numbers = [Fraction(1)]
    for n in range(1, m + 1):
        numbers.append(-sum(comb(n + 1, k) * numbers[k] for k in range(n)) / (n + 1))
    return numbers


@cache
def coth_series(*, single: bool) -> tuple[Fraction, ...]:
    """C(d)=((d/2)coth(d/2)-1)/d² in ascending powers of d² for |d| <= 2.

    The alternating tails of C and (d*C)' decrease on this domain.
    Their first omitted terms bound both absolute truncation errors by
    1.22e-10 (float32) and 2.54e-19 (float64).
    """
    terms = 10 if single else 19
    numbers = bernoulli(2 * terms)
    return tuple(numbers[i] / factorial(i) for i in range(2, 2 * terms + 1, 2))
