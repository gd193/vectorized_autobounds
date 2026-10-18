"""Exact rational arithmetic for building constant tables, rounded once by callers."""

from fractions import Fraction
from math import comb


def bernoulli(m: int) -> list[Fraction]:
    """B_0..B_m (B_1 = -1/2) by the standard recurrence."""
    numbers = [Fraction(1)]
    for n in range(1, m + 1):
        numbers.append(-sum(comb(n + 1, k) * numbers[k] for k in range(n)) / (n + 1))
    return numbers
