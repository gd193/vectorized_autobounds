"""Test-only containment policy: exact pass, small miss xfail, large miss fail.

ULPs use the reference output's binade (including subnormals), not eps times
max(abs(output), 1). Bounds are compared without rounding them to the output
dtype. Call finish only after checking every region and structural invariant.
This is a sampling policy, not a certificate of exact polynomial containment.
"""

from __future__ import annotations

import numpy as np
import pytest
from mpmath import mp
from numpy.typing import ArrayLike, DTypeLike


class ContainmentCheck:
    """Accumulate small misses without letting them hide later hard failures."""

    def __init__(self, *, dtype: DTypeLike, ulp_tolerance: float) -> None:
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError("containment checks require float32 or float64")
        if not np.isfinite(ulp_tolerance) or ulp_tolerance <= 0:
            raise ValueError("ulp_tolerance must be finite and positive")
        self.ulp_tolerance = ulp_tolerance
        self.worst_ulps = 0.0
        self.worst_message = ""

    def observe(
        self, lower: ArrayLike, upper: ArrayLike, truth: ArrayLike, *, msg: str = ""
    ) -> None:
        """Fail above tolerance; defer positive misses up to and including it."""
        __tracebackhide__ = True  # Report at the caller; skips formatting helper frames.
        arrays = [np.asarray(a) for a in (lower, upper, truth)]
        high_precision = any(a.dtype == object for a in arrays)
        if high_precision:
            # Keep mpmath values through subtraction AND threshold comparison.
            convert = np.frompyfunc(mp.mpf, 1, 1)
            lo, hi, value = (np.asarray(convert(a.astype(object))) for a in arrays)
            finite = np.frompyfunc(mp.isfinite, 1, 1)
        else:
            lo, hi, value = (a.astype(np.float64) for a in arrays)
            finite = np.isfinite
        assert lo.shape == hi.shape == value.shape, f"{msg}: containment shape mismatch"
        assert value.size > 0, f"{msg}: no containment samples"
        assert all(np.all(finite(a)) for a in (lo, hi, value)), (
            f"{msg}: nonfinite containment input"
        )
        assert np.all(lo <= hi), f"{msg}: reversed enclosure"

        reference = np.asarray(value, dtype=self.dtype)
        assert np.all(np.isfinite(reference)), f"{msg}: reference exceeds output dtype"
        info = np.finfo(self.dtype.name)
        _, exponent = np.frexp(reference)
        min_exponent = info.minexp - info.nmant
        ulp_exponent = np.where(
            reference == 0,
            min_exponent,
            np.maximum(exponent - info.nmant - 1, min_exponent),
        )
        ulp = np.ldexp(np.ones(value.shape, dtype=np.float64), ulp_exponent)
        with np.errstate(over="ignore"):
            miss = np.asarray(np.maximum(np.maximum(lo - value, value - hi), 0.0))
            distances = np.asarray(miss / ulp)
        index = int(np.argmax(distances))
        worst = distances.flat[index]
        detail = (
            f"{msg}: containment miss {float(worst):.17g} output ULPs "
            f"(fail at > {self.ulp_tolerance:g}); flat index {index}, "
            f"truth={value.flat[index]!r}, "
            f"bounds=[{lo.flat[index]!r}, {hi.flat[index]!r}], "
            f"absolute miss={miss.flat[index]!r}"
        )
        assert worst <= self.ulp_tolerance, detail
        if worst > self.worst_ulps:
            self.worst_ulps = worst
            self.worst_message = detail

    def finish(self) -> None:
        """Report any positive allowed miss as deferred exact validity, not a pass."""
        __tracebackhide__ = True
        if self.worst_ulps > 0:
            pytest.xfail(f"Exact floating-point enclosure validity deferred: {self.worst_message}")
