"""Boundary and masking regressions for the primitive containment test policy."""

from __future__ import annotations

import numpy as np
import pytest
from mpmath import mp

from tests._containment import ContainmentCheck


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("ulp_tolerance", [2.0, 4.0])
@pytest.mark.parametrize("miss_ulps", [0, 1, 2, 3, 4, 5])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("side", [-1, 1])
def test_containment_threshold(dtype, ulp_tolerance, miss_ulps, sign, side):
    truth = sign * 1.5
    bound = truth + side * miss_ulps * float(np.finfo(dtype).eps)
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=ulp_tolerance)
    if miss_ulps > ulp_tolerance:
        with pytest.raises(AssertionError, match="containment miss"):
            check.observe(bound, bound, truth)
    else:
        check.observe(bound, bound, truth)
        if miss_ulps:
            with pytest.raises(pytest.xfail.Exception, match="validity deferred"):
                check.finish()
        else:
            check.finish()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_small_miss_does_not_hide_later_failure(dtype):
    ulp = float(np.finfo(dtype).eps)
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    check.observe(1.5 + ulp, 1.5 + ulp, 1.5)
    with pytest.raises(AssertionError, match="miss 5 output ULPs"):
        check.observe(1.5, 1.5, 1.5 + 5 * ulp)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_batch_checks_all_samples(dtype):
    ulp = float(np.finfo(dtype).eps)
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    with pytest.raises(AssertionError, match="flat index 1"):
        check.observe([1.5 + ulp, 1.5 + 5 * ulp], [2.0, 2.0], [1.5, 1.5])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("sign", [-1, 1])
def test_reference_binade_at_power_of_two(dtype, sign):
    # Just below 1, adjacent words are half an ULP at the reference 1.
    truth = float(sign)
    ulp = float(np.finfo(dtype).eps)
    bound = sign * (1 - ulp / 2)
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    check.observe(bound, bound, truth)
    assert check.worst_ulps == 0.5
    with pytest.raises(pytest.xfail.Exception):
        check.finish()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("kind", ["zero", "subnormal", "min_normal", "max_finite"])
def test_ulp_extremes(dtype, sign, kind):
    info = np.finfo(dtype)
    tiny_ulp = float(np.nextafter(dtype(0), dtype(1)))
    if kind == "max_finite":
        truth = sign * float(info.max)
        ulp = float(np.ldexp(1.0, info.maxexp - info.nmant - 1))
        bound = truth - sign * 4 * ulp
    else:
        truth = sign * {"zero": 0.0, "subnormal": tiny_ulp, "min_normal": float(info.tiny)}[kind]
        bound = truth + sign * 4 * tiny_ulp
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    check.observe(bound, bound, truth)
    assert check.worst_ulps == 4
    with pytest.raises(pytest.xfail.Exception):
        check.finish()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("miss", ["0", "0.25", "4", "4.000000000000000001"])
def test_high_precision_reference_preserves_classification(dtype, side, miss):
    with mp.workdps(80):
        distance = mp.mpf(miss)
        truth = mp.mpf(1.5) + side * distance * mp.mpf(float(np.finfo(dtype).eps))
        check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
        if distance > 4:
            with pytest.raises(AssertionError, match="containment miss"):
                check.observe(1.5, 1.5, truth)
        else:
            check.observe([1.5], [1.5], [truth])
            assert mp.almosteq(check.worst_ulps, distance)
            if distance:
                with pytest.raises(pytest.xfail.Exception):
                    check.finish()
            else:
                check.finish()


@pytest.mark.parametrize(
    "lower,upper,truth",
    [
        (np.nan, 1.0, 0.0),
        (0.0, np.nan, 0.0),
        (0.0, 1.0, np.nan),
        (-np.inf, 1.0, 0.0),
        (0.0, np.inf, 0.0),
        (0.0, 1.0, np.inf),
        (2.0, 1.0, 1.5),
        ([], [], []),
        ([0.0], [1.0], [0.0, 1.0]),
    ],
)
def test_invalid_bounds_are_not_xfailed(lower, upper, truth):
    check = ContainmentCheck(dtype=np.float64, ulp_tolerance=4)
    check.observe(1.5 + np.finfo(np.float64).eps, 2.0, 1.5)
    with pytest.raises(AssertionError):
        check.observe(lower, upper, truth)


@pytest.mark.parametrize("ulp_tolerance", [0, -1, np.nan, np.inf])
def test_invalid_tolerance_rejected(ulp_tolerance):
    with pytest.raises(ValueError, match="finite and positive"):
        ContainmentCheck(dtype=np.float64, ulp_tolerance=ulp_tolerance)
