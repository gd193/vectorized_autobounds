"""Structural regressions plus explicit ULP classification of subnormal roundoff."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jnp_bounds import autobounds as ab
from jnp_bounds import interval_arithmetic as ia
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.types import Interval, MixedIntervalPolynomial
from tests._containment import ContainmentCheck

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize(
    "exponent,expected", [(0, (1, 1)), (2, (0, np.inf)), (3, (-np.inf, 1)), (-1, (-np.inf, np.inf))]
)
def test_power_zero_crossing_overflow(dtype, compiled, exponent, expected):
    huge = 1e20 if dtype == jnp.float32 else 1e200
    region = Interval(jnp.asarray([-huge], dtype), jnp.asarray([1.0], dtype))
    evaluate = jax.jit(ia.power) if compiled else ia.power
    out = evaluate(region, jnp.asarray(exponent, jnp.int32))
    assert isinstance(out, Interval)
    np.testing.assert_array_equal(np.asarray(out.lower), [expected[0]])
    np.testing.assert_array_equal(np.asarray(out.upper), [expected[1]])


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("swap", [False, True])
def test_zero_times_unbounded_interval(dtype, compiled, mixed, swap):
    zero = jnp.zeros((2,), dtype)
    a = zero if mixed else Interval(zero, zero)
    b = Interval(jnp.asarray([-np.inf, 0], dtype), jnp.asarray([np.inf, np.inf], dtype))
    evaluate = jax.jit(ia.multiply) if compiled else ia.multiply
    out = evaluate(b, a) if swap else evaluate(a, b)
    assert isinstance(out, Interval)
    np.testing.assert_array_equal(np.asarray(out.lower), [0, 0])
    np.testing.assert_array_equal(np.asarray(out.upper), [0, 0])


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_multiply_preserves_nan_and_plain_array_semantics(dtype):
    zero = jnp.asarray([0.0], dtype)
    infinity = jnp.asarray([np.inf], dtype)
    assert np.isnan(np.asarray(ia.multiply(zero, infinity))).all()
    bad = Interval(jnp.asarray([np.nan], dtype), infinity)
    out = ia.multiply(zero, bad)
    assert isinstance(out, Interval)
    assert np.isnan(np.asarray(out.lower)).all()
    assert np.isnan(np.asarray(out.upper)).all()


def _quadratic(dtype, upper):
    return MixedIntervalPolynomial.create(
        real_coeffs=jnp.zeros((2, 1), dtype),
        interval_coeffs=Interval(jnp.zeros((1, 1), dtype), jnp.full((1, 1), upper, dtype)),
        dim=1,
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("upper", [0.0, 1.0])
def test_public_point_evaluation_zero_coefficient_with_overflow(dtype, compiled, upper):
    huge = 1e20 if dtype == jnp.float32 else 1e200
    bounds = ab.TaylorBounds(jnp.zeros((1,), dtype), _quadratic(dtype, upper))

    # Pass the bound object as a pytree argument, exercising the actual public call.
    def evaluate(bound, x):
        return bound(x)

    evaluate_fn = jax.jit(evaluate) if compiled else evaluate
    out = evaluate_fn(bounds, jnp.asarray([huge], dtype))
    assert isinstance(out, Interval)
    np.testing.assert_array_equal(np.asarray(out.lower), [0])
    np.testing.assert_array_equal(np.asarray(out.upper), [0 if upper == 0 else np.inf])


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("compiled", [False, True])
def test_interval_polynomial_evaluation_zero_crossing_overflow(dtype, compiled):
    huge = 1e20 if dtype == jnp.float32 else 1e200
    region = Interval(jnp.asarray([-huge], dtype), jnp.asarray([1.0], dtype))
    evaluate = jax.jit(ipoly.eval) if compiled else ipoly.eval
    out = evaluate(_quadratic(dtype, 1.0), region)
    assert isinstance(out, Interval)
    np.testing.assert_array_equal(np.asarray(out.lower), [0])
    np.testing.assert_array_equal(np.asarray(out.upper), [np.inf])


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("ulp_tolerance", [4.0])
def test_public_center_subnormal_constant_containment(dtype, compiled, ulp_tolerance):
    np_dtype = np.float32 if dtype == jnp.float32 else np.float64
    smallest = np.nextafter(np_dtype(0), np_dtype(1))
    poly = MixedIntervalPolynomial.create(
        real_coeffs=jnp.asarray([[smallest], [0]], dtype),
        interval_coeffs=Interval(jnp.zeros((1, 1), dtype), jnp.zeros((1, 1), dtype)),
        dim=1,
    )
    bounds = ab.TaylorBounds(jnp.zeros((1,), dtype), poly)

    def evaluate(bound, x):
        return bound(x)

    evaluate_fn = jax.jit(evaluate) if compiled else evaluate
    out = evaluate_fn(bounds, jnp.zeros((1,), dtype))
    assert isinstance(out, Interval)
    # CPU DAZ/FTZ can lose this one-ULP constant; report it, never silently pass.
    check = ContainmentCheck(dtype=np_dtype, ulp_tolerance=ulp_tolerance)
    check.observe(out.lower, out.upper, np.asarray([smallest]), msg="subnormal center constant")
    check.finish()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("compiled", [False, True])
def test_subnormal_times_unbounded_interval_is_not_zero(dtype, sign, compiled):
    np_dtype = np.float32 if dtype == jnp.float32 else np.float64
    smallest = np.nextafter(np_dtype(0), np_dtype(1))
    a = jnp.asarray([sign * smallest], dtype)
    b = Interval(jnp.asarray([0], dtype), jnp.asarray([np.inf], dtype))
    evaluate = jax.jit(ia.multiply) if compiled else ia.multiply
    out = evaluate(a, b)
    assert isinstance(out, Interval)
    np.testing.assert_array_equal(np.asarray(out.lower), [0 if sign > 0 else -np.inf])
    np.testing.assert_array_equal(np.asarray(out.upper), [np.inf if sign > 0 else 0])


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_finite_interval_product_keeps_derivatives(dtype):
    factor = Interval(jnp.asarray([2.0], dtype), jnp.asarray([3.0], dtype))

    def upper(x):
        result = ia.multiply(x, factor)
        assert isinstance(result, Interval)
        return result.upper.sum()

    derivative = jax.jit(jax.grad(upper))(jnp.asarray([2.0], dtype))
    np.testing.assert_array_equal(np.asarray(derivative), [3.0])
