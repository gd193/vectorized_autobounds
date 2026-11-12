"""Structural regressions plus explicit ULP classification of subnormal roundoff."""

from fractions import Fraction as F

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
@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize(
    "exponent,expected", [(0, (1, 1)), (2, (0, np.inf)), (3, (-np.inf, 1)), (-1, (-np.inf, np.inf))]
)
def test_power_zero_crossing_overflow(dtype, compiled, static, exponent, expected):
    huge = 1e20 if dtype == jnp.float32 else 1e200
    region = Interval(jnp.asarray([-huge], dtype), jnp.asarray([1.0], dtype))

    def evaluate(a):
        return ia.power(a, exponent if static else jnp.asarray(exponent, jnp.int32))

    out = (jax.jit(evaluate) if compiled else evaluate)(region)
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
@pytest.mark.parametrize("x,factor_lower", [(0.0, 3.0), (2.0, 2.0)])
def test_finite_interval_product_keeps_derivatives(dtype, x, factor_lower):
    # At zero use a point interval, avoiding a kink in the exact upper bound.
    factor = Interval(jnp.asarray([factor_lower], dtype), jnp.asarray([3.0], dtype))

    def upper(x):
        result = ia.multiply(x, factor)
        assert isinstance(result, Interval)
        return result.upper.sum()

    derivative = jax.jit(jax.grad(upper))(jnp.asarray([x], dtype))
    np.testing.assert_array_equal(np.asarray(derivative), [3.0])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_composition_interval_product_without_real_coefficient_error(dtype):
    s = dtype(1 + 2 ** (-13 if dtype == np.float32 else -27))

    def compose(s):
        point = jnp.reshape(s, (1, 1))
        zeros = jnp.zeros_like(point)
        p = MixedIntervalPolynomial(jnp.zeros((2, 1), dtype), Interval(point, point), dim=1)
        q = MixedIntervalPolynomial(jnp.concatenate([zeros, point]), Interval(zeros, zeros), dim=1)
        return ipoly.enclose_in_trust_region(
            ipoly.compose_polynomials(q, p),
            Interval(jnp.asarray([-1.0], dtype), jnp.asarray([1.0], dtype)),
            2,
        )

    result = jax.jit(compose)(jnp.asarray(s))
    truth = F(float(s)) ** 2
    assert (
        F(float(result.interval_coeffs.lower[0, 0]))
        <= truth
        <= F(float(result.interval_coeffs.upper[0, 0]))
    )
    np.testing.assert_array_equal(result.real_coeffs, np.zeros((2, 1)))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("exponent", [2, 3])
def test_reduction_static_power_exact_range(dtype, exponent):
    # Reduce z**(2+n) to I*z**2 on each displacement interval. This isolates
    # reduction from coefficient construction and activation enclosures.
    s = dtype(1 + 2 ** (-13 if dtype == np.float32 else -27))
    real = jnp.zeros((exponent + 3, 1), dtype).at[-1, 0].set(1)
    empty = jnp.empty((0, 1), dtype)
    poly = MixedIntervalPolynomial(real, Interval(empty, empty), dim=1)
    regions = Interval(
        jnp.asarray([[-s], [-s], [0], [s]], dtype), jnp.asarray([[-s], [s], [s], [s]], dtype)
    )
    out = jax.jit(jax.vmap(lambda region: ipoly.enclose_in_trust_region(poly, region, 2)))(regions)
    np.testing.assert_array_equal(out.real_coeffs, np.zeros((4, 2, 1)))
    for i in range(4):
        lo, hi = float(regions.lower[i, 0]), float(regions.upper[i, 0])
        ends = [F(lo) ** exponent, F(hi) ** exponent]
        if exponent % 2 == 0 and lo <= 0 <= hi:
            ends.append(F(0))
        assert F(float(out.interval_coeffs.lower[i, 0, 0])) <= min(ends)
        assert F(float(out.interval_coeffs.upper[i, 0, 0])) >= max(ends)
