"""Root formulas, envelope semantics, domain masks and scalar bound equations."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.polynomial_roots import (
    RootResult,
    RootStatus,
    bracketed_root,
    envelope_roots,
    first_root,
    real_roots,
    solve_3rd_order_bound,
)
from jnp_bounds.types import Interval, MidpointRadius, MixedIntervalPolynomial

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_bracketed_root_resolves_adjacent_offsets_in_both_signs(dtype):
    lo = jnp.asarray([-1e25, 0, -2, 0], dtype)
    hi = jnp.asarray([0, 1e25, 0, 0.5], dtype)
    target = jnp.asarray([-2, 2, 0, 2], dtype)

    def solve(lo, hi):
        return bracketed_root(lambda x: jnp.where(target == 0, x, x * jnp.abs(x) - target), lo, hi)

    left, right, valid = jax.jit(solve)(lo, hi)
    np.testing.assert_array_equal(valid, [True, True, True, False])
    expected = np.asarray([-np.sqrt(2), np.sqrt(2), 0])
    assert np.all(np.asarray(left[:3], np.float64) <= expected)
    assert np.all(np.asarray(right[:3], np.float64) >= expected)
    assert np.all(right[:3] <= jnp.nextafter(left[:3], jnp.inf))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize(
    "coefficients,expected",
    [
        ([1.0], []),
        ([2.0, -1.0], [2.0]),
        ([-1.0, 0.0, 1.0], [-1.0, 1.0]),
        ([0.0, 0.0, 1.0], [0.0]),
        ([1.0, -2.0, 1.0], [1.0]),
        ([-6.0, 11.0, -6.0, 1.0], [1.0, 2.0, 3.0]),
        ([2.0, -3.0, 0.0, 1.0], [-2.0, 1.0]),
        ([0.0, 0.0, 0.0, 1.0], [0.0]),
        ([-8.0, 12.0, -6.0, 1.0], [2.0]),
        ([0.0, -2.0, 1.0, 1.0], [-2.0, 0.0, 1.0]),
        ([-1.0, 0.0, 0.0, 1.0], [1.0]),
        ([-1.0, 0.0, 1.0, -1e-5], [-0.999995, 1.000005, 1e5]),
        ([1.0, 0.0, 1.0, 0.0], []),
        ([1.0, 0.0, 1.0, 1.0], [-1.465571231876768]),
        ([-1.0, 0.0, 1e-20], [-1e10, 1e10]),
    ],
)
def test_real_roots_against_known_roots(dtype, coefficients, expected):
    result = jax.jit(real_roots)(jnp.asarray(coefficients, dtype))
    actual = np.asarray(result.roots)[np.asarray(result.valid)]
    assert result.status == RootStatus.OK
    for root in expected:
        assert np.any(np.isclose(actual, root, rtol=3e-6, atol=3e-6))
    for root in actual:
        assert np.any(np.isclose(expected, root, rtol=3e-6, atol=3e-6))


def test_root_status_and_domain():
    assert real_roots(jnp.zeros(4)).status == RootStatus.IDENTICALLY_ZERO
    assert real_roots(jnp.array([jnp.nan, 1.0])).status == RootStatus.INVALID_INPUT
    assert real_roots(jnp.array([1.0, 1.0]), domain=(2.0, 1.0)).status == RootStatus.INVALID_INPUT
    hit, root = first_root(
        real_roots(jnp.array([0.0, -1.0, 1.0]), domain=(0.0, 2.0), lower_open=True)
    )
    assert hit and root == 1
    hit, root = first_root(real_roots(jnp.array([-1.0, 0.0, 1.0]), domain=(0.0, 0.5)))
    assert not hit and root == -jnp.inf
    assert (
        real_roots(jnp.array([1.0, 0.0, 0.0, 1e-30], jnp.float32)).status
        == RootStatus.NUMERICAL_FAILURE
    )
    with pytest.raises(ValueError):
        real_roots(jnp.ones(5))
    with pytest.raises(TypeError):
        real_roots(jnp.ones(2, jnp.int32))


@pytest.mark.parametrize("implementation", ["jax", pytest.param("warp", marks=pytest.mark.warp)])
@pytest.mark.parametrize("dtype,exponent", [(jnp.float32, 80), (jnp.float64, 600)])
def test_root_normalization_underflow(dtype, exponent, implementation):
    from jnp_bounds.polynomial_roots import ray_envelope_roots

    # Positive constant: no real roots. Negative constant: roots ±2**-exponent.
    # Neither polynomial has a root at zero. The third column scales into the
    # subnormal range with an inexact mantissa; the last is an ordinary control.
    large, small = 2.0**exponent, 2.0**-exponent
    tiny = np.finfo(dtype).tiny
    partial = np.nextafter(tiny * large, 0, dtype=np.dtype(dtype))
    coeffs = jnp.asarray([[small, -small, partial, -1], [0] * 4, [large, large, large, 1]], dtype)
    if implementation == "jax":
        result = jax.jit(real_roots)(coeffs)
    else:
        poly = MixedIntervalPolynomial(coeffs[:2], Interval(coeffs[2:], coeffs[2:]), dim=1)
        result = jax.jit(
            lambda p: ray_envelope_roots(
                p, jnp.ones(1, dtype), side=1, lower_open=False, implementation="warp"
            )
        )(poly)
    np.testing.assert_array_equal(result.status[:3], RootStatus.NUMERICAL_FAILURE)
    assert not np.any(result.valid[:, :3])
    assert np.all(np.isnan(result.roots[:, :3]))
    assert result.status[3] == RootStatus.OK
    assert 1 in np.asarray(result.roots[:, 3])


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("representation", [Interval, MidpointRadius])
def test_cubic_deflation_recovers_small_roots(dtype, representation):
    from decimal import Decimal, localcontext

    # References solve the polynomial with the actual stored coefficients,
    # using 80-digit arithmetic, not the unrounded decimal input coefficients.
    leading = [1e-4, 1e-5, 1e-6] if dtype == jnp.float32 else [1e-7, 1e-9, 1e-10]
    c = jnp.array([[-1.0] * 3, [0.0] * 3, [1.0] * 3, leading], dtype)
    expected = []
    with localcontext() as context:
        context.prec = 80
        for stored in np.asarray(c).T:
            d, e, b, a = (Decimal(float(v)) for v in stored)
            roots = []
            for x in [-b / a, Decimal(-1), Decimal(1)]:
                for _ in range(20):
                    x -= (((a * x + b) * x + e) * x + d) / ((3 * a * x + 2 * b) * x + e)
                roots.append(float(x))
            expected.append(sorted(roots))
    expected = np.asarray(expected, dtype=np.dtype(dtype)).T

    result = jax.jit(real_roots)(c)
    assert np.all(result.status == RootStatus.OK) and np.all(result.valid)
    np.testing.assert_array_max_ulp(np.asarray(result.roots), expected, maxulp=4)
    scalar = jax.jit(real_roots)(c[:, 1])
    np.testing.assert_array_max_ulp(np.asarray(scalar.roots), expected[:, 1], maxulp=4)
    # Cubic deflation must not contaminate lower-degree or zero-root lanes.
    mixed = jnp.column_stack(
        [
            c[:, 1],
            jnp.array([0.0, 0.0, 0.0, 1.0], dtype),
            jnp.array([-1.0, 0.0, 1.0, 0.0], dtype),
            jnp.array([2.0, -1.0, 0.0, 0.0], dtype),
        ]
    )
    result = jax.jit(real_roots)(mixed)
    assert np.all(result.status == RootStatus.OK)
    np.testing.assert_array_max_ulp(np.asarray(result.roots[:, 0]), expected[:, 1], maxulp=4)
    np.testing.assert_array_equal(np.asarray(result.roots[:, 1]), 0.0)
    np.testing.assert_array_equal(np.asarray(result.roots[:2, 2]), [-1.0, 1.0])
    assert result.roots[0, 3] == 2
    # Both actual interval envelopes retain a small positive root. The large
    # negative root used for deflation lies outside the requested domain.
    poly = MixedIntervalPolynomial(
        c[:3], ia.from_endpoints(c[3:], 2 * c[3:], like=representation), dim=1
    )
    for side in (-1, 1):
        result = jax.jit(lambda p: envelope_roots(p, side=side, domain=(0.0, 2.0)))(poly)
        assert np.all(result.status == RootStatus.OK)
        assert np.all(np.sum(result.valid, axis=0) == 1)
        hit, root = first_root(result)
        assert np.all(hit)
        if side == -1:
            np.testing.assert_array_max_ulp(np.asarray(root), expected[2], maxulp=4)
        else:
            # The upper envelope has larger cubic coefficients and earlier roots.
            assert np.all(np.asarray(root) <= expected[2])
            np.testing.assert_allclose(root, expected[2], rtol=2 * max(leading), atol=0)


@pytest.mark.parametrize("representation", [Interval, MidpointRadius])
def test_envelope_roots_and_batching(representation):
    # Each column has -1+[1,4]*t^2; lower root=1, upper root=1/2.
    interval = ia.from_endpoints(jnp.ones((1, 2)), jnp.full((1, 2), 4.0), like=representation)
    poly = MixedIntervalPolynomial(jnp.array([[-1.0, -1.0], [0.0, 0.0]]), interval, dim=1)
    result = jax.jit(lambda p: envelope_roots(p, side=jnp.array([-1, 1])))(poly)
    np.testing.assert_allclose(first_root(result)[1], [1.0, 0.5])
    assert np.all(envelope_roots(poly, side=0).status == RootStatus.INVALID_INPUT)
    assert np.all(
        envelope_roots(poly, side=1, domain=(-1.0, 1.0)).status == RootStatus.INVALID_INPUT
    )
    mapped = jax.vmap(real_roots, in_axes=1, out_axes=RootResult(1, 1, 0))(
        jnp.array([[-1.0, -4.0], [0.0, 0.0], [1.0, 1.0]])
    )
    np.testing.assert_allclose(mapped.roots[:2], [[-1.0, -2.0], [1.0, 2.0]])


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("implementation", ["jax", pytest.param("warp", marks=pytest.mark.warp)])
def test_nonnegative_bound_equation(dtype, implementation):
    k = jnp.array(
        [[1.0, 2.0, 0.0, 1.0], [1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
        dtype,
    )
    solve = lambda *args, **kw: solve_3rd_order_bound(*args, implementation=implementation, **kw)
    r = jax.jit(lambda *args: solve(*args, steps=8))(*k)
    assert np.isfinite(r[0]) and np.isinf(r[1]) and r[2] == 0 and np.isinf(r[3])
    value = r[0] * (k[1, 0] + r[0] * (k[2, 0] + r[0] * k[3, 0]))
    assert abs(float(value) - 1) <= 4 * np.finfo(np.dtype(dtype)).eps
    assert jnp.isnan(solve(jnp.array(-1.0, dtype), *jnp.ones(3, dtype)))
    large = jnp.asarray(np.finfo(dtype).max / 2, dtype)
    assert solve(jnp.asarray(0, dtype), large, large, large) == 0
    mixed = (jnp.asarray(1, dtype), jnp.asarray(1, jnp.float64), 1, 1)
    actual = jax.jit(solve)(*mixed)
    expected = jax.jit(solve_3rd_order_bound)(*mixed)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_max_ulp(np.asarray(actual), np.asarray(expected), maxulp=4)
    for invalid in (dtype(-1), dtype(jnp.nan), dtype(jnp.inf)):
        for i in range(4):
            args = [jnp.asarray(1, dtype)] * 4
            args[i] = invalid
            assert jnp.isnan(jax.jit(solve)(*args))
    with pytest.raises(ValueError, match="nonnegative"):
        solve(*jnp.ones(4, dtype), steps=-1)


@pytest.mark.parametrize("implementation", ["jax", pytest.param("warp", marks=pytest.mark.warp)])
@pytest.mark.parametrize("dtype,exponent", [(jnp.float32, 90), (jnp.float64, 900)])
def test_nonnegative_bound_extreme_exponents(dtype, exponent, implementation):
    large, small = 2.0**exponent, 2.0**-exponent
    high = 2.0 ** (np.finfo(dtype).maxexp - 2)
    # Exact dyadic roots. Both directions of the monomial ratio exceed the
    # normal exponent range. The last column overflows unscaled Newton at its start.
    coefficients = jnp.asarray(
        [
            [large, small, large, small, 3 * high],
            [0, 0, 0, 0, high],
            [0, 0, small, large, high],
            [small, large, 0, 0, high],
        ],
        dtype,
    )
    expected = np.asarray(
        [2.0 ** (2 * exponent // 3), 2.0 ** (-2 * exponent // 3), large, small, 1], dtype
    )
    actual = jax.jit(lambda k: solve_3rd_order_bound(*k, implementation=implementation))(
        coefficients
    )
    np.testing.assert_array_max_ulp(np.asarray(actual), expected, maxulp=4)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("implementation", ["jax", pytest.param("warp", marks=pytest.mark.warp)])
def test_nonnegative_bound_high_precision(dtype, implementation):
    import mpmath as mp

    rng = np.random.default_rng(391)
    coefficients = np.exp2(rng.uniform(-4, 4, (4, 48))).astype(dtype)
    coefficients[1:, :3] = np.eye(3, dtype=np.dtype(dtype))
    # All-one coefficients retain 1.52e-8 relative error after four iterations;
    # the default budget must converge at float64 precision as well as float32.
    coefficients[:, 3] = 1
    expected = []
    # Independent monotone bisection in 90-digit arithmetic on stored floats.
    with mp.workdps(90):
        for column in coefficients.T:
            k0, k1, k2, k3 = (mp.mpf(float(x)) for x in column)
            lo = mp.mpf(0)
            hi = min(
                (k0 / k) ** (mp.mpf(1) / degree) for degree, k in enumerate((k1, k2, k3), 1) if k
            )
            for _ in range(320):
                mid = (lo + hi) / 2
                if mid * (k1 + mid * (k2 + mid * k3)) < k0:
                    lo = mid
                else:
                    hi = mid
            expected.append(float((lo + hi) / 2))
    expected = np.asarray(expected, dtype)
    solve = lambda k, **kw: solve_3rd_order_bound(*k, implementation=implementation, **kw)
    accurate = np.asarray(jax.jit(solve)(jnp.asarray(coefficients)))
    np.testing.assert_array_max_ulp(accurate, expected, maxulp=4)
    for budget in (0, 4):
        lower = np.asarray(jax.jit(lambda k: solve(k, steps=budget))(jnp.asarray(coefficients)))
        assert np.all(lower > 0)
        assert np.all(lower <= expected + 4 * np.spacing(expected))
    mapped = jax.jit(jax.vmap(solve))(jnp.asarray([coefficients, 2 * coefficients]))
    np.testing.assert_array_max_ulp(
        np.asarray(mapped), np.broadcast_to(expected, (2, len(expected))), maxulp=4
    )
    shared = jax.jit(lambda c, k: solve_3rd_order_bound(c, k, k, k, implementation=implementation))(
        jnp.asarray(coefficients[0]), jnp.asarray(1, dtype)
    )
    reference = jax.jit(lambda c: solve_3rd_order_bound(c, 1, 1, 1))(jnp.asarray(coefficients[0]))
    np.testing.assert_array_max_ulp(np.asarray(shared), np.asarray(reference), maxulp=4)


def test_quadratic_distance_secular_equation():
    from jnp_bounds.polynomial_roots import quadratic_distance_root

    # Constant 1, gradient norm 2 and zero quadratic/error terms: radius 1/2.
    r = jax.jit(quadratic_distance_root)(
        jnp.array(1.0), jnp.array([2.0, 0.0, 0.0]), jnp.zeros(3), jnp.array(0.0)
    )
    np.testing.assert_allclose(r, 0.5, rtol=1e-6)
    assert jnp.isinf(
        quadratic_distance_root(jnp.array(1.0), jnp.zeros(3), jnp.zeros(3), jnp.array(0.0))
    )


def _quadratic_distance_reference(constant, gradient, eigenvalues, error):
    """90-digit distance for the exact stored coefficients; bisection, not Newton."""
    import mpmath as mp

    with mp.workdps(90):
        c, error = mp.mpf(float(constant)), mp.mpf(float(error))
        v = [mp.mpf(float(x)) for x in gradient]
        a = [mp.mpf(float(x)) - error for x in eigenvalues]
        if c == 0:
            return 0.0
        lower = max(mp.mpf(0), -min(a))

        def point(mu):
            return [g / (2 * (h + mu)) if h + mu else mp.mpf(0) for g, h in zip(v, a)]

        def value(mu):
            return c - sum((h + 2 * mu) * x**2 for h, x in zip(a, point(mu)))

        singular = any(g and h + lower == 0 for g, h in zip(v, a))
        f0 = value(lower)
        if not singular and f0 >= 0:
            r2 = sum(x**2 for x in point(lower))
            if lower:
                return float(mp.sqrt(r2 + f0 / lower))
            return float(mp.sqrt(r2)) if f0 == 0 else np.inf
        upper = max(mp.mpf(1), lower + 1)
        while value(upper) < 0:
            upper *= 2
        for _ in range(320):
            mid = (lower + upper) / 2
            if value(mid) < 0:
                lower = mid
            else:
                upper = mid
        return float(mp.sqrt(sum(x**2 for x in point(upper))))


@pytest.mark.parametrize("implementation", ["jax", pytest.param("warp", marks=pytest.mark.warp)])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_quadratic_distance_branches(dtype, implementation):
    from jnp_bounds.polynomial_roots import quadratic_distance_root

    # Nearest vs farther root, the negative pole, tangent/no surface, singular
    # curvature without gradient in its eigenspace, zero gradient and error shift.
    cases = [(1, [2, 0, 0], [x, x, x], 0) for x in [-100, -1, 0, 0.5, 0.9, 1, 2]] + [
        (1, [0, 1, 0], [-2, 1, 4], 0),
        (1, [0, 0, 0], [-2, 1, 4], 0),
        (1, [0, 0, 0], [0, 1, 4], 0),
        (0.5, [0, 2, 0], [0, 2, 3], 0),
        (1, [0, 2, 0], [0, 2, 3], 0),
        (1, [2, 0, 0], [1, 2, 3], 0),
        (1, [2, 0.25, -0.5], [0.5, -1, 3], 0.25),
        (0, [0, 0, 0], [1, 1, 1], 0),
        (1, [1e-20, 0, 0], [-1, -1, -1], 0),
    ]
    c, v, lam, error = (np.asarray(x, dtype=np.dtype(dtype)) for x in zip(*cases))
    expected = np.asarray(
        [_quadratic_distance_reference(*args) for args in zip(c, v, lam, error)], dtype=dtype
    )
    solve = jax.jit(
        lambda c, v, lam, e: quadratic_distance_root(c, v, lam, e, implementation=implementation)
    )
    actual = np.asarray(
        solve(jnp.asarray(c), jnp.asarray(v.T), jnp.asarray(lam.T), jnp.asarray(error))
    )
    np.testing.assert_array_equal(np.isinf(actual), np.isinf(expected))
    finite = np.isfinite(expected)
    np.testing.assert_array_max_ulp(actual[finite], expected[finite], maxulp=4)
    # Scalar queries nested under vmap use the same implementation and layout.
    mapped = jax.jit(
        jax.vmap(
            lambda c, v, l, e: quadratic_distance_root(c, v, l, e, implementation=implementation)
        )
    )(jnp.asarray(c), jnp.asarray(v), jnp.asarray(lam), jnp.asarray(error))
    np.testing.assert_array_max_ulp(np.asarray(mapped)[finite], expected[finite], maxulp=4)


@pytest.mark.parametrize("implementation", ["jax", pytest.param("warp", marks=pytest.mark.warp)])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_quadratic_distance_against_high_precision(dtype, implementation, dim):
    from jnp_bounds.polynomial_roots import quadratic_distance_root

    rng = np.random.default_rng(193 + dim)
    c = np.exp2(rng.uniform(-4, 4, 48)).astype(dtype)
    v = rng.uniform(-2, 2, (dim, len(c))).astype(dtype)
    lam = rng.uniform(-4, 4, (dim, len(c))).astype(dtype)
    error = rng.uniform(0, 0.5, len(c)).astype(dtype)
    expected = np.asarray(
        [_quadratic_distance_reference(*args) for args in zip(c, v.T, lam.T, error)], dtype=dtype
    )
    actual = np.asarray(
        jax.jit(
            lambda c, v, lam, e: quadratic_distance_root(
                c, v, lam, e, implementation=implementation
            )
        )(jnp.asarray(c), jnp.asarray(v), jnp.asarray(lam), jnp.asarray(error))
    )
    np.testing.assert_array_equal(np.isinf(actual), np.isinf(expected))
    finite = np.isfinite(expected)
    np.testing.assert_array_max_ulp(actual[finite], expected[finite], maxulp=4)


@pytest.mark.parametrize("implementation", ["jax", pytest.param("warp", marks=pytest.mark.warp)])
def test_quadratic_distance_invalid_and_budget(implementation):
    from jnp_bounds.polynomial_roots import quadratic_distance_root

    solve = lambda c, v, lam, e, **kw: quadratic_distance_root(
        c, v, lam, e, implementation=implementation, **kw
    )
    v, lam = jnp.asarray([2.0, 0, 0]), jnp.full(3, 0.9)
    reference = _quadratic_distance_reference(1, v, lam, 0)
    # A small budget must return a useful lower distance, never the farther root.
    radii = [float(jax.jit(lambda: solve(1, v, lam, 0, steps=n))()) for n in [0, 2, 6, 24]]
    assert all(0 < x <= reference + 4 * np.spacing(reference) for x in radii)
    assert np.all(np.diff(radii) >= -4 * np.spacing(reference))
    for c, g, l, e in [
        (-1, v, lam, 0),
        (1, v, lam, -1),
        (1, v.at[0].set(jnp.nan), lam, 0),
        (1, v, lam.at[0].set(jnp.inf), 0),
    ]:
        assert jnp.isnan(jax.jit(solve)(c, g, l, e))
    with pytest.raises(ValueError, match="nonnegative"):
        solve(1, v, lam, 0, steps=-1)


@pytest.mark.parametrize("implementation", ["jax", pytest.param("warp", marks=pytest.mark.warp)])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_quadratic_distance_shared_inputs_and_scaling(dtype, implementation):
    from jnp_bounds.polynomial_roots import quadratic_distance_root

    # Multiplying the entire stored quadratic by an exact power of two leaves
    # its zero set unchanged, across a broad range of coefficient magnitudes.
    scales = jnp.exp2(jnp.asarray([-100, -30, 0, 30, 100], dtype))
    v = jnp.asarray([2, 0.25, -0.5], dtype)
    lam = jnp.asarray([0.5, -1, 3], dtype)
    expected = np.asarray(_quadratic_distance_reference(1, v, lam, 0.25), dtype=dtype)
    actual = jax.jit(
        lambda s: quadratic_distance_root(
            s, v[:, None] * s, lam[:, None] * s, s * dtype(0.25), implementation=implementation
        )
    )(scales)
    np.testing.assert_array_max_ulp(np.asarray(actual), np.full(5, expected, dtype=dtype), maxulp=4)
    shared = jax.jit(
        lambda l: quadratic_distance_root(1, v, l, 0.25, implementation=implementation)
    )(jnp.broadcast_to(lam[:, None], (3, 5)))
    np.testing.assert_array_max_ulp(np.asarray(shared), np.full(5, expected, dtype=dtype), maxulp=4)


@pytest.mark.warp
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("representation", [Interval, MidpointRadius])
@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_warp_ray_roots(dtype, representation, degree, dim):
    from jnp_bounds.polynomial_roots import ray_envelope_roots
    from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_exponents_cache

    if jax.default_backend() != "gpu":
        pytest.skip("Warp FFI requires CUDA")
    exponents = np.asarray(dim_degree_to_exponents_cache.static[dim, degree][0])
    fixed = int(np.sum(exponents.sum(axis=1) < degree))
    # Mixed signs and nontrivial cross terms, independent coefficient columns.
    coefficients = np.arange(len(exponents) * 3).reshape(-1, 3) / 32 + 0.25
    coefficients[0] = [-1, -2, -3]
    lower = jnp.asarray(coefficients[fixed:], dtype)
    poly = MixedIntervalPolynomial(
        jnp.asarray(coefficients[:fixed], dtype),
        ia.from_endpoints(lower, lower + dtype(0.125), like=representation),
        dim=dim,
    )
    directions = jnp.asarray([[1, -0.5, 0.25], [-0.25, 1, 0], [0.5, 0.25, 1]][:dim], dtype)
    sides = jnp.asarray([1, -1, 1])

    def query(p, direction, side, implementation):
        return ray_envelope_roots(
            p, direction, side=side, domain=(0.0, 20.0), implementation=implementation
        )

    actual = jax.jit(lambda p, d, s: query(p, d, s, "warp"))(poly, directions, sides)
    reference = jax.jit(lambda p, d, s: query(p, d, s, "jax"))(poly, directions, sides)
    np.testing.assert_array_equal(actual.status, reference.status)
    np.testing.assert_array_equal(actual.valid, reference.valid)
    np.testing.assert_allclose(
        actual.roots, reference.roots, rtol=16 * np.finfo(dtype).eps, atol=0, equal_nan=True
    )
    # Exercise the FFI's outer vmap layout, including a direction shared across columns.
    mapped = jax.jit(jax.vmap(lambda d: query(poly, d, sides, "warp")))(directions.T)
    expected = jax.jit(jax.vmap(lambda d: query(poly, d, sides, "jax")))(directions.T)
    np.testing.assert_array_equal(mapped.valid, expected.valid)
    np.testing.assert_allclose(
        mapped.roots, expected.roots, rtol=32 * np.finfo(dtype).eps, atol=0, equal_nan=True
    )


@pytest.mark.warp
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("all_fixed", [False, True])
@pytest.mark.parametrize("degree", [2, 3])
def test_warp_ray_root_statuses(dtype, all_fixed, degree):
    from jnp_bounds.polynomial_roots import ray_envelope_roots

    if jax.default_backend() != "gpu":
        pytest.skip("Warp FFI requires CUDA")
    # Repeated root, linear degeneration, zero/constant, invalid inputs, and no real roots.
    coefficients = jnp.asarray(
        [[1, -2, 0, 1, jnp.nan, 1, 0, -1], [-2, 1, 0, 0, 1, 0, -1, 0], [1, 0, 0, 0, 1, 1, 1, 1]],
        dtype,
    )
    if degree == 3:
        coefficients = jnp.asarray(
            [
                [-6, 2, 0, -8, 0, -1, 1, 1, -1, 0, 1, jnp.nan, -1],
                [11, -3, 0, 12, -2, 0, 0, -2, 0, 0, 0, 1, 0],
                [-6, 0, 0, -6, 1, 0, 0, 1, 1, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1e-30],
            ],
            dtype,
        )
    split = degree + 1 if all_fixed else degree
    poly = MixedIntervalPolynomial(
        coefficients[:split], Interval(coefficients[split:], coefficients[split:]), dim=1
    )
    from jnp_bounds.warp_kernels.api import ray_envelope_roots as warp_ray_roots

    with pytest.raises(ValueError, match="dimensions must match"):
        warp_ray_roots(
            poly, jnp.ones(2, dtype), side=1, domain=(0.0, 2.0), lower_open=False, level=0.0
        )
    for lower_open in (False, True):
        for side, domain in [
            (1, (0.0, 2.0)),
            (-1, (0.0, 0.5)),
            (0, (0.0, 2.0)),
            (1, (-1.0, 2.0)),
            (1, (2.0, 1.0)),
        ]:
            call = lambda implementation: jax.jit(
                lambda p: ray_envelope_roots(
                    p,
                    jnp.ones(1, dtype),
                    side=side,
                    domain=domain,
                    lower_open=lower_open,
                    implementation=implementation,
                )
            )(poly)
            actual, expected = call("warp"), call("jax")
            np.testing.assert_array_equal(actual.status, expected.status)
            np.testing.assert_array_equal(actual.valid, expected.valid)
            np.testing.assert_allclose(
                actual.roots, expected.roots, rtol=8 * np.finfo(dtype).eps, atol=0, equal_nan=True
            )


@pytest.mark.warp
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("representation", [Interval, MidpointRadius])
def test_warp_cubic_deflation_and_known_roots(dtype, representation):
    from decimal import Decimal, localcontext

    from jnp_bounds.polynomial_roots import ray_envelope_roots

    leading = [1e-4, 1e-5, 1e-6] if dtype == jnp.float32 else [1e-7, 1e-9, 1e-10]
    c = jnp.asarray([[-1.0] * 3, [0.0] * 3, [1.0] * 3, leading], dtype)
    expected = []
    # Exact arithmetic on the stored coefficients, using 80-digit Decimal Newton
    # from a known simple positive root; the GPU solver deflates a distant root.
    with localcontext() as context:
        context.prec = 80
        for d, e, b, a in np.asarray(c).T:
            d, e, b, a = (Decimal(float(v)) for v in (d, e, b, a))
            x = Decimal(1)
            for _ in range(20):
                x -= (((a * x + b) * x + e) * x + d) / ((3 * a * x + 2 * b) * x + e)
            expected.append(float(x))
    poly = MixedIntervalPolynomial(
        c[:3], ia.from_endpoints(c[3:], c[3:], like=representation), dim=1
    )
    result = jax.jit(
        lambda p: ray_envelope_roots(
            p, jnp.ones(1, dtype), side=1, domain=(0.0, 2.0), implementation="warp"
        )
    )(poly)
    np.testing.assert_array_equal(result.status, RootStatus.OK)
    np.testing.assert_array_equal(np.sum(result.valid, axis=0), 1)
    np.testing.assert_array_max_ulp(
        np.asarray(result.roots[0]), np.asarray(expected, dtype), maxulp=4
    )
    # Three exact, distinct positive roots. Domain endpoints must survive sorting
    # and the open lower endpoint must exclude just its own root.
    known = jnp.asarray([-6, 11, -6, 1], dtype)
    poly = MixedIntervalPolynomial(
        known[:3], ia.from_endpoints(known[3:], known[3:], like=representation), dim=1
    )
    for lower_open in (False, True):
        result = jax.jit(
            lambda p: ray_envelope_roots(
                p,
                jnp.ones(1, dtype),
                side=1,
                domain=(1.0, 3.0),
                lower_open=lower_open,
                implementation="warp",
            )
        )(poly)
        expected = np.asarray([2, 3] if lower_open else [1, 2, 3], dtype)
        np.testing.assert_array_equal(result.status, RootStatus.OK)
        np.testing.assert_array_max_ulp(
            np.asarray(result.roots)[np.asarray(result.valid)], expected, maxulp=4
        )


@pytest.mark.warp
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("degree", [2, 3])
def test_warp_ray_roots_fixed_polynomial(dtype, degree):
    from jnp_bounds.polynomial_roots import ray_envelope_roots

    if jax.default_backend() != "gpu":
        pytest.skip("Warp FFI requires CUDA")
    coefficients = jnp.asarray([-1.0, 0.2, -0.4, 0.3, 0.5, -0.2, 0.7, 0.1, -0.1, 0.9], dtype)
    if degree == 3:
        coefficients = jnp.concatenate(
            [
                coefficients,
                jnp.asarray([0.1, -0.2, 0.4, 0.3, -0.5, 0.2, 0.7, 0.1, -0.3, 0.8], dtype),
            ]
        )
    poly = MixedIntervalPolynomial(
        coefficients, Interval(jnp.empty(0, dtype), jnp.empty(0, dtype)), dim=3
    )

    def solve(implementation):
        return jax.jit(
            lambda p: ray_envelope_roots(
                p,
                jnp.asarray([0.7, -0.3, 0.2], dtype),
                side=1,
                level=0.125,
                implementation=implementation,
            )
        )(poly)

    actual, expected = solve("warp"), solve("jax")
    np.testing.assert_array_equal(actual.status, expected.status)
    np.testing.assert_array_equal(actual.valid, expected.valid)
    np.testing.assert_allclose(
        actual.roots, expected.roots, rtol=8 * np.finfo(dtype).eps, atol=0, equal_nan=True
    )


@pytest.mark.warp
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("representation", [Interval, MidpointRadius])
def test_warp_root_builders_with_strided_arrays(dtype, representation):
    import warp as wp

    from jnp_bounds.polynomial_roots import quadratic_distance_root, ray_envelope_roots
    from jnp_bounds.warp_kernels import (
        build_cubic_bound_kernel,
        build_quadratic_distance_kernel,
        build_ray_roots_kernel,
    )
    from jnp_bounds.warp_kernels.common.io.intervals import interval_codec

    batch, wd = 4, wp.dtype_from_jax(dtype)

    def strided(value):
        return wp.array(
            np.ascontiguousarray(np.asarray(value).T), dtype=wd, device="cuda:0"
        ).transpose()

    def output(rows, kind=wd):
        # Transpose padded columns so even a one-row result has a column stride.
        return wp.empty((batch, rows + 1), dtype=kind, device="cuda:0").transpose()[:rows]

    coefficients = jnp.asarray([[1, 2, 3, 4], [1, 0, 2, 1], [1, 1, 0, 1], [1, 0, 1, 2]], dtype)
    radius = output(1)
    kernel = build_cubic_bound_kernel(wd, batch, 6, return_jax_ffi_flag=False)
    wp.launch(kernel, batch, inputs=[strided(coefficients)], outputs=[radius], device="cuda:0")
    expected = jax.jit(lambda k: solve_3rd_order_bound(*k, implementation="warp"))(coefficients)
    np.testing.assert_array_equal(radius.numpy()[0], expected)

    gradient = jnp.asarray([[2, 0.1, 0, 2], [0.25, 1, 0, 0], [-0.5, 0, 0, 0]], dtype)
    eigenvalues = jnp.asarray([[0.5, -2, 1, 0.9], [-1, 1, 1, 0.9], [3, 4, 1, 0.9]], dtype)
    parameters = jnp.asarray([[1, 1, 1, 1], [0, 0, 0, 0]], dtype)
    kernel = build_quadratic_distance_kernel(wd, 3, batch, 24, return_jax_ffi_flag=False)
    wp.launch(
        kernel,
        batch,
        inputs=[strided(x) for x in (gradient, eigenvalues, parameters)],
        outputs=[radius],
        device="cuda:0",
    )
    expected = jax.jit(
        lambda v, l, p: quadratic_distance_root(p[0], v, l, p[1], implementation="warp")
    )(gradient, eigenvalues, parameters)
    np.testing.assert_array_equal(radius.numpy()[0], expected)

    real = jnp.asarray([[-6, 2, -1, 0], [11, -3, 0, 1], [-6, 0, 1, 0]], dtype)
    lower = jnp.asarray([[1, 1, 1e-5, 0]], dtype)
    poly = MixedIntervalPolynomial(
        real, ia.from_endpoints(lower, lower + dtype(0.125), like=representation), dim=1
    )
    codec = interval_codec(representation)
    directions = jnp.ones((1, batch), dtype)
    queries = jnp.asarray([[1, -1, 1, 1], [0, 0, 0, 0], [10, 10, 10, 10], [0, 0, 0, 0]], dtype)
    roots, status = output(3), output(1, wp.int32)
    kernel = build_ray_roots_kernel(
        wd, 1, 3, batch, (3, 1), 1, representation, False, return_jax_ffi_flag=False
    )
    wp.launch(
        kernel,
        batch,
        inputs=[
            strided(x) for x in (real, *codec.components(poly.interval_coeffs), directions, queries)
        ],
        outputs=[roots, status],
        device="cuda:0",
    )
    expected = jax.jit(
        lambda p, d, s: ray_envelope_roots(
            p, d, side=s, domain=(0.0, 10.0), lower_open=False, implementation="warp"
        )
    )(poly, directions, queries[0])
    np.testing.assert_array_equal(roots.numpy(), expected.roots)
    np.testing.assert_array_equal(status.numpy()[0], expected.status)
