"""Root formulas, domain masks and scalar bound equations."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jnp_bounds.polynomial_roots import (
    RootStatus,
    real_roots,
)
from jnp_bounds.runtime.roots import quadratic_distance_root, solve_3rd_order_bound

jax.config.update("jax_enable_x64", True)


@pytest.fixture(params=("cpu", pytest.param("cuda", marks=pytest.mark.cuda)))
def root_device(request):
    platform = request.param
    try:
        device = jax.local_devices(backend=platform)[0]
    except IndexError, RuntimeError, ValueError:
        if platform == "cpu":
            raise
        pytest.skip("CUDA device required")
    with jax.default_device(device):
        yield device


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
    result = real_roots(jnp.array([0.0, -1.0, 1.0]), domain=(0.0, 2.0), lower_open=True)
    assert result.valid[0] and result.roots[0] == 1
    assert not real_roots(jnp.array([-1.0, 0.0, 1.0]), domain=(0.0, 0.5)).valid.any()
    assert (
        real_roots(jnp.array([1.0, 0.0, 0.0, 1e-30], jnp.float32)).status
        == RootStatus.NUMERICAL_FAILURE
    )
    with pytest.raises(ValueError):
        real_roots(jnp.ones(5))
    with pytest.raises(TypeError):
        real_roots(jnp.ones(2, jnp.int32))


def _normalization_inputs(dtype, exponent):
    # The first three lanes lose significant bits when normalizing; the last
    # is an ordinary control with roots at ±1.
    large, small = 2.0**exponent, 2.0**-exponent
    partial = np.nextafter(np.finfo(dtype).tiny * large, 0, dtype=np.dtype(dtype))
    return jnp.asarray([[small, -small, partial, -1], [0] * 4, [large, large, large, 1]], dtype)


def _assert_normalization_failure(result):
    np.testing.assert_array_equal(result.status[:3], RootStatus.NUMERICAL_FAILURE)
    assert not np.any(result.valid[:, :3])
    assert np.all(np.isnan(result.roots[:, :3]))
    assert result.status[3] == RootStatus.OK
    assert 1 in np.asarray(result.roots[:, 3])


@pytest.mark.parametrize("dtype,exponent", [(jnp.float32, 80), (jnp.float64, 600)])
def test_root_normalization_underflow(dtype, exponent):
    _assert_normalization_failure(jax.jit(real_roots)(_normalization_inputs(dtype, exponent)))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_cubic_deflation_recovers_small_roots(dtype):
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
    # The deflation root is outside the domain, but the small positive root survives.
    positive = jax.jit(lambda coeffs: real_roots(coeffs, domain=(0.0, 2.0)))(c)
    assert np.all(positive.status == RootStatus.OK)
    assert np.all(np.sum(positive.valid, axis=0) == 1)
    np.testing.assert_array_max_ulp(np.asarray(positive.roots[0]), expected[2], maxulp=4)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_nonnegative_bound_equation(dtype, root_device):
    k = jnp.array(
        [
            [1, 2, 0, 1, 1, -1, 1, 1],
            [1, 0, 3, 0, 2, 1, np.nan, -1],
            [1, 0, 2, 0, 1, 1, 1, 1],
            [1, 0, 1, 0, 1, 1, 1, 1],
        ],
        dtype,
    )
    r = jax.jit(lambda *args: solve_3rd_order_bound(*args, steps=8))(*k)
    assert r.dtype == np.dtype(dtype)
    assert np.isfinite(r[0]) and np.isposinf(r[1]) and r[2] == 0 and np.isposinf(r[3])
    assert np.all(np.isnan(r[5:]))
    radius = float(r[4])
    assert abs(radius * (2 + radius * (1 + radius)) - 1) <= 16 * np.finfo(dtype).eps
    value = r[0] * (k[1, 0] + r[0] * (k[2, 0] + r[0] * k[3, 0]))
    assert abs(float(value) - 1) <= 4 * np.finfo(np.dtype(dtype)).eps
    assert jnp.isnan(solve_3rd_order_bound(jnp.array(-1.0, dtype), *jnp.ones(3, dtype)))
    large = jnp.asarray(np.finfo(dtype).max / 2, dtype)
    assert solve_3rd_order_bound(jnp.asarray(0, dtype), large, large, large) == 0
    mixed = (jnp.asarray(1, dtype), jnp.asarray(1, jnp.float64), 1, 1)
    actual = jax.jit(solve_3rd_order_bound)(*mixed)
    assert actual.dtype == np.dtype(np.float64)
    r64 = float(actual)
    assert abs(r64 * (1 + r64 * (1 + r64)) - 1) <= 4 * np.finfo(np.float64).eps
    for invalid in (dtype(-1), dtype(jnp.nan), dtype(jnp.inf)):
        for i in range(4):
            args = [jnp.asarray(1, dtype)] * 4
            args[i] = invalid
            assert jnp.isnan(jax.jit(solve_3rd_order_bound)(*args))
    with pytest.raises(ValueError, match="nonnegative"):
        solve_3rd_order_bound(*jnp.ones(4, dtype), steps=-1)


@pytest.mark.parametrize("dtype,exponent", [(jnp.float32, 90), (jnp.float64, 900)])
def test_nonnegative_bound_extreme_exponents(dtype, exponent, root_device):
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
    for steps in (6, 8):
        actual = jax.jit(solve_3rd_order_bound, static_argnames="steps")(*coefficients, steps=steps)
        np.testing.assert_array_max_ulp(np.asarray(actual), expected, maxulp=4)


def _cubic_bound_reference(coefficients):
    """Solve the monotone bound equation by bisection on exact stored floats."""
    import mpmath as mp

    expected = []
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
    return np.asarray(expected, coefficients.dtype)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_nonnegative_bound_high_precision(dtype, root_device):
    rng = np.random.default_rng(391)
    coefficients = np.exp2(rng.uniform(-4, 4, (4, 48))).astype(dtype)
    coefficients[1:, :3] = np.eye(3, dtype=np.dtype(dtype))
    # All-one coefficients retain 1.52e-8 relative error after four iterations;
    # the default budget must converge at float64 precision as well as float32.
    coefficients[:, 3] = 1
    expected = _cubic_bound_reference(coefficients)
    solve = lambda k, **kw: solve_3rd_order_bound(*k, **kw)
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
    shared = jax.jit(lambda c, k: solve_3rd_order_bound(c, k, k, k))(
        jnp.asarray(coefficients[0]), jnp.asarray(1, dtype)
    )
    shared_coefficients = np.ones_like(coefficients)
    shared_coefficients[0] = coefficients[0]
    np.testing.assert_array_max_ulp(
        np.asarray(shared), _cubic_bound_reference(shared_coefficients), maxulp=4
    )


def test_quadratic_distance_secular_equation(root_device):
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


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_quadratic_distance_branches(dtype, root_device):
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
    solve = jax.jit(quadratic_distance_root)
    actual = np.asarray(
        solve(jnp.asarray(c), jnp.asarray(v.T), jnp.asarray(lam.T), jnp.asarray(error))
    )
    np.testing.assert_array_equal(np.isinf(actual), np.isinf(expected))
    finite = np.isfinite(expected)
    np.testing.assert_array_max_ulp(actual[finite], expected[finite], maxulp=4)
    # Exercise scalar queries nested under vmap.
    mapped = jax.jit(jax.vmap(quadratic_distance_root))(
        jnp.asarray(c), jnp.asarray(v), jnp.asarray(lam), jnp.asarray(error)
    )
    np.testing.assert_array_max_ulp(np.asarray(mapped)[finite], expected[finite], maxulp=4)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_quadratic_distance_against_high_precision(dtype, root_device, dim):
    rng = np.random.default_rng(193 + dim)
    c = np.exp2(rng.uniform(-4, 4, 48)).astype(dtype)
    v = rng.uniform(-2, 2, (dim, len(c))).astype(dtype)
    lam = rng.uniform(-4, 4, (dim, len(c))).astype(dtype)
    error = rng.uniform(0, 0.5, len(c)).astype(dtype)
    # Include the tangent, zero, absent surface and hard-case pole in each
    # dimension. The gradient at the pole is orthogonal to its eigenspace.
    c = np.append(c, np.asarray([1, 0, 1, 1], dtype))
    error = np.pad(error, (0, 4))
    v = np.pad(v, ((0, 0), (0, 4)))
    v[0, -4] = 2
    if dim > 1:
        v[1, -1] = 1
    lam = np.pad(lam, ((0, 0), (0, 4)), constant_values=1)
    lam[0, -1] = -2
    expected = np.asarray(
        [_quadratic_distance_reference(*args) for args in zip(c, v.T, lam.T, error)], dtype=dtype
    )
    # Invalid lanes must not contaminate the valid batch.
    actual = np.asarray(
        jax.jit(quadratic_distance_root)(
            jnp.asarray(np.append(c, [-1, np.nan, 1, 1]), dtype),
            jnp.asarray(np.pad(v, ((0, 0), (0, 4)))),
            jnp.asarray(np.pad(lam, ((0, 0), (0, 4)), constant_values=1)),
            jnp.asarray(np.append(error, [0, 0, -1, np.nan]), dtype),
        )
    )
    assert actual.dtype == np.dtype(dtype)
    assert np.all(np.isnan(actual[-4:]))
    actual = actual[:-4]
    assert actual[-4] == 1 and actual[-3] == 0 and np.isposinf(actual[-2])
    np.testing.assert_array_equal(np.isinf(actual), np.isinf(expected))
    finite = np.isfinite(expected)
    np.testing.assert_array_max_ulp(actual[finite], expected[finite], maxulp=4)


def test_quadratic_distance_invalid_and_budget(root_device):
    v, lam = jnp.asarray([2.0, 0, 0]), jnp.full(3, 0.9)
    reference = _quadratic_distance_reference(1, v, lam, 0)
    # A small budget must return a useful lower distance, never the farther root.
    solve = jax.jit(quadratic_distance_root, static_argnames="steps")
    radii = [float(solve(1, v, lam, 0, steps=n)) for n in (0, 2, 6, 24)]
    assert all(0 < x <= reference + 4 * np.spacing(reference) for x in radii)
    assert np.all(np.diff(radii) >= -4 * np.spacing(reference))
    for c, g, l, e in [
        (-1, v, lam, 0),
        (1, v, lam, -1),
        (1, v.at[0].set(jnp.nan), lam, 0),
        (1, v, lam.at[0].set(jnp.inf), 0),
    ]:
        assert jnp.isnan(solve(c, g, l, e))
    with pytest.raises(ValueError, match="nonnegative"):
        quadratic_distance_root(1, v, lam, 0, steps=-1)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_quadratic_distance_shared_inputs_and_scaling(dtype, root_device):
    # Multiplying the entire stored quadratic by an exact power of two leaves
    # its zero set unchanged, across a broad range of coefficient magnitudes.
    scales = jnp.exp2(jnp.asarray([-100, -30, 0, 30, 100], dtype))
    v = jnp.asarray([2, 0.25, -0.5], dtype)
    lam = jnp.asarray([0.5, -1, 3], dtype)
    expected = np.asarray(_quadratic_distance_reference(1, v, lam, 0.25), dtype=dtype)
    actual = jax.jit(
        lambda s: quadratic_distance_root(s, v[:, None] * s, lam[:, None] * s, s * dtype(0.25))
    )(scales)
    np.testing.assert_array_max_ulp(np.asarray(actual), np.full(5, expected, dtype=dtype), maxulp=4)
    shared = jax.jit(lambda l: quadratic_distance_root(1, v, l, 0.25))(
        jnp.broadcast_to(lam[:, None], (3, 5))
    )
    np.testing.assert_array_max_ulp(np.asarray(shared), np.full(5, expected, dtype=dtype), maxulp=4)
