"""Root formulas, envelope semantics, domain masks and scalar bound equations."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.polynomial_roots import (
    RootResult,
    RootStatus,
    envelope_roots,
    first_root,
    real_roots,
    solve_3rd_order_bound,
)
from jnp_bounds.types import Interval, MidpointRadius, MixedIntervalPolynomial

jax.config.update("jax_enable_x64", True)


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
    poly = MixedIntervalPolynomial(c[:3], ia.from_endpoints(c[3:], 2 * c[3:], like=representation))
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
    poly = MixedIntervalPolynomial(jnp.array([[-1.0, -1.0], [0.0, 0.0]]), interval)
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
def test_nonnegative_bound_equation(dtype):
    k = jnp.array(
        [[1.0, 2.0, 0.0, 1.0], [1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
        dtype,
    )
    r = jax.jit(lambda *args: solve_3rd_order_bound(*args, steps=8))(*k)
    assert np.isfinite(r[0]) and np.isinf(r[1]) and r[2] == 0 and np.isinf(r[3])
    value = r[0] * (k[1, 0] + r[0] * (k[2, 0] + r[0] * k[3, 0]))
    assert abs(float(value) - 1) <= 4 * np.finfo(np.dtype(dtype)).eps
    assert jnp.isnan(solve_3rd_order_bound(jnp.array(-1.0), *jnp.ones(3)))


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


@pytest.mark.warp
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("representation", [Interval, MidpointRadius])
@pytest.mark.parametrize("degree", [1, 2])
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
def test_warp_ray_root_statuses(dtype, all_fixed):
    from jnp_bounds.polynomial_roots import ray_envelope_roots

    if jax.default_backend() != "gpu":
        pytest.skip("Warp FFI requires CUDA")
    # Repeated root, linear degeneration, zero/constant, invalid inputs, and no real roots.
    coefficients = jnp.asarray(
        [[1, -2, 0, 1, jnp.nan, 1, 0, -1], [-2, 1, 0, 0, 1, 0, -1, 0], [1, 0, 0, 0, 1, 1, 1, 1]],
        dtype,
    )
    split = 3 if all_fixed else 2
    poly = MixedIntervalPolynomial(
        coefficients[:split], Interval(coefficients[split:], coefficients[split:])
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
def test_warp_ray_roots_fixed_polynomial(dtype):
    from jnp_bounds.polynomial_roots import ray_envelope_roots

    if jax.default_backend() != "gpu":
        pytest.skip("Warp FFI requires CUDA")
    poly = MixedIntervalPolynomial(
        jnp.asarray([-1.0, 0.2, -0.4, 0.3, 0.5, -0.2, 0.7, 0.1, -0.1, 0.9], dtype),
        Interval(jnp.empty(0, dtype), jnp.empty(0, dtype)),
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
