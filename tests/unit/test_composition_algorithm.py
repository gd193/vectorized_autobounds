"""Composition strategy and implementation configuration tests."""

import inspect
from typing import Any
from unittest.mock import Mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from jnp_bounds import autobounds
from jnp_bounds import enclosure_arithmetic as ea
from jnp_bounds.enclosure_arithmetic import (
    CompositionImplementation,
    TaylorEnclosureArithmetic,
)
from jnp_bounds.types import (
    ElementwiseTaylorEnclosure,
    Interval,
    MixedIntervalPolynomial,
    TaylorEnclosure,
)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize(
    "dim,algorithm,implementation",
    [
        pytest.param(
            dim,
            algorithm,
            implementation,
            # Generic multivariate composition produces a large XLA graph,
            # including in eager mode through its internally jitted operations.
            marks=(
                [pytest.mark.slow]
                if algorithm is None and dim >= 2
                else [pytest.mark.warp]
                if implementation != "jax"
                else []
            ),
        )
        for dim in (1, 2, 3)
        for algorithm, implementation in (
            (None, "jax"),
            ("softplus_cheap", "jax"),
            ("softplus_cheap", "warp"),
            ("softplus_cheap", "warp_fused"),
        )
    ],
)
def test_softplus_cheap_quotient(dtype, compiled, algorithm, implementation, dim):
    """Exact mathematical quotient of stored inputs, not rounded JAX softplus."""
    from mpmath import mp

    from jnp_bounds.primitive_enclosures import softplus_enclosure
    from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_exponents_cache
    from tests._containment import ContainmentCheck

    if implementation != "jax" and jax.default_backend() != "gpu":
        pytest.skip("Warp JAX FFI requires CUDA")
    exponents = np.asarray(dim_degree_to_exponents_cache.static[dim, 2][0])
    directions = [np.ones(dim)]
    if dim > 1:
        directions.append((-1.0) ** np.arange(dim))
    states = np.array(
        [
            [c, g, a, a + width]
            for c in (-120, -100, -40, -2, 0, 2, 40, 100, 120)
            for g, a, width in (
                (0, 0, 0),
                (0, -2, 4),
                (1, 512, 1),
                (-2, -8, 0.5),
                (1, -1, 0),
                (1, 1e-12, 0),
            )
        ]
    )

    def compose(inner, region):
        arithmetic = TaylorEnclosureArithmetic(
            2, region, composition_algorithm=algorithm, composition_implementation=implementation
        )
        return arithmetic.get_elementwise_fun(softplus_enclosure)(inner)

    # Box endpoints are runtime inputs: compile once, not once per box.
    f = jax.jit(compose) if compiled else compose
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    failures = []
    for zl, zh in ((-1.0, 1.0), (-0.02, 0.5), (0.0, 0.0), (0.2, 1.0), (-1.0, -0.2)):
        region = Interval(jnp.full((dim,), zl, dtype), jnp.full((dim,), zh, dtype))
        data = jnp.asarray(states, dtype)
        linear = data[:, 1][None] * jnp.arange(1, dim + 1, dtype=dtype)[:, None] / dim
        factors = ((-1.0) ** np.arange(dim * (dim + 1) // 2))[:, None]
        endpoints = jnp.asarray(factors, dtype) * data[:, 2:4].T[:, None, :]
        inner = MixedIntervalPolynomial.create(
            jnp.concatenate((data[:, 0][None], linear)),
            Interval(jnp.min(endpoints, axis=0), jnp.max(endpoints, axis=0)),
            dim=dim,
        )
        out = f(inner, region)
        assert out.dtype == dtype
        out_lo, out_hi = map(np.asarray, (out.interval_coeffs.lower, out.interval_coeffs.upper))
        assert out.num_real_coeffs == dim + 1 and out.num_interval_coeffs == dim * (dim + 1) // 2
        assert np.all(np.isfinite(out.interval_coeffs.lower))
        lows, highs, truths = [], [], []
        with mp.workdps(140):
            for direction in directions:
                # Signed rays only fit the symmetric box; shifted boxes retain
                # the positive ray. All terms (including mixed ones) participate.
                if np.any(direction < 0) and zl != -zh:
                    continue
                linear_weights = np.prod(direction ** exponents[1 : dim + 1], axis=1)
                weights = np.prod(direction ** exponents[dim + 1 :], axis=1)
                for i, row in enumerate(np.asarray(data).tolist()):
                    c = mp.mpf(row[0])
                    g = sum(
                        mp.mpf(float(v)) * int(w)
                        for v, w in zip(np.asarray(inner.real_coeffs[1:, i]), linear_weights)
                    )
                    s = 1 / (1 + mp.exp(-c))

                    def project(lo, hi, upper):
                        return sum(
                            mp.mpf(float(h if (w > 0) == upper else l)) * int(w)
                            for l, h, w in zip(lo, hi, weights)
                        )

                    al = project(
                        inner.interval_coeffs.lower[:, i], inner.interval_coeffs.upper[:, i], False
                    )
                    ah = project(
                        inner.interval_coeffs.lower[:, i], inner.interval_coeffs.upper[:, i], True
                    )
                    low = project(out_lo[:, i], out_hi[:, i], False)
                    high = project(out_lo[:, i], out_hi[:, i], True)
                    for a in (al, ah):
                        for z in np.linspace(float(region.lower[0]), float(region.upper[0]), 25):
                            z = mp.mpf(float(z))
                            v = z * (g + a * z)
                            psi = (
                                (mp.log1p(mp.exp(c + v)) - mp.log1p(mp.exp(c)) - s * v) / z**2
                                if z
                                else s * (1 - s) * g * g / 2
                            )
                            lows.append(low)
                            highs.append(high)
                            truths.append(s * a + psi)
            try:
                # Check the whole region before raising: one earlier <=4-ULP
                # miss cannot hide a larger miss later in the batch.
                check.observe(
                    lows,
                    highs,
                    truths,
                    msg=f"{implementation} {algorithm or 'standard'} quotient dim={dim} {dtype} Z=({zl},{zh}); "
                    "index=(ray*states+state)*50+a_endpoint*25+z_index",
                )
            except AssertionError as exc:
                failures.append(str(exc))
    assert not failures, "\n".join(failures)
    check.finish()


def test_audit_coordinates_and_subnormal_ulp():
    """Lock the two bugs that invalidated the first scratch audit."""
    from mpmath import mp

    from tests._containment import ContainmentCheck

    c, r, intended = map(np.float32, (-40, 0.005, 0.5))
    x = np.float32(c + r * intended)
    with mp.workdps(140):
        exact_delta = mp.mpf(float(x)) - mp.mpf(float(c))
        assert exact_delta != mp.mpf(float(r)) * mp.mpf(float(intended))
        check = ContainmentCheck(dtype=np.float32, ulp_tolerance=4)
        check.observe(0, 0, -mp.exp(-120), msg="below-subnormal reference")
        assert 0 < check.worst_ulps < 1
        # One batch contains both the earlier tiny miss and this hard miss.
        with pytest.raises(AssertionError, match="containment miss 5"):
            check.observe(
                np.asarray([0, 1 + 5 * 2**-23], dtype=object),
                np.asarray([0, 2], dtype=object),
                np.asarray([-mp.exp(-120), mp.mpf(1)], dtype=object),
                msg="complete batch",
            )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_softplus_cheap_argument_range_hulls_all_paths(dtype):
    from jnp_bounds import interval_arithmetic as ia
    from jnp_bounds._softplus_composition import softplus_cheap_argument_range

    region = Interval(jnp.array([0.5], dtype), jnp.array([1.0], dtype))
    inner = MixedIntervalPolynomial.create(
        jnp.array([[0.0], [1.0]], dtype),
        Interval(jnp.array([[-2.0]], dtype), jnp.array([[-2.0]], dtype)),
        dim=1,
    )
    supplied = Interval(jnp.array([-0.25], dtype), jnp.array([0.25], dtype))
    domain = softplus_cheap_argument_range(inner, region, supplied)

    z = Interval(region.lower[0], region.upper[0])
    linear = ia.add(Interval(jnp.array([0.0], dtype), jnp.array([0.0], dtype)), z)
    full = ia.add(
        linear,
        ia.multiply(inner.interval_coeffs[0], ia.power(z, 2)),
    )
    assert np.all(np.asarray(full.upper) < np.asarray(linear.upper))
    assert np.all(np.asarray(domain.lower) <= np.asarray(full.lower))
    assert np.all(np.asarray(domain.upper) >= np.asarray(linear.upper))
    assert np.all(np.asarray(domain.lower) <= np.asarray(supplied.lower))
    assert np.all(np.asarray(domain.upper) >= np.asarray(supplied.upper))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_softplus_cheap_formula_and_upper_cap(dtype):
    from jnp_bounds._softplus_composition import compose_softplus_cheap
    from tests._helpers import assert_close

    inner = MixedIntervalPolynomial.create(
        jnp.array([[0.0, 0.0], [2.0, 2.0]], dtype),
        Interval(
            jnp.array([[-1.0, 1.0]], dtype),
            jnp.array([[-0.5, 2.0]], dtype),
        ),
        dim=1,
    )
    outer = MixedIntervalPolynomial.create(
        jnp.array([[0.0, 0.0], [0.5, 0.5]], dtype),
        Interval(jnp.array([[0.125, 0.125]], dtype), jnp.array([[0.125, 0.125]], dtype)),
        dim=1,
    )
    region = Interval(jnp.array([0.0], dtype), jnp.array([1.0], dtype))
    out = compose_softplus_cheap(outer, inner, region)
    expected_lower = np.asarray([-0.375, 1.0], dtype=np.dtype(dtype))
    # First state selects UT=.25; second selects UC=2.5 rather than UT=3.
    expected_upper = np.asarray([0.25, 2.5], dtype=np.dtype(dtype))
    assert_close(
        np.asarray(out.interval_coeffs.lower[0]), expected_lower, n_ulp=8, dtype=np.dtype(dtype)
    )
    assert_close(
        np.asarray(out.interval_coeffs.upper[0]), expected_upper, n_ulp=8, dtype=np.dtype(dtype)
    )
    assert out.num_real_coeffs == 2 and out.num_interval_coeffs == 1
    assert out.dtype == dtype


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_softplus_secant_limits(dtype):
    """Audit the new scalar operation against real Softplus, using shared ULP policy."""
    from mpmath import mp

    from jnp_bounds._softplus_composition import softplus_secant
    from tests._containment import ContainmentCheck

    maximum = np.finfo(np.dtype(dtype)).max
    x = jnp.asarray([-110, 0, 0, -40, 40, -maximum, -2, 2], dtype)
    y = jnp.asarray([-10, 100, 0, -40, 40, maximum, -2, 2], dtype)
    y = y.at[-2:].set(jnp.nextafter(y[-2:], jnp.full((2,), jnp.inf, dtype)))
    value = jax.jit(softplus_secant)(x, y)
    np.testing.assert_array_equal(value, jax.jit(softplus_secant)(y, x))
    assert np.all((np.asarray(value) >= 0) & (np.asarray(value) <= 1))
    with mp.workdps(400):
        truth = []
        for a, b in zip(np.asarray(x).tolist(), np.asarray(y).tolist(), strict=True):
            a, b = mp.mpf(a), mp.mpf(b)
            sp = lambda t: max(t, 0) + mp.log1p(mp.exp(-abs(t)))
            truth.append((sp(b) - sp(a)) / (b - a) if a != b else 1 / (1 + mp.exp(-a)))
        check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
        check.observe(value, value, truth, msg="Softplus secant point accuracy")
    check.finish()


def test_softplus_cheap_cap_avoids_square_first_overflow():
    from jnp_bounds._softplus_composition import compose_softplus_cheap

    dtype = jnp.float32
    g = jnp.asarray(2.0**66, dtype)
    inner = MixedIntervalPolynomial.create(
        jnp.stack((jnp.zeros(1, dtype=dtype), g[None])),
        Interval(jnp.zeros((1, 1), dtype), jnp.zeros((1, 1), dtype)),
        dim=1,
    )
    outer = MixedIntervalPolynomial.create(
        jnp.array([[0.0], [0.5]], dtype),
        Interval(jnp.zeros((1, 1), dtype), jnp.full((1, 1), 2.0**-10, dtype)),
        dim=1,
    )
    region = Interval(jnp.zeros(1, dtype), jnp.zeros(1, dtype))
    out = compose_softplus_cheap(outer, inner, region)
    expected = np.float64(2.0**-10) * np.float64(2.0**66) ** 2
    assert np.isfinite(np.asarray(out.interval_coeffs.upper)).all()
    assert float(out.interval_coeffs.upper[0, 0]) >= expected


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_softplus_cheap_dispatch_and_growth(dim):
    from jnp_bounds.primitive_enclosures import exp_enclosure, softplus_enclosure

    region = Interval(-jnp.ones(dim), jnp.ones(dim))
    standard = TaylorEnclosureArithmetic(2, region)
    cheap = TaylorEnclosureArithmetic(2, region, composition_algorithm="softplus_cheap")
    n = dim * (dim + 1) // 2
    inner = MixedIntervalPolynomial.create(
        jnp.concatenate((jnp.array([[0.3]]), jnp.ones((dim, 1)))),
        Interval(jnp.full((n, 1), 512.0), jnp.full((n, 1), 513.0)),
        dim=dim,
    )
    a = cheap.get_elementwise_fun(softplus_enclosure)(inner, None)
    b = standard.get_elementwise_fun(softplus_enclosure)(inner, None)
    assert float(a.interval_coeffs.upper[0, 0]) < float(b.interval_coeffs.upper[0, 0]) / 10
    np.testing.assert_array_equal(a.real_coeffs, b.real_coeffs)
    # The same selection must not apply Softplus algebra to another primitive.
    for ar in (standard, cheap):
        ar.compose_standard_enclosures = Mock(return_value=inner)
        ar.get_elementwise_fun(exp_enclosure)(inner, None)
        ar.compose_standard_enclosures.assert_called_once()


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("affine", [False, True])
def test_softplus_cheap_evaluates_one_elemental_enclosure(monkeypatch, dim, affine):
    from jnp_bounds import primitive_enclosures

    original = primitive_enclosures.softplus_enclosure
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(primitive_enclosures, "softplus_enclosure", counted)
    region = Interval(jnp.full((dim,), 0.5), jnp.ones(dim))
    n = 0 if affine else dim * (dim + 1) // 2
    batch = (1,) if dim == 1 else (2, 3)
    if dim > 1:
        region = Interval(jnp.full((dim, 3), 0.5), jnp.ones((dim, 3)))
    arithmetic = TaylorEnclosureArithmetic(2, region, composition_algorithm="softplus_cheap")
    inner = MixedIntervalPolynomial.create(
        jnp.concatenate((jnp.zeros((1, *batch)), jnp.ones((dim, *batch)))),
        Interval(jnp.full((n, *batch), -2.0), jnp.full((n, *batch), -2.0)),
        dim=dim,
    )
    # An optional full-path range must not replace the linear-path domain.
    supplied = Interval(jnp.array([-100.0]), jnp.array([100.0]))
    result = arithmetic.get_elementwise_fun(counted)(inner, supplied)
    assert calls == 1
    if dim > 1:
        without_hint = arithmetic.get_elementwise_fun(counted)(inner)
        jax.tree.map(np.testing.assert_array_equal, result, without_hint)
        assert result.num_real_coeffs == dim + 1
        assert result.num_interval_coeffs == dim * (dim + 1) // 2


@pytest.mark.parametrize("implementation", ["jax", "warp"])
def test_softplus_cheap_uses_standard_fallback(implementation):
    from jnp_bounds.primitive_enclosures import softplus_enclosure

    region = Interval(jnp.array([-1.0]), jnp.array([1.0]))
    arithmetic = TaylorEnclosureArithmetic(
        3,
        region,
        composition_algorithm="softplus_cheap",
        composition_implementation=implementation,
    )
    inner = MixedIntervalPolynomial.create(
        jnp.array([[0.0], [1.0]]),
        Interval(jnp.zeros((1, 1)), jnp.zeros((1, 1))),
        dim=1,
    )
    fallback = Mock(return_value=inner)
    arithmetic.compose_standard_enclosures = fallback
    arithmetic.get_elementwise_fun(softplus_enclosure)(inner, None)
    fallback.assert_called_once()


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("representation", ["endpoints", "midpoint_radius"])
def test_public_api_reaches_softplus_cheap(monkeypatch, dim, dtype, representation):
    from jnp_bounds import _softplus_composition as sc

    name = "compose_softplus_cheap" if dim == 1 else "compose_softplus_secant"
    implementation = Mock(wraps=getattr(sc, name))
    monkeypatch.setattr(sc, name, implementation)
    forward = lambda x: jax.nn.softplus(jax.nn.softplus(x))
    bound = autobounds.taylor_bounds(
        forward, 2, composition_algorithm="softplus_cheap", interval_representation=representation
    )
    x0 = jnp.full((dim,), 0.3, dtype=dtype)
    result = jax.jit(lambda x: bound(x, trust_region_size=jnp.array(1.0)))(x0)
    assert implementation.call_count >= 1
    np.testing.assert_array_equal(result.polynomial_enclosure.real_coeffs[0], jax.jit(forward)(x0))
    # Degree-one monomials are in reverse coordinate order (grlex).
    np.testing.assert_array_equal(
        result.polynomial_enclosure.real_coeffs[1:], jax.jit(jax.jacfwd(forward))(x0).T[::-1]
    )


def _arithmetic(**kwargs: Any) -> TaylorEnclosureArithmetic:
    trust_region = Interval(jnp.zeros(1), jnp.ones(1))
    return TaylorEnclosureArithmetic(max_degree=2, trust_region=trust_region, **kwargs)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("without_top", [False, True])
@pytest.mark.parametrize(
    "implementation",
    [
        "jax",
        pytest.param("warp", marks=pytest.mark.warp),
        pytest.param("warp_fused", marks=pytest.mark.warp),
    ],
)
def test_softplus_cubic_cheap_quotient(dtype, compiled, without_top, implementation):
    """Signed cubic quotient in exact arithmetic on stored inner parameters."""
    from mpmath import mp

    from jnp_bounds.primitive_enclosures import softplus_enclosure
    from tests._containment import ContainmentCheck

    states = jnp.asarray(
        [[c, g, h] for c in (-3, 0, 3) for g, h in ((1, 0.2), (-2, -0.1), (0, 0))], dtype
    )
    n = len(states)
    a = (
        Interval(jnp.empty((0, n), dtype), jnp.empty((0, n), dtype))
        if without_top
        else Interval(jnp.full((1, n), -0.2, dtype), jnp.full((1, n), 0.3, dtype))
    )
    inner = MixedIntervalPolynomial.create(states.T, a, dim=1)

    def compose(inner, region):
        arithmetic = TaylorEnclosureArithmetic(
            3,
            region,
            composition_algorithm="softplus_cheap",
            composition_implementation=implementation,
        )
        return arithmetic.get_elementwise_fun(softplus_enclosure)(inner)

    f = jax.jit(compose) if compiled else compose
    check = ContainmentCheck(dtype=np.dtype(dtype), ulp_tolerance=4)
    with mp.workdps(120):
        for zl, zh in ((-1.0, 1.0), (-0.3, 0.7), (0.0, 0.0)):
            region = Interval(jnp.asarray([zl], dtype), jnp.asarray([zh], dtype))
            out = f(inner, region)
            assert out.num_real_coeffs == 3 and out.num_interval_coeffs == 1
            assert out.dtype == dtype
            low, high = (
                np.asarray(out.interval_coeffs.lower)[0],
                np.asarray(out.interval_coeffs.upper)[0],
            )
            for i, (c, g, h) in enumerate(np.asarray(states)):
                c, g, h = (mp.mpf(float(v)) for v in (c, g, h))
                s = 1 / (1 + mp.exp(-c))
                k = s * (1 - s) / 2
                for top in (0.0,) if without_top else (float(a.lower[0, i]), float(a.upper[0, i])):
                    top = mp.mpf(top)
                    for z in np.linspace(zl, zh, 17):
                        z = mp.mpf(float(z))
                        target = (
                            (
                                mp.log1p(mp.exp(c + g * z + h * z * z + top * z**3))
                                - mp.log1p(mp.exp(c))
                                - s * g * z
                                - (s * h + k * g * g) * z * z
                            )
                            / z**3
                            if z
                            else s * top + 2 * k * g * h + s * (1 - s) * (1 - 2 * s) * g**3 / 6
                        )
                        check.observe(
                            float(low[i]), float(high[i]), target, msg=f"{dtype} cubic z={z} c={c}"
                        )
    check.finish()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("degree", [1, 3])
@pytest.mark.parametrize("representation", ["endpoints", "midpoint_radius"])
@pytest.mark.parametrize(
    "implementation",
    [
        "jax",
        pytest.param("warp", marks=pytest.mark.warp),
        pytest.param("warp_fused", marks=pytest.mark.warp),
    ],
)
def test_softplus_odd_public_api(dtype, degree, representation, implementation):
    """Native JAX forward/AD and public enclosure evaluation for both degrees."""
    from jnp_bounds import interval_arithmetic as ia
    from tests._containment import ContainmentCheck

    forward = lambda x: jax.nn.softplus(jax.nn.softplus(x))
    bound = autobounds.taylor_bounds(
        forward,
        degree,
        composition_algorithm="softplus_cheap",
        interval_representation=representation,
        composition_implementation=implementation,
    )
    c = jnp.asarray([0.3], dtype)
    result = jax.jit(lambda x: bound(x, trust_region_size=jnp.asarray(0.5, dtype)))(c)
    p = result.polynomial_enclosure
    assert p.dtype == dtype and p.num_real_coeffs == degree
    if implementation == "jax":
        np.testing.assert_array_equal(p.real_coeffs[0], jax.jit(forward)(c))
    if degree == 3:
        np.testing.assert_allclose(
            p.real_coeffs[1],
            jax.jit(jax.jacfwd(forward))(c)[0],
            rtol=2 * np.finfo(np.dtype(dtype)).eps,
        )
        np.testing.assert_allclose(
            p.real_coeffs[2],
            jax.jit(jax.jacfwd(jax.jacfwd(forward)))(c)[0, 0] / 2,
            rtol=4 * np.finfo(np.dtype(dtype)).eps,
        )
    check = ContainmentCheck(dtype=np.dtype(dtype), ulp_tolerance=4)
    evaluate = jax.jit(lambda x: result(x))
    for value in np.r_[float(c[0]), np.linspace(0.05, 0.55, 17)]:
        x = jnp.asarray([value], dtype)
        lo, hi = ia.endpoints(evaluate(x))
        check.observe(
            np.asarray(lo),
            np.asarray(hi),
            np.asarray(jax.jit(forward)(x)),
            msg=f"public d={degree} {dtype} x={value}",
        )
    check.finish()


@pytest.mark.warp
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("degree,dim", [(1, 1), (1, 2), (1, 3), (3, 1)])
@pytest.mark.parametrize("representation", ["endpoints", "midpoint_radius"])
@pytest.mark.parametrize("implementation", ["warp", "warp_fused"])
def test_softplus_odd_warp_batched_layout(
    dtype, degree, dim, representation, implementation, monkeypatch
):
    """Independent query boxes, affine normalization, grlex and feature stride."""
    from jnp_bounds import interval_arithmetic as ia
    from jnp_bounds.warp_kernels.compose_polynomials import softplus as kernels
    from tests._containment import ContainmentCheck

    calls = []
    original = kernels.compose_softplus_warp

    def observe(inner, region, **kwargs):
        calls.append((kwargs.get("batched"), inner.real_coeffs.shape[1:], region.shape))
        return original(inner, region, **kwargs)

    monkeypatch.setattr(kernels, "compose_softplus_warp", observe)
    w = jnp.asarray(np.linspace(-1.1, 1.3, dim * 4).reshape(dim, 4), dtype)
    bias = jnp.asarray([-0.2, 0.3, -0.4, 0.5], dtype)

    def forward(x):
        return jax.nn.softplus(jax.nn.softplus(jnp.dot(x, w, precision="highest") + bias))

    build = autobounds.taylor_bounds(
        forward,
        degree,
        batched=True,
        composition_algorithm="softplus_cheap",
        composition_implementation=implementation,
        interval_representation=representation,
    )
    centers = jnp.asarray(np.linspace(-0.7, 0.9, 3 * dim).reshape(3, dim), dtype)
    widths = jnp.asarray([[0.1], [0.3], [0.5]], dtype)
    bound = jax.jit(lambda c, widths: build(c, trust_region_size=widths))(centers, widths)
    polynomial = bound.polynomial_enclosure
    assert polynomial.real_coeffs.shape == (degree, 3, 4)
    assert polynomial.num_interval_coeffs == (dim if degree == 1 else 1)
    assert polynomial.dtype == dtype
    check = ContainmentCheck(dtype=np.dtype(dtype), ulp_tolerance=4)
    evaluate = jax.jit(lambda b, x: b(x))
    reference = jax.jit(forward)
    for t in np.linspace(-0.5, 0.5, 11):
        signs = jnp.asarray((-1.0) ** np.arange(dim), dtype)
        points = centers + dtype(t) * widths * signs
        lo, hi = ia.endpoints(evaluate(bound, points))
        check.observe(
            np.asarray(lo),
            np.asarray(hi),
            np.asarray(reference(points)),
            msg=f"{implementation} {dtype} d={degree} dim={dim} {representation} t={t}",
        )
    # Outer vmap stacks complete FFI launches while preserving region_features.
    stacked = jax.jit(jax.vmap(lambda c: build(c, trust_region_size=widths)))(
        jnp.stack((centers, centers))
    )
    np.testing.assert_array_equal(
        stacked.polynomial_enclosure.real_coeffs[0], polynomial.real_coeffs
    )
    assert calls and all(call == (True, (3, 4), (3, dim)) for call in calls)
    check.finish()


@pytest.mark.warp
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("degree,dim", [(1, 1), (1, 3), (3, 1)])
def test_softplus_modular_thread_embedding(dtype, degree, dim):
    """An external Warp kernel can compose using only the public math stages."""
    import warp as wp

    from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache
    from jnp_bounds.warp_kernels.compose_polynomials.softplus import (
        compose_softplus_warp,
        softplus_composition_functions,
    )
    from jnp_bounds.warp_kernels.enclosures.softplus import softplus_functions

    scalar = wp.dtype_from_jax(dtype)
    prepare, enclose, compose = softplus_composition_functions(scalar, dim, degree=degree)
    assert enclose is softplus_functions(scalar, degree)[0]
    assert (prepare, enclose, compose) == softplus_composition_functions(
        scalar, dim, unchecked=True, degree=degree
    )
    num_real = dim_degree_to_coeff_len_cache[(dim, degree - 1)]
    num_top = dim_degree_to_coeff_len_cache[(dim, degree)] - num_real
    real_t = wp.types.vector(length=num_real, dtype=scalar)
    top_t = wp.types.vector(length=2 * num_top, dtype=scalar)
    region_t = wp.types.vector(length=dim, dtype=scalar)

    @wp.kernel(enable_backward=False, module="unique")
    def embedded(
        rs: wp.array(dtype=real_t),
        tops: wp.array(dtype=top_t),
        lows: wp.array(dtype=region_t),
        highs: wp.array(dtype=region_t),
        result: wp.array(dtype=real_t),
        top_result: wp.array(dtype=top_t),
    ):
        tid = wp.tid()
        # Capture annotation types under Python's deferred annotation semantics.
        r, a = real_t(rs[tid]), top_t(tops[tid])
        lo, hi = region_t(lows[tid]), region_t(highs[tid])
        ctx = prepare(r, a, lo, hi)
        outer = enclose(r[0], ctx.domain[0], ctx.domain[1])
        new_r, new_a, probe = compose(r, a, lo, hi, outer, ctx)
        result[tid] = new_r
        top_result[tid] = new_a

    real = np.linspace(0.3, -0.4, num_real).astype(dtype)
    top = np.tile(np.asarray([-0.2, 0.3], dtype=dtype), num_top)
    lower, upper = np.full(dim, -0.3, dtype=dtype), np.full(dim, 0.7, dtype=dtype)
    device_inputs = [
        wp.array(value[None], dtype=kind, device="cuda:0")
        for value, kind in zip(
            (real, top, lower, upper), (real_t, top_t, region_t, region_t), strict=True
        )
    ]
    result = wp.zeros(1, dtype=real_t, device="cuda:0")
    top_result = wp.zeros(1, dtype=top_t, device="cuda:0")
    wp.launch(embedded, 1, inputs=[*device_inputs, result, top_result], device="cuda:0")
    inner = MixedIntervalPolynomial.create(
        jnp.asarray(real[:, None]),
        Interval(jnp.asarray(top[::2, None]), jnp.asarray(top[1::2, None])),
        dim=dim,
    )
    expected = compose_softplus_warp(
        inner, Interval(jnp.asarray(lower), jnp.asarray(upper)), degree=degree, fused=True
    )
    # Different compilation contexts may contract FMAs differently. This is
    # coefficient agreement, while separate quotient tests check containment.
    eps = np.finfo(np.dtype(dtype)).eps
    np.testing.assert_allclose(
        result.numpy()[0], np.asarray(expected.real_coeffs[:, 0]), rtol=8 * eps, atol=0
    )
    np.testing.assert_allclose(
        top_result.numpy()[0, ::2],
        np.asarray(expected.interval_coeffs.lower[:, 0]),
        rtol=8 * eps,
        atol=0,
    )
    np.testing.assert_allclose(
        top_result.numpy()[0, 1::2],
        np.asarray(expected.interval_coeffs.upper[:, 0]),
        rtol=8 * eps,
        atol=0,
    )


@pytest.mark.warp
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("dim", [2, pytest.param(3, marks=pytest.mark.slow)])
@pytest.mark.parametrize("implementation", ["warp", "warp_fused"])
def test_softplus_cubic_warp_generic_public(dtype, dim, implementation, monkeypatch):
    """The ND fallback binds the modular primitive without the legacy collection."""
    from jnp_bounds import interval_arithmetic as ia
    from jnp_bounds.warp_kernels.enclosures import elementwise_enclosures as legacy
    from tests._containment import ContainmentCheck

    def forbidden(*args, **kwargs):
        raise AssertionError("Modular Softplus must not build the legacy enclosure collection")

    monkeypatch.setattr(legacy, "get_elementwise_enclosures", forbidden)

    def forward(x):
        return jax.nn.softplus(jax.nn.softplus(x))

    build = autobounds.taylor_bounds(
        forward,
        3,
        composition_algorithm="softplus_cheap",
        composition_implementation=implementation,
    )
    center = jnp.asarray(np.linspace(-0.2, 0.5, dim), dtype)
    bound = jax.jit(lambda c: build(c, trust_region_size=jnp.asarray(0.3, dtype)))(center)
    check = ContainmentCheck(dtype=np.dtype(dtype), ulp_tolerance=4)
    evaluate = jax.jit(lambda x: bound(x))
    for t in np.linspace(-0.15, 0.15, 9):
        point = center + dtype(t) * jnp.asarray((-1.0) ** np.arange(dim), dtype)
        lo, hi = ia.endpoints(evaluate(point))
        check.observe(
            np.asarray(lo),
            np.asarray(hi),
            np.asarray(jax.jit(forward)(point)),
            msg=f"generic {implementation} {dtype} dim={dim} t={t}",
        )
    check.finish()


def test_legacy_composition_switches_are_not_public_parameters():
    assert "use_warp" not in inspect.signature(autobounds.taylor_bounds).parameters
    assert "use_warp_enclosure" not in inspect.signature(TaylorEnclosureArithmetic).parameters


def test_default_composition_implementation_is_jax():
    arithmetic = _arithmetic()
    assert arithmetic.composition_implementation == "jax"


def test_composition_implementation_is_selectable():
    for implementation in ("jax", "warp", "warp_fused"):
        arithmetic = _arithmetic(composition_implementation=implementation)
        assert arithmetic.composition_implementation == implementation


def test_unknown_composition_implementation_is_rejected():
    with pytest.raises(ValueError, match="composition_implementation"):
        _arithmetic(composition_implementation="unknown")


def test_noncallable_composition_algorithm_is_rejected():
    with pytest.raises(TypeError, match="composition_algorithm"):
        _arithmetic(composition_algorithm="not-callable")


def test_custom_composition_algorithm_is_called():
    calls: list[
        tuple[
            TaylorEnclosureArithmetic,
            ElementwiseTaylorEnclosure,
            TaylorEnclosure,
            int,
        ]
    ] = []

    def custom(
        arithmetic: TaylorEnclosureArithmetic,
        outer: ElementwiseTaylorEnclosure,
        inner: TaylorEnclosure,
        dim: int,
    ) -> MixedIntervalPolynomial:
        calls.append((arithmetic, outer, inner, dim))
        return inner

    arithmetic = _arithmetic(composition_algorithm=custom)
    empty = jnp.array([], dtype=jnp.float32)
    inner = MixedIntervalPolynomial.create(
        real_coeffs=jnp.array([0.0, 1.0], dtype=jnp.float32),
        interval_coeffs=Interval(empty, empty),
        dim=1,
    )
    result = arithmetic.compose_enclosures(inner, inner, 1)
    assert result is inner
    assert calls == [(arithmetic, inner, inner, 1)]


def _dispatch_polynomial(degree: int) -> MixedIntervalPolynomial:
    return MixedIntervalPolynomial.create(
        real_coeffs=jnp.arange(degree, dtype=jnp.float32),
        interval_coeffs=Interval(jnp.ones(1, dtype=jnp.float32), jnp.ones(1, dtype=jnp.float32)),
        dim=1,
    )


@pytest.mark.parametrize("implementation", ["jax", "warp", "warp_fused"])
@pytest.mark.parametrize("inner_degree", [0, 1, 2])
def test_standard_composition_backend_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    implementation: CompositionImplementation,
    inner_degree: int,
) -> None:
    """The default strategy selects exactly one supported composition backend.

    Already-built outer enclosures use non-fused composition even with
    warp_fused; fusion happens earlier in get_elementwise_fun.
    """
    arithmetic = _arithmetic(composition_implementation=implementation)
    outer = _dispatch_polynomial(2)
    inner = _dispatch_polynomial(inner_degree)
    expected = _dispatch_polynomial(2)
    outputs = (
        expected.real_coeffs,
        expected.interval_coeffs.lower,
        expected.interval_coeffs.upper,
    )
    jax_compose = Mock(return_value=expected)
    group_a_kernel = Mock(return_value=outputs)
    compose_kernel = Mock(return_value=outputs)
    group_a_factory = Mock(return_value=group_a_kernel)
    compose_factory = Mock(return_value=compose_kernel)
    fused_factory = Mock(side_effect=AssertionError("unexpected fused dispatch"))
    monkeypatch.setattr(ea.ipoly, "compose_polynomials", jax_compose)
    monkeypatch.setattr(ea, "get_group_a_kernel", group_a_factory)
    monkeypatch.setattr(ea, "get_compose_kernel", compose_factory)
    monkeypatch.setattr(ea, "_get_fused_compose_kernel_cached", fused_factory)

    result = arithmetic.compose_enclosures(outer, inner, 1)

    if implementation == "jax" or inner_degree == 0:
        jax_compose.assert_called_once_with(outer, inner, 1)
        group_a_factory.assert_not_called()
        compose_factory.assert_not_called()
        assert result is expected
    else:
        jax_compose.assert_not_called()
        common = {
            "data_shape": inner.data_shape,
            "dtype": inner.dtype,
            "dim": 1,
            "compute_dtype": inner.dtype,
        }
        if inner_degree == 1:
            group_a_factory.assert_called_once_with(outer_degree=2, **common)
            group_a_kernel.assert_called_once()
            compose_factory.assert_not_called()
        else:
            compose_factory.assert_called_once_with(max_degree=2, **common)
            compose_kernel.assert_called_once()
            group_a_factory.assert_not_called()
    fused_factory.assert_not_called()
    np.testing.assert_array_equal(result.real_coeffs, expected.real_coeffs)
    np.testing.assert_array_equal(result.interval_coeffs.lower, outputs[1])
    np.testing.assert_array_equal(result.interval_coeffs.upper, outputs[2])


@pytest.mark.parametrize("inner_degree", [1, 2])
def test_standard_composition_fused_dispatch(
    monkeypatch: pytest.MonkeyPatch, inner_degree: int
) -> None:
    """Recognized activations fuse enclosure generation with composition."""
    arithmetic = _arithmetic(composition_implementation="warp_fused")
    inner = _dispatch_polynomial(inner_degree)
    expected = _dispatch_polynomial(2)
    outputs = (
        expected.real_coeffs,
        expected.interval_coeffs.lower,
        expected.interval_coeffs.upper,
    )
    primitive = Mock(side_effect=AssertionError("unexpected unfused primitive"))
    lookup = Mock(return_value=4)
    kernel = Mock(return_value=outputs)
    factory = Mock(return_value=kernel)
    unfused = Mock(side_effect=AssertionError("unexpected unfused composition"))
    monkeypatch.setattr(ea, "_try_get_function_index", lookup)
    monkeypatch.setattr(ea, "_get_fused_compose_kernel_cached", factory)
    monkeypatch.setattr(ea.ipoly, "compose_polynomials", unfused)
    monkeypatch.setattr(ea, "get_group_a_kernel", unfused)
    monkeypatch.setattr(ea, "get_compose_kernel", unfused)

    result = arithmetic.get_elementwise_fun(primitive)(inner, None)

    lookup.assert_called_once_with(primitive)
    factory.assert_called_once_with(
        data_shape=inner.data_shape,
        dtype=inner.dtype,
        dim=1,
        inner_degree=inner_degree,
        outer_degree=2,
        function_index=4,
        compute_dtype=inner.dtype,
    )
    kernel.assert_called_once()
    primitive.assert_not_called()
    unfused.assert_not_called()
    np.testing.assert_array_equal(result.real_coeffs, expected.real_coeffs)
    np.testing.assert_array_equal(result.interval_coeffs.lower, outputs[1])
    np.testing.assert_array_equal(result.interval_coeffs.upper, outputs[2])
