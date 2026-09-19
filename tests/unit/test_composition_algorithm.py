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
@pytest.mark.parametrize("algorithm", [None, "softplus_cheap"])
def test_softplus_cheap_quotient(dtype, compiled, algorithm):
    """Exact mathematical quotient of stored inputs, not rounded JAX softplus."""
    from mpmath import mp

    from jnp_bounds.primitive_enclosures import softplus_enclosure
    from tests._containment import ContainmentCheck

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
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    failures = []
    for zl, zh in ((-1.0, 1.0), (-0.02, 0.5), (0.0, 0.0), (0.2, 1.0), (-1.0, -0.2)):
        region = Interval(jnp.array([zl], dtype), jnp.array([zh], dtype))
        arithmetic = TaylorEnclosureArithmetic(2, region, composition_algorithm=algorithm)
        f = arithmetic.get_elementwise_fun(softplus_enclosure)
        if compiled:
            f = jax.jit(f)
        data = jnp.asarray(states, dtype)
        inner = MixedIntervalPolynomial.create(
            data[:, :2].T, Interval(data[:, 2][None], data[:, 3][None]), dim=1
        )
        out = f(inner, None)
        assert out.dtype == dtype
        out_lo, out_hi = map(np.asarray, (out.interval_coeffs.lower, out.interval_coeffs.upper))
        assert out.num_real_coeffs == 2 and out.num_interval_coeffs == 1
        assert np.all(np.isfinite(out.interval_coeffs.lower))
        lows, highs, truths = [], [], []
        with mp.workdps(140):
            for i, (c, g, al, ah) in enumerate(np.asarray(data).tolist()):
                c, g = mp.mpf(c), mp.mpf(g)
                s = 1 / (1 + mp.exp(-c))
                for a in (mp.mpf(al), mp.mpf(ah)):
                    for z in np.linspace(float(region.lower[0]), float(region.upper[0]), 25):
                        z = mp.mpf(float(z))
                        v = z * (g + a * z)
                        psi = (
                            (mp.log1p(mp.exp(c + v)) - mp.log1p(mp.exp(c)) - s * v) / z**2
                            if z
                            else s * (1 - s) * g * g / 2
                        )
                        truth = s * a + psi
                        lows.append(float(out_lo[0, i]))
                        highs.append(float(out_hi[0, i]))
                        truths.append(truth)
            try:
                # Check the whole region before raising: one earlier <=4-ULP
                # miss cannot hide a larger miss later in the batch.
                check.observe(
                    lows,
                    highs,
                    truths,
                    msg=f"{algorithm or 'standard'} quotient {dtype} Z=({zl},{zh}); "
                    "index=state*50+a_endpoint*25+z_index",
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


def test_softplus_cheap_dispatch_and_growth(monkeypatch):
    from jnp_bounds.primitive_enclosures import exp_enclosure, softplus_enclosure

    region = Interval(jnp.array([-1.0]), jnp.array([1.0]))
    standard = TaylorEnclosureArithmetic(2, region)
    cheap = TaylorEnclosureArithmetic(2, region, composition_algorithm="softplus_cheap")
    inner = MixedIntervalPolynomial.create(
        jnp.array([[0.3], [1.0]]), Interval(jnp.array([[512.0]]), jnp.array([[513.0]])), dim=1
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


def test_softplus_cheap_evaluates_one_elemental_enclosure(monkeypatch):
    from jnp_bounds import primitive_enclosures

    original = primitive_enclosures.softplus_enclosure
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(primitive_enclosures, "softplus_enclosure", counted)
    region = Interval(jnp.array([0.5]), jnp.array([1.0]))
    arithmetic = TaylorEnclosureArithmetic(2, region, composition_algorithm="softplus_cheap")
    inner = MixedIntervalPolynomial.create(
        jnp.array([[0.0], [1.0]]),
        Interval(jnp.array([[-2.0]]), jnp.array([[-2.0]])),
        dim=1,
    )
    supplied = Interval(jnp.array([-0.25]), jnp.array([0.25]))
    arithmetic.get_elementwise_fun(counted)(inner, supplied)
    assert calls == 1


@pytest.mark.parametrize("unsupported", ["degree", "dimension", "backend"])
def test_softplus_cheap_uses_standard_fallback(unsupported):
    from jnp_bounds.primitive_enclosures import softplus_enclosure

    if unsupported == "dimension":
        region = Interval(jnp.array([-1.0, -1.0]), jnp.array([1.0, 1.0]))
        arithmetic = TaylorEnclosureArithmetic(2, region, composition_algorithm="softplus_cheap")
        inner = MixedIntervalPolynomial.create(
            jnp.array([[0.0], [1.0], [0.0]]),
            Interval(jnp.zeros((3, 1)), jnp.zeros((3, 1))),
            dim=2,
        )
    else:
        region = Interval(jnp.array([-1.0]), jnp.array([1.0]))
        arithmetic = TaylorEnclosureArithmetic(
            3 if unsupported == "degree" else 2,
            region,
            composition_algorithm="softplus_cheap",
            composition_implementation="warp" if unsupported == "backend" else "jax",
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


def test_public_api_reaches_softplus_cheap(monkeypatch):
    from jnp_bounds import _softplus_composition as sc

    implementation = Mock(wraps=sc.compose_softplus_cheap)
    monkeypatch.setattr(sc, "compose_softplus_cheap", implementation)
    forward = lambda x: jax.nn.softplus(jax.nn.softplus(x))
    bound = autobounds.taylor_bounds(forward, 2, composition_algorithm="softplus_cheap")
    jax.jit(lambda x: bound(x, trust_region_size=jnp.array(1.0)))(jnp.array([0.3]))
    assert implementation.call_count >= 1


def _arithmetic(**kwargs: Any) -> TaylorEnclosureArithmetic:
    trust_region = Interval(jnp.zeros(1), jnp.ones(1))
    return TaylorEnclosureArithmetic(max_degree=2, trust_region=trust_region, **kwargs)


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
