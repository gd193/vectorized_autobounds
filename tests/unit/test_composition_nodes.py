"""Contract and native-reference tests for the JAX composition dataflow."""

from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.jax_enclosures.composition import _bind, nodes
from jnp_bounds.jax_enclosures.composition.parts import parts
from jnp_bounds.primitives import catalog, dispatch
from jnp_bounds.types import Interval, MidpointRadius, MixedIntervalPolynomial, ScalarRadius
from tests._containment import ContainmentCheck


@pytest.fixture(autouse=True)
def enable_x64():
    with jax.enable_x64():
        yield


def polynomial(real, lower, upper, dim):
    return MixedIntervalPolynomial.create(
        jnp.asarray(real, jnp.float64),
        Interval(jnp.asarray(lower, jnp.float64), jnp.asarray(upper, jnp.float64)),
        dim=dim,
    )


def test_parts_applies_supplied_range_once_and_reuses_extents(monkeypatch):
    inner = polynomial([3, 5, 2], [8, 1, -1], [8, 2, 0], 2)
    region = Interval(jnp.array([-1.0, -0.5]), jnp.array([0.75, 0.25]))
    supplied = Interval(jnp.array(2.0), jnp.array(6.0))
    natural = parts(inner, region, None, degree=2, transfer="path")
    intersections = []
    intersect = ia.intersect

    def count(left, right):
        intersections.append((left, right))
        return intersect(left, right)

    monkeypatch.setattr(ia, "intersect", count)
    prepared = parts(inner, region, supplied, degree=2, transfer="path")
    assert len(intersections) == 1
    np.testing.assert_array_equal(ia.endpoints(prepared.V), ia.endpoints(natural.V))
    np.testing.assert_array_equal(ia.endpoints(prepared.a), ia.endpoints(natural.a))
    np.testing.assert_array_equal(
        ia.endpoints(prepared.U), ia.endpoints(intersect(natural.U, supplied))
    )
    np.testing.assert_array_equal(prepared.weights, [0.25, 0.5, 1.0])


def test_select_uses_strict_weighted_whole_box_and_rejects_nonfinite():
    # The first finite candidate widens the heavily weighted first coefficient
    # but narrows the combined score. The next candidate ties in lane 0 and is
    # nonfinite in lane 1. Lane 2 has no finite candidate.
    base = Interval(jnp.zeros((2, 3)), jnp.array([[2.0, jnp.nan, 2.0], [8.0, 8.0, 8.0]]))
    candidate = Interval(jnp.zeros((2, 3)), jnp.array([[3.0, 3.0, jnp.nan], [2.0, 2.0, 2.0]]))
    tie = Interval(jnp.ones((2, 3)), jnp.array([[4.0, jnp.inf, jnp.nan], [3.0, 3.0, 3.0]]))
    selected = nodes.select(base, candidate, tie, region=jnp.array([[1.0], [0.5]]))
    np.testing.assert_array_equal(selected.lower, jnp.zeros((2, 3)))
    np.testing.assert_array_equal(selected.upper, [[3, 3, 2], [2, 2, 8]])


def test_static_plan_canonicalizes_parameters_and_layout():
    inner = polynomial([2, 0.05], [0.01], [0.02], 1)
    selection = dispatch.Selection(2, 1, "specialized")
    params = (("native", "pow"), ("exponent", 0.5))
    a = dispatch.plan("pow", inner, selection, params, supplied_range=True, image=True)
    b = dispatch.plan("pow", inner, selection, params[::-1], supplied_range=True, image=True)
    provider = catalog.get("pow")
    assert a == b and _bind(a, provider) is _bind(b, provider)
    assert a.stored == (2, 1) and a.base == "centered"
    assert a.image and a.supplied_range
    assert a.candidates == ("inverse_map", "endpoint_curvature")


@pytest.mark.parametrize(
    "primitive,dim,params,function",
    [
        ("softplus", 1, (), jax.nn.softplus),
        ("softplus", 2, (), jax.nn.softplus),
        ("log", 1, (), jnp.log),
        ("pow", 1, (("exponent", -1.0), ("native", "pow")), lambda x: x**-1.0),
        ("pow", 1, (("exponent", 0.5), ("native", "pow")), jnp.sqrt),
    ],
)
def test_candidate_boxes_enclose_native_function(primitive, dim, params, function):
    count = dim * (dim + 1) // 2
    inner = polynomial([2, *([0.2] * dim)], [0.01] * count, [0.02] * count, dim)
    region = Interval(jnp.full(dim, -0.25), jnp.full(dim, 0.25))
    plan = dispatch.plan(primitive, inner, dispatch.Selection(2, dim, "specialized"), params)
    _, hooks, enclose, params, centered, candidates = _bind(plan, catalog.get(primitive))
    prepared = parts(
        inner, region, None, degree=2, transfer=plan.base, endpoints=plan.layout == "padded"
    )
    native = hooks.fixed(prepared.c, 2, **params)
    real = nodes.fixed(native, prepared, 2)
    match plan.base:
        case "path":
            base = nodes.path(hooks.path, enclose, prepared, native, real)
        case "centered":
            base, _ = nodes.centered(centered, prepared, native, real)
        case "reciprocal":
            base = nodes.reciprocal(
                prepared, hooks.reciprocal_valid(prepared, native, real, **params)
            )
    points = jnp.asarray(list(product((-0.25, -0.1, 0, 0.1, 0.25), repeat=dim)))
    inner_values = jax.vmap(lambda z: ipoly.eval(inner, z))(points)
    check = ContainmentCheck(dtype=np.float64, ulp_tolerance=4)
    for candidate in candidates:
        top = candidate(prepared, enclose, native, real, base, **params)
        assert np.all(nodes.finite(top)), candidate.__name__
        enclosure = MixedIntervalPolynomial.create(real, top, dim=dim)
        output = jax.vmap(lambda z: ipoly.eval(enclosure, z))(points)
        for actual in ia.endpoints(inner_values):
            check.observe(*ia.endpoints(output), function(actual), msg=candidate.__name__)
    check.finish()


def test_centered_log_can_enclose_a_positive_input_with_a_crossing_linear_path():
    from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic

    inner = polynomial([0.3, 1], [1], [1], 1)
    region = Interval(jnp.array([-1.0]), jnp.array([1.0]))
    supplied = Interval(jnp.asarray(0.04999), jnp.asarray(2.30001))
    arithmetic = TaylorEnclosureArithmetic(2, region, composition_algorithm="specialized")
    result = arithmetic.get_elementwise_fun("log", return_intermediate=True)(inner, supplied)
    assert np.all(nodes.finite(result.enclosure.interval_coeffs))
    np.testing.assert_array_equal(
        result.enclosure.real_coeffs, jnp.stack((jnp.log(0.3), 1 / jnp.asarray(0.3)))
    )
    grid = jnp.linspace(-1, 1, 33)[:, None]
    output = jax.vmap(lambda z: ipoly.eval(result.enclosure, z))(grid)
    truth = jnp.log(0.3 + grid[:, 0] + grid[:, 0] ** 2)
    check = ContainmentCheck(dtype=np.float64, ulp_tolerance=4)
    check.observe(*ia.endpoints(output), truth, msg="centered log")
    check.finish()


@pytest.mark.parametrize(
    "primitive,degree,dim,algorithm,params,axis",
    [
        ("sin", 2, 1, "specialized", (), -1),
        ("cos", 2, 2, "specialized", (), -1),
        ("tanh", 2, 3, "specialized", (), -1),
        ("sigmoid", 2, 1, "specialized", (), -1),
        ("swish", 2, 2, "specialized", (), None),
        ("gelu", 2, 3, "specialized", (), None),
        ("softplus", 2, 1, "specialized", (), -1),
        ("softplus", 2, 2, "specialized", (), None),
        ("softplus", 2, 1, "generic", (), -1),
        ("exp", 2, 2, "specialized", (), -1),
        ("log", 2, 1, "specialized", (), -1),
        ("ipow", 2, 2, "specialized", (("exponent", 2),), -1),
        ("pow", 2, 1, "specialized", (("exponent", -1.0), ("native", "pow")), -1),
        ("softplus", 3, 1, "specialized", (), None),
    ],
)
@pytest.mark.parametrize("representation", [MidpointRadius, ScalarRadius])
@pytest.mark.parametrize("with_range", [False, True])
def test_composition_preserves_storage(
    primitive, degree, dim, algorithm, params, axis, representation, with_range
):
    from math import comb

    from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic

    fixed = comb(dim + degree - 1, dim)
    count = comb(dim + degree - 1, dim - 1)
    features = 3
    scalar = jnp.array([1.0, 1.5, 2.0], dtype=jnp.float64)
    real = jnp.full((fixed, features), 0.15).at[0].set(scalar)
    a = ia.from_endpoints(
        jnp.full((count, features), 0.02),
        jnp.full((count, features), 0.05),
        like=representation,
    )
    region = ia.from_endpoints(jnp.full(dim, -0.25), jnp.full(dim, 0.25), like=MidpointRadius)
    if representation is ScalarRadius:
        region = ia.scalar_radius_compact(region, vector_axis=None)
    inner = MixedIntervalPolynomial.create(real, a, dim=dim)
    arithmetic = TaylorEnclosureArithmetic(degree, region, composition_algorithm=algorithm)
    supplied = Interval(jnp.asarray(0.5), jnp.asarray(2.5)) if with_range else None
    result = arithmetic.get_elementwise_fun(primitive, params=params)(inner, supplied)
    out = result.interval_coeffs
    assert type(out) is representation
    assert out.shape == (count, features)
    if representation is ScalarRadius:
        assert out.vector_axis == axis
        assert out.radius.shape == (count, features if axis is None else 1)
    else:
        assert out.radius.shape == (count, features)


@pytest.mark.parametrize("degree,dim", [(1, 1), (3, 2), (4, 1)])
def test_specialized_parts_rejects_unsupported_degree_and_dimension(degree, dim):
    inner = polynomial([2, *([0.1] * dim)], [], [], dim)
    region = Interval(jnp.full(dim, -0.25), jnp.full(dim, 0.25))
    with pytest.raises(ValueError, match="Specialized parts"):
        parts(inner, region, None, degree=degree, transfer="path")


@pytest.mark.parametrize("inconsistent", ["image", "range"])
def test_compose_checks_plan_options(inconsistent):
    from jnp_bounds.jax_enclosures.composition import compose

    inner = polynomial([2, 0.1], [0.01], [0.02], 1)
    provider = catalog.get("exp")
    region = Interval(jnp.array([-0.25]), jnp.array([0.25]))
    plan = dispatch.plan(
        "exp",
        inner,
        dispatch.Selection(2, 1, "specialized"),
        image=inconsistent == "image",
        supplied_range=inconsistent == "range",
    )
    with pytest.raises(AssertionError):
        compose(plan, provider, inner, region, None, image=False)


def test_log_centered_candidate_shares_fixed_coefficient_guard():
    from jnp_bounds.jax_enclosures.primitives.log import _centered_candidate

    inner = polynomial([2, 0.2], [0.01], [0.02], 1)
    region = Interval(jnp.array([-0.25]), jnp.array([0.25]))
    prepared = parts(inner, region, None, degree=2, transfer="path", endpoints=True)
    native = jnp.array([jnp.log(2.0), 0.5])
    real = nodes.fixed(native, prepared, 2)
    assert bool(jnp.all(nodes.finite(_centered_candidate(prepared, None, native, real, None))))
    bad_real = real.at[1].set(jnp.inf)
    masked = _centered_candidate(prepared, None, native, bad_real, None)
    assert bool(jnp.all(jnp.isnan(ia.lower(masked))))


def test_power_candidates_respect_centered_curvature_guard(monkeypatch):
    from dataclasses import replace

    from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic

    source = catalog.get("pow")

    def centered(**params):
        hooks = source.jax.hooks.centered(**params)

        def ratios(c, U):
            _, secant = hooks.ratios(c, U)
            return ia.from_point(jnp.full_like(c, jnp.nan)), secant

        return replace(hooks, ratios=ratios)

    def candidate(prepared, *args, **params):
        return ia.from_point(jnp.zeros_like(prepared.a.lower))

    hooks = replace(
        source.jax.hooks,
        centered=centered,
        candidates=tuple((name, candidate) for name, _ in source.jax.hooks.candidates),
    )
    provider = replace(source, id="test/pow-curve", jax=replace(source.jax, hooks=hooks))
    monkeypatch.setattr(catalog, "_providers", dict(catalog._providers))
    catalog.register(provider)
    inner = polynomial([2, 0.2], [0.01], [0.02], 1)
    region = Interval(jnp.array([-0.25]), jnp.array([0.25]))
    arithmetic = TaylorEnclosureArithmetic(
        2,
        region,
        composition_algorithm="specialized",
        providers={"pow": provider.id},
    )
    out = arithmetic.get_elementwise_fun("pow", params=(("exponent", 0.5), ("native", "pow")))(
        inner
    )
    assert bool(jnp.all(jnp.isnan(ia.lower(out.interval_coeffs))))
