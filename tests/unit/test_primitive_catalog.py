"""Provider catalog contracts: single-backend providers, defaults, selection, parameters."""

from functools import partial

import jax
import jax.extend as jex
import jax.numpy as jnp
import numpy as np
import pytest
from jax.interpreters import ad, mlir

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.autobounds import taylor_bounds
from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic
from jnp_bounds.jax_enclosures.composition.parts import parts
from jnp_bounds.jax_enclosures.primitives._scalar import native_coefficients
from jnp_bounds.jax_enclosures.protocols import (
    CompositionHooks,
    JaxEnclosureSpec,
    JaxImplementation,
)
from jnp_bounds.primitives import bindings, catalog, dispatch
from jnp_bounds.types import Interval, MixedIntervalPolynomial
from tests._helpers import polynomial


def scaled(center, region, *, scale):
    """f(x) = scale*x; its degree-1 enclosure is exact."""
    top = jnp.full_like(center, scale)
    return MixedIntervalPolynomial(
        jnp.expand_dims(scale * center, 0),
        ia.from_endpoints(top[None], top[None], like=region),
        dim=1,
    )


def negated(center, region, *, scale):
    return scaled(center, region, scale=-scale)


def _scaled_fixed(center, degree, *, scale, sign=1):
    return native_coefficients(lambda x: (sign * scale) * x, center, degree)


def _jax_only(enclosure, sign=1):
    return JaxImplementation(
        (JaxEnclosureSpec(1, enclosure, params=("scale",)),),
        CompositionHooks(partial(_scaled_fixed, sign=sign)),
    )


@pytest.fixture(scope="module", autouse=True)
def register_test_providers():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(catalog, "_providers", catalog._providers.copy())
        patch.setattr(catalog, "_defaults", catalog._defaults.copy())
        catalog.register(
            catalog.Provider("test_scale", "test/scale", jax=_jax_only(scaled)), default=True
        )
        catalog.register(
            catalog.Provider("test_scale", "test/negated", jax=_jax_only(negated, sign=-1))
        )
        yield


scale_p = jex.core.Primitive("test_scale")
scale_p.def_abstract_eval(lambda x: x)
bindings.register_primitive(scale_p, bindings.Binding("test_scale", (("scale", 2.0),)))


def _compose(params, providers=None):
    arithmetic = TaylorEnclosureArithmetic(
        1,
        Interval(-jnp.ones(1, jnp.float32), jnp.ones(1, jnp.float32)),
        composition_algorithm="generic",
        providers=providers,
    )
    inner = MixedIntervalPolynomial(
        jnp.full((1, 1), 0.5, jnp.float32),
        Interval(jnp.ones((1, 1), jnp.float32), jnp.ones((1, 1), jnp.float32)),
        dim=1,
    )
    return arithmetic.get_elementwise_fun("test_scale", params=params)(inner)


@pytest.mark.parametrize("provider,sign", [(None, 1.0), ("test/negated", -1.0)])
def test_parameters_and_provider_selection_reach_the_enclosure(provider, sign):
    providers = None if provider is None else {"test_scale": provider}
    result = _compose((("scale", 2.0),), providers)
    np.testing.assert_array_equal(result.real_coeffs, [[sign]])
    lower, upper = (np.asarray(x) for x in ia.endpoints(result.interval_coeffs))
    assert lower[0, 0] <= 2.0 * sign <= upper[0, 0]
    build = taylor_bounds(scale_p.bind, 1, composition_algorithm="generic", providers=providers, interval_representation="endpoints")
    public = jax.jit(build)(jnp.asarray([0.5], jnp.float32), trust_region_size=jnp.float32(2))
    jax.tree.map(np.testing.assert_array_equal, public.polynomial_enclosure, result)


@pytest.mark.parametrize("provider", [None, "test/negated"])
def test_registered_provider_inherits_nested_call_query_batching(provider):
    """A provider needs no interpreter or batch rule beyond its registration."""
    providers = None if provider is None else {"test_scale": provider}
    forward = jax.jit(jax.jit(scale_p.bind))
    centers = jnp.asarray([[0.5], [-0.25]], jnp.float32)
    width = jnp.float32(0.5)
    batch = jax.jit(
        taylor_bounds(
            forward, 1, composition_algorithm="generic", batched=True, providers=providers,
            interval_representation="endpoints",
        )
    )(centers, trust_region_size=width)
    single = taylor_bounds(forward, 1, composition_algorithm="generic", providers=providers, interval_representation="endpoints")
    references = [single(center, trust_region_size=width) for center in centers]
    expected = jax.tree.map(
        lambda *leaves: jnp.stack(leaves, axis=1),
        *(reference.polynomial_enclosure for reference in references),
    )
    jax.tree.map(np.testing.assert_array_equal, batch.polynomial_enclosure, expected)


def test_public_transform_freezes_graph_registrations_before_first_call(monkeypatch):
    monkeypatch.setattr(bindings, "_primitives", dict(bindings._primitives))
    primitive = jex.core.Primitive("late_test_scale")
    primitive.def_abstract_eval(lambda x: x)
    earlier = taylor_bounds(primitive.bind, 1, composition_algorithm="generic", interval_representation="endpoints")
    bindings.register_primitive(primitive, bindings.Binding("test_scale", (("scale", 2.0),)))
    later = taylor_bounds(primitive.bind, 1, composition_algorithm="generic", interval_representation="endpoints")
    center = jnp.asarray([0.5], jnp.float32)
    width = jnp.float32(0.5)
    with pytest.raises(NotImplementedError, match="No enclosure transfer rule for late_test_scale"):
        earlier(center, trust_region_size=width)
    actual = jax.jit(later)(center, trust_region_size=width)
    expected = taylor_bounds(scale_p.bind, 1, composition_algorithm="generic", interval_representation="endpoints")(
        center, trust_region_size=width
    )
    jax.tree.map(np.testing.assert_array_equal, actual, expected)


@pytest.mark.parametrize("params", [(), (("exponent", 2.0),), (("scale", 2.0), ("x", 1))])
def test_enclosure_parameters_must_match_exactly(params):
    with pytest.raises(NotImplementedError, match="parameters"):
        _compose(params)


def test_scalar_resolution_enforces_its_dtype():
    """A float32-only provider rejects float64 centers instead of computing in float64."""
    provider = catalog.Provider(
        "test_float32",
        "test/float32",
        jax=JaxImplementation(
            (JaxEnclosureSpec(1, scaled, dtypes=(np.float32,), params=("scale",)),),
            CompositionHooks(_scaled_fixed),
        ),
    )
    with pytest.raises(NotImplementedError, match="float64"):
        catalog.jax_enclosure(provider, 1, np.float64, (("scale", 2.0),))
    enclosure = catalog.jax_enclosure(provider, 1, np.float32, (("scale", 2.0),))
    center = np.float64(0.5)
    with pytest.raises(TypeError, match="expects float32, got float64"):
        enclosure(center, Interval(center, center))


def test_provider_results_preserve_declared_dimensions():
    def multivariate(center, region):
        coefficients = jnp.ones((3, *center.shape), center.dtype)
        top = ia.from_point(coefficients[1:], like=region)
        return MixedIntervalPolynomial(coefficients[:1], top, dim=2)

    provider = catalog.Provider(
        "test_multivariate",
        "test/multivariate",
        jax=JaxImplementation(
            (JaxEnclosureSpec(1, multivariate),),
            CompositionHooks(partial(native_coefficients, jnp.ones_like)),
        ),
    )
    enclosure = catalog.jax_enclosure(provider, 1, np.float32)
    center = jnp.asarray([0.5], jnp.float32)
    with pytest.raises(ValueError, match="dim=1"):
        enclosure(center, Interval(center, center))


@pytest.mark.parametrize("implementation", ["jax", "warp"])
def test_composition_rejects_input_dimension_mismatch(implementation):
    # The error precedes backend dispatch and needs no Warp launch.
    arithmetic = TaylorEnclosureArithmetic(
        2,
        Interval(-jnp.ones(1, jnp.float32), jnp.ones(1, jnp.float32)),
        composition_algorithm="generic",
        composition_implementation=implementation,
    )
    empty = jnp.empty((0, 1), jnp.float32)
    inner = MixedIntervalPolynomial(jnp.ones((3, 1), jnp.float32), Interval(empty, empty), dim=2)
    with pytest.raises(ValueError, match="dimension"):
        arithmetic.get_elementwise_fun("exp")(inner)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("degree", [1, 2, 3])
def test_pow_plan_distinguishes_real_cube_root_from_rounded_power(dtype, degree):
    from fractions import Fraction

    from jnp_bounds.primitive_constants import pow as source

    root = source.plan(1 / 3, "cbrt", degree, np.dtype(dtype))
    power = source.plan(float(dtype(1 / 3)), "pow", degree, np.dtype(dtype))
    assert root.kind == "cbrt" and root.domain == "sign_consistent"
    assert root.top == float(source.binomial(Fraction(1, 3), degree))
    assert power.kind == "general" and power.domain == "positive"


@pytest.mark.parametrize(
    "exponent,native,dtype,error,message",
    [
        (True, "pow", np.float32, TypeError, "real number"),
        (1j, "pow", np.float32, TypeError, "real number"),
        (np.nan, "pow", np.float32, ValueError, "finite"),
        (np.inf, "pow", np.float64, ValueError, "finite"),
        (0.5, "unknown", np.float32, ValueError, "Unknown native"),
        (0.25, "sqrt", np.float32, ValueError, "computes exponent"),
        (0.5, "rsqrt", np.float64, ValueError, "computes exponent"),
        (0.5, "cbrt", np.float64, ValueError, "computes exponent"),
        (1 / 3, "pow", np.float32, ValueError, "not representable"),
        (0.5, "pow", np.float16, TypeError, "float32 or float64"),
        (1e308, "pow", np.float64, NotImplementedError, "setup range"),
        (-1e308, "pow", np.float64, NotImplementedError, "setup range"),
        (100.0, "pow", np.float64, NotImplementedError, "series terms"),
        (1000.0, "pow", np.float32, NotImplementedError, "setup range"),
        (2000.0, "pow", np.float64, NotImplementedError, "setup range"),
    ],
)
def test_pow_plan_rejects_invalid_or_unsupported_parameters(
    exponent, native, dtype, error, message
):
    from jnp_bounds.primitive_constants import pow as source

    with pytest.raises(error, match=message):
        source.plan(exponent, native, 2, np.dtype(dtype))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pow_plan_cache_cannot_turn_boolean_into_integer_exponent(dtype):
    from jnp_bounds.primitive_constants import pow as source

    # bool compares equal to a float with the same value; cache lookup must
    # preserve their types so a warmed valid entry cannot bypass validation.
    source.plan(1.0, "pow", 2, np.dtype(dtype))
    with pytest.raises(TypeError, match="real number"):
        source.plan(True, "pow", 2, np.dtype(dtype))


def test_jax_only_provider_has_no_warp_route():
    with pytest.raises(NotImplementedError, match="No warp composition for test_scale"):
        TaylorEnclosureArithmetic(
            1,
            Interval(-jnp.ones(1), jnp.ones(1)),
            composition_algorithm="generic",
            composition_implementation="warp",
        ).get_elementwise_fun("test_scale", params=(("scale", 2.0),))(
            MixedIntervalPolynomial(
                jnp.zeros((1, 1)), Interval(jnp.ones((1, 1)), jnp.ones((1, 1))), dim=1
            )
        )


def test_registration_contracts():
    from dataclasses import replace

    log = catalog.get("log")
    for field, missing in (("path", None), ("candidates", ())):
        hooks = replace(log.jax.hooks, **{field: missing})
        invalid = replace(log, id="test/incomplete", jax=replace(log.jax, hooks=hooks))
        with pytest.raises(
            (TypeError, ValueError),
            match=r"/jax missing composition (hook path|candidate centered)",
        ):
            catalog.register(invalid)
    with pytest.raises(ValueError, match="implements no backend"):
        catalog.Provider("test_scale", "test/empty")
    with pytest.raises(ValueError, match="already registered"):
        catalog.register(catalog.Provider("test_scale", "test/scale", jax=_jax_only(scaled)))
    with pytest.raises(ValueError, match="Default provider already registered"):
        catalog.register(
            catalog.Provider("test_scale", "test/other", jax=_jax_only(scaled)), default=True
        )
    # The JAX-only default cannot be outgrown by a provider adding Warp.
    with pytest.raises(ValueError, match="cannot add a backend"):
        catalog.register(catalog.Provider("test_scale", "test/warp", warp=lambda: None))
    with pytest.raises(ValueError, match="Unknown provider"):
        catalog.providers({"test_scale": "test/missing"})
    assert catalog.providers({"test_scale": "test/negated"}) == (("test_scale", "test/negated"),)


def test_public_composite_matching_preserves_semantic_name(monkeypatch):
    """A primitive's semantic name must not inherit jit's display-name exemption."""
    monkeypatch.setattr(bindings, "_primitives", dict(bindings._primitives))
    monkeypatch.setattr(bindings, "_composites", list(bindings._composites))
    primitive = jex.core.Primitive("test_semantic_name")

    def native(x, *, name):
        return jnp.exp(x) if name == "exp" else -x

    primitive.def_impl(native)
    primitive.def_abstract_eval(lambda x, **params: x)
    monkeypatch.setitem(
        ad.primitive_jvps,
        primitive,
        lambda primals, tangents, **params: jax.jvp(
            lambda x: native(x, **params), primals, tangents
        ),
    )
    mlir.register_lowering(primitive, mlir.lower_fun(native, multiple_results=False))
    bindings.register_primitive(
        primitive,
        lambda eqn, _: (
            bindings.Binding("exp")
            if eqn.params["name"] == "exp"
            else bindings.Binding("test_scale", (("scale", -1.0),))
        ),
    )
    exponential = lambda x: primitive.bind(x, name="exp")
    bindings.register_composite(exponential, bindings.Binding("exp"))
    center = jnp.asarray([1.0], jnp.float32)
    for name in ("negative", "exp"):
        forward = lambda x: primitive.bind(x, name=name)
        value, derivative = jax.jvp(forward, (center,), (jnp.ones_like(center),))
        np.testing.assert_array_equal(jax.jit(forward)(center), value)
        build = taylor_bounds(forward, 1, composition_algorithm="generic", interval_representation="endpoints")
        for run in (build, jax.jit(build)):
            bounds = run(center, trust_region_size=jnp.float32(0.25))
            np.testing.assert_array_equal(bounds.polynomial_enclosure.real_coeffs[0], value)
            for endpoint in ia.endpoints(bounds(center)):
                np.testing.assert_array_equal(endpoint, value)
            if name == "negative":
                for endpoint in ia.endpoints(bounds.polynomial_enclosure.interval_coeffs):
                    np.testing.assert_array_equal(endpoint[0], derivative)


@pytest.fixture
def registered_quadratic(monkeypatch):
    """One honest opaque function and exact/wider quadratic enclosure providers."""
    monkeypatch.setattr(bindings, "_composites", list(bindings._composites))
    monkeypatch.setattr(catalog, "_providers", dict(catalog._providers))
    monkeypatch.setattr(catalog, "_defaults", dict(catalog._defaults))

    @jax.custom_jvp
    def opaque(scale, x):
        return scale * (x * x)

    @opaque.defjvp
    def opaque_jvp(primals, tangents):
        scale, x = primals
        dscale, dx = tangents
        return opaque(scale, x), dscale * (x * x) + scale * (2 * x * dx)

    def enclosure(center, region, *, scale, slack=0.0):
        fixed = jnp.stack((scale * (center * center), scale * (2 * center)))
        top = jnp.full_like(center, scale)[None]
        return MixedIntervalPolynomial(
            fixed, ia.from_endpoints(top - slack, top + slack, like=region), dim=1
        )

    def fixed(center, degree, *, scale):
        return native_coefficients(lambda x: opaque(scale, x), center, degree)

    calls = []
    for provider, slack in (("exact", 0.0), ("wider", 0.25)):

        def selected(center, region, *, scale, provider=provider, slack=slack):
            calls.append(provider)
            return enclosure(center, region, scale=scale, slack=slack)

        catalog.register(
            catalog.Provider(
                "test_quadratic",
                "test/" + provider,
                jax=JaxImplementation(
                    (JaxEnclosureSpec(2, selected, params=("scale",)),), CompositionHooks(fixed)
                ),
            ),
            default=provider == "exact",
        )

    def register(function, scale):
        bindings.register_composite(
            function, bindings.Binding("test_quadratic", (("scale", scale),))
        )

    return opaque, register, calls


def _check_native_quadratic(bounds, forward, center):
    """Reference is native float32 JAX forward/JVP, including its rounded AD."""
    value, derivative = jax.jvp(forward, (center,), (jnp.ones_like(center),))
    np.testing.assert_array_equal(
        bounds.polynomial_enclosure.real_coeffs[:2], jnp.stack((value, derivative))
    )
    np.testing.assert_array_equal(jax.jacfwd(forward)(center), jnp.diag(derivative))
    for endpoint in ia.endpoints(bounds(center)):
        np.testing.assert_array_equal(endpoint, value)


@pytest.mark.parametrize("wrapper", [lambda f: f, jax.jit], ids=["direct", "jit"])
def test_registered_captured_composite_uses_selected_provider(registered_quadratic, wrapper):
    opaque, register, calls = registered_quadratic
    captured = jnp.asarray([1.5], jnp.float32)
    forward = lambda x: opaque(captured, x)
    register(forward, 1.5)
    center = jnp.asarray([0.25], jnp.float32)
    np.testing.assert_array_equal(jax.jit(wrapper(forward))(center), forward(center))
    build = taylor_bounds(
        wrapper(forward),
        2,
        composition_algorithm="generic",
        providers={"test_quadratic": "test/wider"},
        interval_representation="endpoints",
    )
    for run in (build, jax.jit(build)):
        calls.clear()
        bounds = run(center, trust_region_size=jnp.float32(0.25))
        assert calls and set(calls) == {"wider"}
        _check_native_quadratic(bounds, forward, center)
        lower, upper = ia.endpoints(bounds.polynomial_enclosure.interval_coeffs)
        assert np.all(np.asarray(lower) <= 1.5)
        assert np.all(np.asarray(upper) >= 1.5)
        assert np.any(np.asarray(lower) < np.asarray(upper))


def test_checkpoint_rejects_opaque_derivatives_without_selecting_provider(registered_quadratic):
    """Retraced opaque JVP thunks have no established equivalence contract."""
    opaque, register, calls = registered_quadratic
    captured = jnp.asarray([1.5], jnp.float32)
    forward = lambda x: opaque(captured, x)
    register(forward, 1.5)
    center = jnp.asarray([0.25], jnp.float32)
    for function in (forward, lambda x: forward(x), lambda x: 2 * forward(x)):
        checkpointed = jax.checkpoint(function)
        native = jax.jvp(function, (center,), (jnp.ones_like(center),))
        actual = jax.jvp(checkpointed, (center,), (jnp.ones_like(center),))
        jax.tree.map(np.testing.assert_array_equal, actual, native)
        np.testing.assert_array_equal(jax.jit(checkpointed)(center), native[0])
        calls.clear()
        with pytest.raises(NotImplementedError, match="custom derivative"):
            taylor_bounds(checkpointed, 2, composition_algorithm="generic", interval_representation="endpoints")(
                center, trust_region_size=jnp.float32(0.25)
            )
        assert not calls


@pytest.mark.parametrize(
    "wrapper", [lambda f: f, jax.jit, jax.checkpoint], ids=["direct", "jit", "remat"]
)
def test_captured_composite_does_not_match_other_captures_or_runtime_parameters(
    registered_quadratic, wrapper
):
    opaque, register, calls = registered_quadratic
    captured = jnp.asarray([1.5], jnp.float32)
    register(lambda x: opaque(captured, x), 1.5)
    center = jnp.asarray([0.25], jnp.float32)
    different = jnp.asarray([2.0], jnp.float32)
    functions = (
        (lambda x: opaque(different, x), (center,)),
        (opaque, (captured, center)),
    )
    for forward, args in functions:
        calls.clear()
        with pytest.raises(NotImplementedError, match="custom derivative"):
            taylor_bounds(wrapper(forward), 2, composition_algorithm="generic", interval_representation="endpoints")(
                *args, trust_region_size=jnp.float32(0.25)
            )
        assert not calls


def test_composite_capture_provenance_crosses_nested_call_outputs(registered_quadratic):
    _, register, calls = registered_quadratic
    captured = jnp.asarray([[1.5]], jnp.float32)
    flat = captured.reshape((1,))
    reference = lambda x: flat * (x * x)
    register(reference, 1.5)
    reshape = jax.jit(lambda c: c.reshape((1,)))
    checkpointed = jax.checkpoint(lambda c, x: c * (x * x))
    network = lambda c, x: checkpointed(reshape(c), x)
    center = jnp.asarray([0.25], jnp.float32)
    for runtime in (False, True):
        function = network if runtime else lambda x: network(captured, x)
        args = (captured, center) if runtime else (center,)
        build = taylor_bounds(
            function, 2, composition_algorithm="generic", providers={"test_quadratic": "test/wider"},
            interval_representation="endpoints",
        )
        for run in (build, jax.jit(build)):
            calls.clear()
            bounds = run(*args, trust_region_size=jnp.float32(0.25))
            assert set(calls) == (set() if runtime else {"wider"})
            _check_native_quadratic(bounds, reference, center)


@pytest.mark.parametrize("batched", [False, True])
def test_registered_literal_prefix_composite_uses_whole_provider(registered_quadratic, batched):
    opaque, register, calls = registered_quadratic

    def forward(x):
        return jnp.exp(jnp.float32(1.0)) * opaque(jnp.float32(1.0), x)

    register(forward, float(jnp.exp(jnp.float32(1.0))))
    centers = jnp.asarray([[0.25], [-0.5]], jnp.float32)
    centers = centers if batched else centers[0]
    for function in (forward, jax.jit(forward)):
        build = taylor_bounds(function, 2, composition_algorithm="generic", batched=batched, interval_representation="endpoints")
        for run in (build, jax.jit(build)):
            calls.clear()
            bounds = run(centers, trust_region_size=jnp.float32(0.25))
            assert calls and set(calls) == {"exact"}
            if batched:
                expected = jax.vmap(
                    lambda x: jnp.stack(jax.jvp(forward, (x,), (jnp.ones_like(x),)))
                )(centers)
                np.testing.assert_array_equal(
                    bounds.polynomial_enclosure.real_coeffs, jnp.moveaxis(expected, 1, 0)
                )
                for endpoint in ia.endpoints(bounds(centers)):
                    np.testing.assert_array_equal(endpoint, jax.vmap(forward)(centers))
            else:
                _check_native_quadratic(bounds, forward, centers)


@pytest.mark.parametrize("algorithm", ["generic", "specialized"])
@pytest.mark.parametrize("exponent", [0, 2, 5])
def test_high_degree_ipow_composition(algorithm, exponent):
    from unittest.mock import patch

    from jnp_bounds.primitives import dispatch

    center = jnp.array([1.0], jnp.float32)
    X = Interval(-center / 2, center / 2)
    empty = jnp.empty((0, 1), center.dtype)
    P = MixedIntervalPolynomial(jnp.stack([center, center]), Interval(empty, empty), dim=1)
    params = (("exponent", exponent),)
    plan = dispatch.plan("ipow", P, dispatch.Selection(4, 1, algorithm), params)
    Y = Interval(center, center * 1.25)
    result, image = plan.composition.jax(P, X, Y)
    assert result.degree <= 4
    expected_image = ia.power(Y, exponent)
    jax.tree.map(np.testing.assert_array_equal, image, expected_image)
    forward = lambda x: jax.lax.integer_pow(x, exponent)
    build = taylor_bounds(forward, 4, composition_algorithm=algorithm, interval_representation="endpoints")
    with patch.object(dispatch, "plan", wraps=dispatch.plan) as planner:
        bound = build(center, trust_region_size=jnp.float32(1))
    (call,) = planner.call_args_list
    assert call.args[0] == "ipow" and call.args[3] == params
    for x in (center / 2, center, center * 1.5):
        lo, hi = ia.endpoints(bound(x))
        assert jnp.all(lo <= forward(x)) and jnp.all(forward(x) <= hi)


def test_degree_four_integer_power_accepts_partly_fixed_top_degree():
    box = Interval(-jnp.ones(2, jnp.float32) / 2, jnp.ones(2, jnp.float32) / 2)
    fixed = jnp.zeros(12, jnp.float32).at[0].set(2)
    top = jnp.ones(3, jnp.float32)
    inner = MixedIntervalPolynomial(fixed, Interval(-top, top), dim=2)
    compose = TaylorEnclosureArithmetic(4, box, composition_algorithm="specialized")
    result = compose.get_elementwise_fun("ipow", params=(("exponent", 1),))(inner)
    jax.tree.map(np.testing.assert_array_equal, result, inner)


@pytest.mark.parametrize("params", [(), (("exponent", -1),), (("unrelated", 2),)])
def test_high_degree_ipow_rejects_unsupported_parameters(params):
    from jnp_bounds.primitives import dispatch

    empty = jnp.empty((0,), jnp.float32)
    P = MixedIntervalPolynomial(jnp.ones(2, jnp.float32), Interval(empty, empty), dim=1)
    with pytest.raises(NotImplementedError, match="degree-4"):
        dispatch.plan("ipow", P, dispatch.Selection(4, 1, "specialized"), params)


def test_parts_applies_supplied_range_once_and_reuses_extents(monkeypatch):
    inner = polynomial([3, 5, 2], [8, 1, -1], [8, 2, 0], 2)
    region = Interval(jnp.array([-1.0, -0.5]), jnp.array([0.75, 0.25]))
    supplied = Interval(jnp.array(2.0), jnp.array(6.0))
    natural = parts(inner, region, None, degree=2, specialized=True)
    intersections = []
    intersect = ia.intersect

    def count(left, right):
        intersections.append((left, right))
        return intersect(left, right)

    monkeypatch.setattr(ia, "intersect", count)
    prepared = parts(inner, region, supplied, degree=2, specialized=True)
    assert len(intersections) == 1
    np.testing.assert_array_equal(ia.endpoints(prepared.V), ia.endpoints(natural.V))
    np.testing.assert_array_equal(ia.endpoints(prepared.a), ia.endpoints(natural.a))
    np.testing.assert_array_equal(
        ia.endpoints(prepared.U), ia.endpoints(intersect(natural.U, supplied))
    )
    np.testing.assert_array_equal(prepared.weights, [0.0625, 0.125, 0.25])


@pytest.mark.parametrize(
    "degree,stored,expected_fixed,expected_top",
    [
        (2, [3], [3, 0], [0]),
        (2, [3, 5], [3, 5], [0]),
        (2, [3, 5, 8], [3, 5], [8]),
        (3, [3, 5], [3, 5, 0], [0]),
        (3, [3, 5, 8, 13], [3, 5, 8], [13]),
    ],
)
def test_parts_normalizes_fixed_rows_without_changing_stored_plan_key(
    degree, stored, expected_fixed, expected_top
):
    inner = polynomial(stored, [], [], 1)
    region = Interval(jnp.array([-1.0]), jnp.array([1.0]))
    plan = dispatch.plan("softplus", inner, dispatch.Selection(degree, 1, "specialized"))
    assert plan.composition.stored == (len(stored), 0)
    prepared = parts(inner, region, None, degree=degree, specialized=True)
    np.testing.assert_array_equal(prepared.inner.real_coeffs, expected_fixed)
    np.testing.assert_array_equal(ia.lower(prepared.a), expected_top)
    np.testing.assert_array_equal(ia.upper(prepared.a), expected_top)


def test_static_plan_canonicalizes_parameters_and_layout():
    inner = polynomial([2, 0.05], [0.01], [0.02], 1)
    selection = dispatch.Selection(2, 1, "specialized")
    params = (("native", "pow"), ("exponent", 0.5))
    a = dispatch.plan("pow", inner, selection, params)
    b = dispatch.plan("pow", inner, selection, params[::-1])
    assert a == b and a.composition.jax is b.composition.jax
    assert a.composition.stored == (2, 1)
