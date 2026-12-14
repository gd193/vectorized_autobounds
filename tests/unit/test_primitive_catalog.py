"""Native provider registration, graph bindings, and composition planning."""

from dataclasses import replace

import jax
import jax.extend as jex
import jax.numpy as jnp
import numpy as np
import pytest
from jax.interpreters import ad, mlir

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.autobounds import taylor_bounds
from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic
from jnp_bounds.primitives import bindings, dispatch, registry
from jnp_bounds.primitives.registry import NativeTarget, ProviderSpec, RuleSpec
from jnp_bounds.runtime.compose import scalar_enclosure
from jnp_bounds.types import Interval, MixedIntervalPolynomial
from tests._helpers import polynomial


@pytest.fixture
def provider_specs(monkeypatch):
    monkeypatch.setattr(registry, "_providers", registry._providers.copy())
    monkeypatch.setattr(registry, "_defaults", registry._defaults.copy())
    ipow = registry.get("ipow")
    default = replace(ipow, primitive="test_power", id="test/default")
    alternate = replace(default, id="test/alternate")
    registry.register(default, default=True)
    registry.register(alternate)
    return default, alternate


@pytest.fixture
def square_primitive(monkeypatch, provider_specs):
    monkeypatch.setattr(bindings, "_primitives", dict(bindings._primitives))
    primitive = jex.core.Primitive("test_square")
    primitive.def_abstract_eval(lambda x: x)
    bindings.register_primitive(primitive, bindings.Binding("test_power", (("exponent", 2),)))
    return primitive


def test_registration_contracts(provider_specs):
    default, alternate = provider_specs
    assert isinstance(default, ProviderSpec)
    assert "test_power" in registry.primitives()
    assert registry.get("test_power") is default
    assert registry.get("test_power", alternate.id) is alternate
    assert registry.select("test_power", ()) is default

    selection = registry.providers({"test_power": alternate.id, "exp": "exp"})
    assert selection == (("exp", "exp"), ("test_power", alternate.id))
    assert registry.select("test_power", selection) is alternate
    with pytest.raises(ValueError, match="Unknown native provider"):
        registry.providers({"test_power": "test/missing"})
    with pytest.raises(NotImplementedError, match="No native provider"):
        registry.get("test_power", "test/missing")
    with pytest.raises(ValueError, match="already registered"):
        registry.register(default)
    with pytest.raises(ValueError, match="Default native provider already registered"):
        registry.register(replace(default, id="test/another"), default=True)
    with pytest.raises(ValueError, match="primitive and an id"):
        registry.register(replace(default, id=""))


@pytest.mark.parametrize(
    "algorithm,dim,dtype,expected",
    [
        ("specialized", 1, np.float32, "SharpScalar"),
        ("specialized", 2, np.float32, "Path"),
        ("specialized", 1, np.float64, "Path"),
        ("generic", 1, np.float32, "Generic"),
    ],
)
def test_select_target_resolves_first_applicable_rule(algorithm, dim, dtype, expected):
    provider = registry.get("sin", "sin/sharp")
    assert all(isinstance(rule, RuleSpec) for rule in provider.rules)
    target = registry.select_target(
        "sin", algorithm, (), dim=dim, degree=2, dtype=dtype, provider=provider.id
    )
    assert isinstance(target, NativeTarget)
    assert target.provider_id == provider.id
    assert target.algorithm_name == expected
    assert target.prim_cpp == (
        provider.sharp_prim_cpp if expected == "SharpScalar" else provider.prim_cpp
    )


@pytest.mark.parametrize("provider", [None, "test/alternate"])
def test_parameters_and_provider_selection_reach_native_enclosures(provider_specs, provider):
    center = jnp.asarray([0.5], jnp.float32)
    region = Interval(center - 0.125, center + 0.125)
    offset = Interval(jnp.asarray([-0.125], center.dtype), jnp.asarray([0.125], center.dtype))
    inner = MixedIntervalPolynomial(
        jnp.stack((center, jnp.ones_like(center))),
        Interval(jnp.empty((0, 1), center.dtype), jnp.empty((0, 1), center.dtype)),
        dim=1,
    )
    params = (("exponent", 2),)
    providers = registry.providers({"test_power": provider} if provider else {})
    plan = dispatch.plan(
        "test_power", inner, dispatch.Selection(2, 1, "generic", providers), params
    )
    assert plan.target.provider_id == (provider or provider_specs[0].id)
    assert plan.stored == (2, 0)
    composed, image = plan.launch(inner, offset, None)
    standalone = scalar_enclosure(
        "test_power", center, region, degree=2, provider=provider, params=params
    )
    assert image is None
    for result in (composed, standalone):
        np.testing.assert_array_equal(result.real_coeffs, [[0.25], [1]])
        lower, upper = ia.endpoints(result.interval_coeffs)
        assert np.all(lower <= 1) and np.all(upper >= 1)


@pytest.mark.parametrize("provider", [None, "test/alternate"])
def test_registered_provider_inherits_nested_call_query_batching(square_primitive, provider):
    providers = None if provider is None else {"test_power": provider}
    forward = jax.jit(jax.jit(square_primitive.bind))
    centers = jnp.asarray([[0.5], [-0.25]], jnp.float32)
    width = jnp.float32(0.5)
    options = {
        "composition_algorithm": "generic",
        "providers": providers,
        "interval_representation": "endpoints",
    }
    batch = jax.jit(taylor_bounds(forward, 2, batched=True, **options))(
        centers, trust_region_size=width
    )
    single = taylor_bounds(forward, 2, **options)
    references = [single(center, trust_region_size=width) for center in centers]
    expected = jax.tree.map(
        lambda *leaves: jnp.stack(leaves, axis=1),
        *(reference.polynomial_enclosure for reference in references),
    )
    jax.tree.map(np.testing.assert_array_equal, batch.polynomial_enclosure, expected)


def test_public_transform_freezes_graph_registrations_before_first_call(monkeypatch):
    monkeypatch.setattr(bindings, "_primitives", dict(bindings._primitives))
    primitive = jex.core.Primitive("late_test_square")
    primitive.def_abstract_eval(lambda x: x)
    options = {"composition_algorithm": "generic", "interval_representation": "endpoints"}
    earlier = taylor_bounds(primitive.bind, 2, **options)
    bindings.register_primitive(primitive, bindings.Binding("ipow", (("exponent", 2),)))
    later = taylor_bounds(primitive.bind, 2, **options)
    center = jnp.asarray([0.5], jnp.float32)
    width = jnp.float32(0.5)
    with pytest.raises(
        NotImplementedError, match="No enclosure transfer rule for late_test_square"
    ):
        earlier(center, trust_region_size=width)
    actual = jax.jit(later)(center, trust_region_size=width)
    expected = taylor_bounds(jnp.square, 2, **options)(center, trust_region_size=width)
    jax.tree.map(np.testing.assert_array_equal, actual, expected)


@pytest.mark.parametrize("params", [(), (("scale", 2.0),), (("exponent", 2), ("x", 1))])
def test_enclosure_parameters_must_match_exactly(params):
    inner = polynomial([0.5, 1], [], [], 1)
    with pytest.raises(NotImplementedError, match="parameters"):
        dispatch.plan("ipow", inner, dispatch.Selection(2, 1, "generic"), params)


def test_scalar_enclosure_rejects_mismatched_dtype():
    center = jnp.asarray([0.5], jnp.float32)
    with jax.enable_x64(True), pytest.raises(TypeError, match="share a dtype"):
        endpoints = center.astype(jnp.float64)
        scalar_enclosure("exp", center, Interval(endpoints, endpoints), degree=2)


def test_composition_rejects_input_dimension_mismatch():
    arithmetic = TaylorEnclosureArithmetic(
        2,
        Interval(-jnp.ones(1, jnp.float32), jnp.ones(1, jnp.float32)),
        composition_algorithm="generic",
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


def test_public_composite_matching_preserves_semantic_name(monkeypatch):
    """A primitive's semantic name must not inherit jit's display-name exemption."""
    monkeypatch.setattr(bindings, "_primitives", dict(bindings._primitives))
    monkeypatch.setattr(bindings, "_composites", list(bindings._composites))
    primitive = jex.core.Primitive("test_semantic_name")

    def native(x, *, name):
        return jnp.exp(x) if name == "exp" else jax.lax.integer_pow(x, -1)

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
            else bindings.Binding("ipow", (("exponent", -1),))
        ),
    )
    exponential = lambda x: primitive.bind(x, name="exp")
    bindings.register_composite(exponential, bindings.Binding("exp"))
    center = jnp.asarray([1.0], jnp.float32)
    for name in ("reciprocal", "exp"):
        forward = lambda x: primitive.bind(x, name=name)
        value, derivative = jax.jvp(forward, (center,), (jnp.ones_like(center),))
        np.testing.assert_array_equal(jax.jit(forward)(center), value)
        build = taylor_bounds(
            forward, 1, composition_algorithm="generic", interval_representation="endpoints"
        )
        for run in (build, jax.jit(build)):
            bounds = run(center, trust_region_size=jnp.float32(0.25))
            np.testing.assert_array_equal(bounds.polynomial_enclosure.real_coeffs[0], value)
            for endpoint in ia.endpoints(bounds(center)):
                np.testing.assert_array_equal(endpoint, value)
            if name == "reciprocal":
                lo, hi = ia.endpoints(bounds.polynomial_enclosure.interval_coeffs)
                assert np.all(lo[0] <= derivative) and np.all(derivative <= hi[0])


@pytest.fixture
def registered_quadratic(monkeypatch, provider_specs):
    """Register graph spellings of a square and record the native plans they select."""
    monkeypatch.setattr(bindings, "_composites", list(bindings._composites))

    @jax.custom_jvp
    def opaque(scale, x):
        return scale * (x * x)

    @opaque.defjvp
    def opaque_jvp(primals, tangents):
        scale, x = primals
        dscale, dx = tangents
        return opaque(scale, x), dscale * (x * x) + scale * (2 * x * dx)

    calls = []
    plan = dispatch.plan

    def track(primitive, *args, **kwargs):
        result = plan(primitive, *args, **kwargs)
        if primitive == "test_power":
            calls.append(result.target.provider_id)
        return result

    monkeypatch.setattr(dispatch, "plan", track)

    def register(function):
        bindings.register_composite(function, bindings.Binding("test_power", (("exponent", 2),)))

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
    captured = jnp.asarray([1.0], jnp.float32)
    forward = lambda x: opaque(captured, x)
    register(forward)
    center = jnp.asarray([0.25], jnp.float32)
    np.testing.assert_array_equal(jax.jit(wrapper(forward))(center), forward(center))
    build = taylor_bounds(
        wrapper(forward),
        2,
        composition_algorithm="generic",
        providers={"test_power": "test/alternate"},
        interval_representation="endpoints",
    )
    for run in (build, jax.jit(build)):
        calls.clear()
        bounds = run(center, trust_region_size=jnp.float32(0.25))
        assert calls and set(calls) == {"test/alternate"}
        _check_native_quadratic(bounds, forward, center)
        lower, upper = ia.endpoints(bounds.polynomial_enclosure.interval_coeffs)
        assert np.all(np.asarray(lower) <= 1)
        assert np.all(np.asarray(upper) >= 1)


def test_checkpoint_rejects_opaque_derivatives_without_selecting_provider(registered_quadratic):
    """Retraced opaque JVP thunks have no established equivalence contract."""
    opaque, register, calls = registered_quadratic
    captured = jnp.asarray([1.0], jnp.float32)
    forward = lambda x: opaque(captured, x)
    register(forward)
    center = jnp.asarray([0.25], jnp.float32)
    for function in (forward, lambda x: forward(x), lambda x: 2 * forward(x)):
        checkpointed = jax.checkpoint(function)
        native = jax.jvp(function, (center,), (jnp.ones_like(center),))
        actual = jax.jvp(checkpointed, (center,), (jnp.ones_like(center),))
        jax.tree.map(np.testing.assert_array_equal, actual, native)
        np.testing.assert_array_equal(jax.jit(checkpointed)(center), native[0])
        calls.clear()
        with pytest.raises(NotImplementedError, match="custom derivative"):
            build = taylor_bounds(
                checkpointed,
                2,
                composition_algorithm="generic",
                interval_representation="endpoints",
            )
            build(center, trust_region_size=jnp.float32(0.25))
        assert not calls


@pytest.mark.parametrize(
    "wrapper", [lambda f: f, jax.jit, jax.checkpoint], ids=["direct", "jit", "remat"]
)
def test_captured_composite_does_not_match_other_captures_or_runtime_parameters(
    registered_quadratic, wrapper
):
    opaque, register, calls = registered_quadratic
    captured = jnp.asarray([1.0], jnp.float32)
    register(lambda x: opaque(captured, x))
    center = jnp.asarray([0.25], jnp.float32)
    different = jnp.asarray([2.0], jnp.float32)
    functions = (
        (lambda x: opaque(different, x), (center,)),
        (opaque, (captured, center)),
    )
    for forward, args in functions:
        calls.clear()
        with pytest.raises(NotImplementedError, match="custom derivative"):
            build = taylor_bounds(
                wrapper(forward),
                2,
                composition_algorithm="generic",
                interval_representation="endpoints",
            )
            build(*args, trust_region_size=jnp.float32(0.25))
        assert not calls


def test_composite_capture_provenance_crosses_nested_call_outputs(registered_quadratic):
    _, register, calls = registered_quadratic
    captured = jnp.asarray([[1.0]], jnp.float32)
    flat = captured.reshape((1,))
    reference = lambda x: flat * (x * x)
    register(reference)
    reshape = jax.jit(lambda c: c.reshape((1,)))
    checkpointed = jax.checkpoint(lambda c, x: c * (x * x))
    network = lambda c, x: checkpointed(reshape(c), x)
    center = jnp.asarray([0.25], jnp.float32)
    for runtime in (False, True):
        function = network if runtime else lambda x: network(captured, x)
        args = (captured, center) if runtime else (center,)
        build = taylor_bounds(
            function,
            2,
            composition_algorithm="generic",
            providers={"test_power": "test/alternate"},
            interval_representation="endpoints",
        )
        for run in (build, jax.jit(build)):
            calls.clear()
            bounds = run(*args, trust_region_size=jnp.float32(0.25))
            assert set(calls) == (set() if runtime else {"test/alternate"})
            _check_native_quadratic(bounds, reference, center)


@pytest.mark.parametrize("batched", [False, True])
def test_registered_literal_prefix_composite_uses_whole_provider(registered_quadratic, batched):
    opaque, register, calls = registered_quadratic

    def forward(x):
        return jnp.exp(jnp.float32(0.0)) * opaque(jnp.float32(1.0), x)

    register(forward)
    centers = jnp.asarray([[0.25], [-0.5]], jnp.float32)
    centers = centers if batched else centers[0]
    for function in (forward, jax.jit(forward)):
        build = taylor_bounds(
            function,
            2,
            composition_algorithm="generic",
            batched=batched,
            interval_representation="endpoints",
        )
        for run in (build, jax.jit(build)):
            calls.clear()
            bounds = run(centers, trust_region_size=jnp.float32(0.25))
            assert calls and set(calls) == {"test/default"}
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
def test_native_plan_normalizes_fixed_rows_preserving_stored_layout(
    degree, stored, expected_fixed, expected_top
):
    inner = polynomial(stored, [], [], 1)
    region = Interval(jnp.asarray([-1.0], inner.dtype), jnp.asarray([1.0], inner.dtype))
    plan = dispatch.plan(
        "ipow", inner, dispatch.Selection(degree, 1, "generic"), (("exponent", 1),)
    )
    assert plan.stored == (len(stored), 0)
    result, image = plan.launch(inner, region, None)
    assert image is None
    np.testing.assert_array_equal(result.real_coeffs, expected_fixed)
    for endpoint in ia.endpoints(result.interval_coeffs):
        np.testing.assert_array_equal(endpoint, expected_top)


def test_static_plan_canonicalizes_parameters_and_layout():
    inner = polynomial([2, 0.05], [0.01], [0.02], 1)
    selection = dispatch.Selection(2, 1, "specialized")
    params = (("native", "pow"), ("exponent", 0.5))
    a = dispatch.plan("pow", inner, selection, params)
    b = dispatch.plan("pow", inner, selection, params[::-1])
    assert a == b and hash(a.target) == hash(b.target)
    assert a.stored == (2, 1)
