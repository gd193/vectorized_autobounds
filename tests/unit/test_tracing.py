"""Graph planning preserves native semantics and rejects unsafe recognition."""

import jax
import jax.extend as jex
import jax.numpy as jnp
import numpy as np
import pytest

from jnp_bounds import _composite_matching, tracing
from jnp_bounds.primitives import bindings

X = jax.ShapeDtypeStruct((2,), jnp.float32)


def capture(function, *args):
    return jax.make_jaxpr(function)(*(args or (X,)))


def test_composite_matching_returns_consistent_injective_variable_map():
    function = lambda x, y: (x + y) * x
    pattern, subject = capture(function, X, X), capture(function, X, X)
    mapping = _composite_matching.match_equations(pattern.jaxpr.eqns, subject.jaxpr.eqns)
    assert mapping is not None
    assert tuple(mapping[v] for v in pattern.jaxpr.invars) == tuple(subject.jaxpr.invars)
    assert tuple(mapping[v] for v in pattern.jaxpr.outvars) == tuple(subject.jaxpr.outvars)
    assert len(mapping) == len(set(mapping.values())) == 4


def test_composite_matching_rejects_arity_primitive_effect_and_length_differences():
    (equation,) = capture(lambda x, y: x + y, X, X).jaxpr.eqns
    subjects = (
        (),
        (equation.replace(primitive=jax.lax.mul_p),),
        (equation.replace(invars=equation.invars[:1]),),
        (equation.replace(outvars=(*equation.outvars, *equation.outvars)),),
        (equation.replace(effects=frozenset({"test effect"})),),
    )
    for subject in subjects:
        assert _composite_matching.match_equations((equation,), subject) is None


@pytest.mark.parametrize(
    "pattern,subject",
    [
        (lambda x, y: x + y, lambda x, y: x + x),
        (lambda x, y: x + x, lambda x, y: x + y),
        (lambda x, y: (x + y) * x, lambda x, y: (x + y) * y),
    ],
)
def test_composite_matching_rejects_aliasing_and_inconsistent_repeated_variables(pattern, subject):
    p, s = capture(pattern, X, X), capture(subject, X, X)
    assert _composite_matching.match_equations(p.jaxpr.eqns, s.jaxpr.eqns) is None
    assert not _composite_matching.equivalent(p, s)


def test_composite_matching_requires_exact_literals_and_operand_avals():
    pattern = capture(lambda x: x + jnp.float32(0))
    for subject in (
        capture(lambda x: x + jnp.float32(-0.0)),
        capture(lambda x: x + jnp.float32(1)),
        capture(lambda x: x + jnp.int32(0), jax.ShapeDtypeStruct((2,), jnp.int32)),
        capture(lambda x: x + jnp.float32(0), jax.ShapeDtypeStruct((3,), jnp.float32)),
    ):
        assert _composite_matching.match_equations(pattern.jaxpr.eqns, subject.jaxpr.eqns) is None
    assert _composite_matching.match_equations(pattern.jaxpr.eqns, pattern.jaxpr.eqns) is not None


def test_closed_matching_compares_captured_constants_and_dtype():
    def closed(values):
        weights = jnp.asarray(values, dtype=jnp.float32)
        return capture(jax.jit(lambda x: x + weights))

    a, b = closed([1, 2]), closed([2, 3])
    assert not _composite_matching.equivalent(a.jaxpr.eqns[0].params, b.jaxpr.eqns[0].params)
    assert _composite_matching.equivalent(a, closed([1, 2]))
    assert not _composite_matching.equivalent(np.array([1], np.float32), np.array([1], np.int32))


def test_matching_requires_function_identity_and_weak_types():
    assert not _composite_matching.equivalent({"fun": lambda x: x}, {"fun": lambda x: x})
    assert not _composite_matching._match_avals(
        jax.core.ShapedArray((), jnp.float32, weak_type=True),
        jax.core.ShapedArray((), jnp.float32, weak_type=False),
    )


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("primitive_name", ["test_semantic_name", "jit"])
def test_matching_preserves_semantic_names(nested, primitive_name):
    primitive = jex.core.Primitive(primitive_name)

    def function(name):
        params = {"name": name}
        if nested:
            params = {"options": params}
        return lambda x: primitive.bind(x, **params)

    primitive.def_abstract_eval(lambda x, **params: x)
    pattern = capture(function("exp"))
    subject = capture(function("negative"))
    assert not _composite_matching.equivalent(pattern, subject)
    assert _composite_matching.match_equations(pattern.jaxpr.eqns, subject.jaxpr.eqns) is None
    registry = bindings.Registry({}, ((function("exp"), bindings.Binding("exp")),))
    graph = tracing.plan(subject, registry)
    assert graph.operations[0].binding is None


def test_matching_ignores_only_jit_display_names():
    @jax.jit
    def first_name(x):
        return jnp.exp(x)

    @jax.jit
    def second_name(x):
        return jnp.exp(x)

    pattern, subject = capture(first_name), capture(second_name)
    assert pattern.jaxpr.eqns[0].params["name"] != subject.jaxpr.eqns[0].params["name"]
    assert not _composite_matching.equivalent(
        pattern.jaxpr.eqns[0].params, subject.jaxpr.eqns[0].params
    )
    assert _composite_matching.equivalent(pattern, subject)
    assert _composite_matching.match_equations(pattern.jaxpr.eqns, subject.jaxpr.eqns) is not None
    registry = bindings.Registry({}, ((first_name, bindings.Binding("exp")),))
    assert tracing.plan(subject, registry).operations[0].binding == bindings.Binding("exp")


@pytest.mark.parametrize(
    "function,primitive",
    [
        (jax.nn.softplus, "softplus"),
        (jax.nn.silu, "swish"),
        (jax.nn.sigmoid, "sigmoid"),
        (bindings.gelu, "gelu"),
    ],
)
def test_composite_plan_retains_original_equations(function, primitive):
    closed = capture(function)
    graph = tracing.plan(closed, bindings.snapshot())
    assert graph.closed is closed
    assert len(graph.operations) == 1
    op = graph.operations[0]
    assert op.binding == bindings.Binding(primitive)
    assert all(a is b for a, b in zip(op.eqns, closed.jaxpr.eqns))
    assert op.invars == tuple(closed.jaxpr.invars)
    x = jnp.asarray([-0.4, 0.7], dtype=jnp.float32)
    (actual,) = tracing.eval_operation(op, (x,))
    np.testing.assert_array_equal(actual, function(x))


@pytest.mark.parametrize("wrapper", [jax.jit, jax.checkpoint])
def test_nested_pure_calls_retain_captured_constants_and_paths(wrapper):
    weights = jnp.asarray([1.0, 2.0], dtype=jnp.float32)
    closed = capture(wrapper(lambda x: jnp.sin(x + weights)))
    graph = tracing.plan(closed, bindings.snapshot(), path=("root",))
    body = graph.operations[0].body
    assert body is not None
    assert body.path[0] == "root"
    assert len(body.path) == 2
    assert body.operations[-1].binding == bindings.Binding("sin")
    # jit owns closed constants; remat lifts them into explicit operands.
    if wrapper is jax.jit:
        assert len(body.closed.consts) == 1
        np.testing.assert_array_equal(body.closed.consts[0], weights)
    else:
        assert len(graph.operations[0].invars) == 2


def test_outer_jit_composite_recognition_recurses_without_unwrapping_arbitrary_calls():
    graph = tracing.plan(capture(jax.jit(jax.jit(jax.nn.softplus))), bindings.snapshot())
    while graph.operations[0].body is not None:
        graph = graph.operations[0].body
    assert graph.operations[0].binding == bindings.Binding("softplus")


def test_exact_gelu_span_declines_escaping_intermediate():
    closed = capture(bindings.gelu)
    escaping = closed.jaxpr.eqns[0].outvars[0]
    modified = jex.core.ClosedJaxpr(
        closed.jaxpr.replace(outvars=(*closed.jaxpr.outvars, escaping)), closed.consts
    )
    graph = tracing.plan(modified, bindings.snapshot())
    assert all(op.binding != bindings.Binding("gelu") for op in graph.operations)
    assert graph.closed is modified


def test_approximate_gelu_and_spoofed_softplus_name_do_not_match():
    for function in (jax.nn.gelu, jax.jit(lambda x: x + 1)):
        closed = capture(function)
        if closed.jaxpr.eqns[0].primitive.name == "jit":
            eqn = closed.jaxpr.eqns[0]
            closed = jex.core.ClosedJaxpr(
                closed.jaxpr.replace(
                    eqns=(eqn.replace(params={**eqn.params, "name": "softplus"}),)
                ),
                closed.consts,
            )
        graph = tracing.plan(closed, bindings.snapshot())
        assert all(
            op.binding not in (bindings.Binding("gelu"), bindings.Binding("softplus"))
            for op in graph.operations
        )


def test_effects_and_custom_derivatives_and_control_flow_report_context():
    @jax.custom_jvp
    def custom(x):
        return jnp.sin(x)

    @custom.defjvp
    def derivative(primals, tangents):
        return custom(primals[0]), tangents[0]

    def effect(x):
        jax.debug.print("value {}", x)
        return x

    for function, message in (
        (custom, "custom derivative"),
        (effect, "effects"),
        (lambda x: jax.lax.cond(x[0] > 0, jnp.sin, jnp.cos, x), "control-flow"),
    ):
        with pytest.raises(NotImplementedError, match=message) as error:
            tracing.plan(capture(function), bindings.snapshot(), path=("test",))
        assert "test" in str(error.value)


def test_nontransparent_jit_donation_is_rejected():
    with pytest.raises(NotImplementedError, match="donated_invars"):
        tracing.plan(capture(jax.jit(jnp.sin, donate_argnums=(0,))), bindings.snapshot())


def test_registered_captured_composite_requires_equal_constants():
    constant = jnp.asarray([1.0, 2.0], dtype=jnp.float32)
    function = lambda x: x + constant
    registry = bindings.Registry({}, ((function, bindings.Binding("test")),))
    graph = tracing.plan(capture(function), registry)
    assert graph.operations[0].binding == bindings.Binding("test")
    assert len(graph.operations[0].invars) == 2
    other = jnp.asarray([2.0, 3.0], dtype=jnp.float32)
    graph = tracing.plan(capture(lambda x: x + other), registry)
    assert graph.operations[0].binding is None


def test_ambiguous_composites_reject_and_larger_composites_win():
    function = lambda x: jnp.sin(x)
    other = lambda x: jnp.sin(x)
    registry = bindings.Registry(
        {}, ((function, bindings.Binding("a")), (other, bindings.Binding("b")))
    )
    with pytest.raises(ValueError, match="ambiguous"):
        tracing.plan(capture(function), registry)
    bigger = lambda x: jnp.cos(jnp.sin(x))
    registry = bindings.Registry(
        {}, ((function, bindings.Binding("a")), (bigger, bindings.Binding("b")))
    )
    graph = tracing.plan(capture(bigger), registry)
    assert graph.operations[0].binding == bindings.Binding("b")
    assert len(graph.operations[0].eqns) == 2


def test_native_evaluation_normalizes_single_and_multiple_result_primitives():
    for function in (jax.jit(jnp.sin), lambda x: jax.lax.top_k(x, 1)):
        closed = capture(function)
        eqn = closed.jaxpr.eqns[0]
        operation = tracing.Operation((eqn,), tuple(eqn.invars), tuple(eqn.outvars))
        outputs = tracing.eval_operation(operation, (jnp.asarray([1.0, 2.0], dtype=jnp.float32),))
        expected = jax.core.eval_jaxpr(
            closed.jaxpr, closed.consts, jnp.asarray([1.0, 2.0], dtype=jnp.float32)
        )
        assert len(outputs) == len(expected)
        for actual, reference in zip(outputs, expected):
            np.testing.assert_array_equal(actual, reference)


def test_static_provenance_passes_only_pure_shape_casts_and_never_tracers():
    closed = capture(lambda x: x.reshape(1, 2))
    op = tracing.plan(closed, bindings.snapshot()).operations[0]
    (static,) = tracing.static_outputs(op, (np.array([1.0, 2.0], np.float32),))
    np.testing.assert_array_equal(static, np.array([[1.0, 2.0]], np.float32))
    assert tracing.static_outputs(op, (None,)) == (None,)

    def traced(x):
        assert tracing.static_outputs(op, (x,)) == (None,)
        return x

    capture(traced)
    sine = tracing.plan(capture(jnp.sin), bindings.snapshot()).operations[0]
    assert tracing.static_outputs(sine, (np.array([1.0, 2.0], np.float32),)) == (None,)


def test_planning_static_provenance_requires_matching_input_arity():
    closed = capture(jnp.sin)
    for known in ((), (None, None)):
        with pytest.raises(ValueError, match="static input provenance arity"):
            tracing.plan(closed, bindings.snapshot(), known_static_inputs=known)
    operation = tracing.plan(closed, bindings.snapshot()).operations[0]
    with pytest.raises(ValueError, match="static input provenance arity"):
        tracing.static_outputs(operation, ())


def test_planning_static_inputs_exclude_tracers_and_unmarked_runtime_values():
    constant = jnp.asarray([1.0, 2.0], jnp.float32)
    function = lambda x: constant * x
    registry = bindings.Registry({}, ((function, bindings.Binding("test")),))
    closed = capture(lambda scale, x: scale * x, X, X)
    assert tracing.plan(closed, registry).operations[0].binding is None
    assert tracing.plan(closed, registry, known_static_inputs=(constant, None)).operations[
        0
    ].binding == bindings.Binding("test")

    def traced(scale):
        graph = tracing.plan(closed, registry, known_static_inputs=(scale, None))
        assert graph.operations[0].binding is None
        return scale

    with jax.checking_leaks():
        capture(traced)


def test_registration_snapshot_and_operand_resolver(monkeypatch):
    monkeypatch.setattr(bindings, "_primitives", dict(bindings._primitives))
    monkeypatch.setattr(bindings, "_composites", list(bindings._composites))
    direct = jex.core.Primitive("test_graph_binding_direct")
    resolved = jex.core.Primitive("test_graph_binding_resolved")
    original = bindings.snapshot()
    bindings.register_primitive(direct, bindings.Binding("test"))
    latest = bindings.snapshot()
    eqn = capture(jnp.sin).jaxpr.eqns[0].replace(primitive=direct)
    assert bindings.resolve(original, eqn, (None,)) is None
    assert bindings.resolve(latest, eqn, (None,)) == bindings.Binding("test")
    with pytest.raises(TypeError):
        latest.primitives[direct] = bindings.Binding("other")
    with pytest.raises(ValueError, match="already registered"):
        bindings.register_primitive(direct, bindings.Binding("other"))
    bindings.register_primitive(resolved, lambda eqn, operands: bindings.Binding("resolved"))
    assert bindings.resolve(
        bindings.snapshot(), eqn.replace(primitive=resolved), (None,)
    ) == bindings.Binding("resolved")
    function = lambda x: x
    bindings.register_composite(function, bindings.Binding("test"))
    assert len(original.composites) + 1 == len(bindings.snapshot().composites)


def test_static_pow_resolution_and_dynamic_deferral():
    closed = capture(lambda x: jax.lax.pow(x, jnp.float32(0.3)))
    op = tracing.plan(closed, bindings.snapshot()).operations[0]
    assert op.binding is None
    resolved = bindings.resolve(bindings.snapshot(), op.eqns[0], (None, op.eqns[0].invars[1].val))
    assert dict(resolved.params)["exponent"] == pytest.approx(0.3)
    closed = capture(lambda x, p: jax.lax.pow(x, p), X, X)
    op = tracing.plan(closed, bindings.snapshot()).operations[0]
    assert op.binding is None
    with pytest.raises(NotImplementedError, match="static exponent"):
        bindings.resolve(bindings.snapshot(), op.eqns[0], (None, None))


def test_static_shape_casts_remain_concrete_under_outer_trace():
    closed = capture(lambda x: x.reshape(1, 2).astype(jnp.float32))
    op = tracing.plan(closed, bindings.snapshot()).operations[0]
    known = np.asarray([1.0, 2.0], np.float32)

    def function(x):
        (result,) = tracing.static_outputs(op, (known,))
        assert result is not None and not isinstance(result, jax.core.Tracer)
        return x

    capture(function)


def test_multivariate_composite_registration_and_local_registry_are_rejected():
    function = lambda x, y: jnp.sin(y) + x
    with pytest.raises(ValueError, match="exactly one required positional operand"):
        bindings.register_composite(function, bindings.Binding("test"))
    with pytest.raises(ValueError, match="explicit transfer rule"):
        bindings.Registry({}, ((function, bindings.Binding("test")),))


def test_integer_and_boolean_bookkeeping_do_not_trace_builtin_activation_patterns():
    function = lambda x: (x > 0).astype(jnp.int32)
    graph = tracing.plan(
        capture(function, jax.ShapeDtypeStruct((2,), jnp.int32)), bindings.snapshot()
    )
    assert all(op.binding is None for op in graph.operations)


def test_plan_does_not_resolve_point_only_nonuniform_exponent():
    base = jnp.asarray([2.0, 3.0], dtype=jnp.float32)
    exponent = jnp.asarray([0.5, 1.5], dtype=jnp.float32)
    graph = tracing.plan(capture(lambda x: jax.lax.pow(base, exponent) + x), bindings.snapshot())
    assert graph.operations[0].binding is None
    np.testing.assert_array_equal(
        tracing.eval_operation(graph.operations[0], (base, exponent))[0],
        jax.lax.pow(base, exponent),
    )


def test_registered_custom_derivative_is_matched_atomically():
    @jax.custom_jvp
    def function(x):
        return jnp.sin(x)

    @function.defjvp
    def derivative(primals, tangents):
        return function(primals[0]), jnp.cos(primals[0]) * tangents[0]

    registry = bindings.Registry({}, ((function, bindings.Binding("sin")),))
    graph = tracing.plan(capture(function), registry)
    assert len(graph.operations) == 1
    assert graph.operations[0].binding == bindings.Binding("sin")
    assert graph.operations[0].body is None
