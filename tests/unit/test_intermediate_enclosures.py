"""Transfer rules, native point evaluation, and interpreter metadata contracts.

Numerical affine-block checks preserve the original arithmetic references;
structural regressions cover graph bindings, recursive calls and query layout.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from jnp_bounds import enclosure_arithmetic as ea
from jnp_bounds import intermediate_enclosures as ie
from jnp_bounds.primitives import bindings
from jnp_bounds.types import Interval, MixedIntervalPolynomial

_DTYPES = [jnp.float32, jnp.float64]


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("representation", ["endpoints", "midpoint_radius", "scalar_radius"])
def test_repeated_multiplication_preserves_fixed_coefficients(dtype, representation):
    """Fixed products stay fixed until terms above the requested degree are enclosed."""
    from jnp_bounds import interval_arithmetic as ia
    from jnp_bounds.autobounds import taylor_bounds

    build = taylor_bounds(
        lambda x: x * x * x * x,
        3,
        composition_algorithm="generic",
        interval_representation=representation,
    )
    center = jnp.ones((1,), dtype)
    for run in (build, jax.jit(build)):
        bounds = run(center, trust_region_size=jnp.asarray(0.25, dtype))
        poly = bounds.polynomial_enclosure
        assert poly.num_real_coeffs == 3 and poly.num_interval_coeffs == 1
        np.testing.assert_array_equal(poly.real_coeffs[:, 0], [1, 4, 6])
        for value in (0.875, 1.0, 1.125):
            point = jnp.asarray([value], dtype)
            lower, upper = ia.endpoints(bounds(point))
            assert np.all(lower <= point**4) and np.all(point**4 <= upper)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("counts", [(3, 2), (3, 0), (0, 1), (1, 0)])
@pytest.mark.parametrize(
    "a_shape,b_shape,dims",
    [
        ((4, 3), (3,), (((1,), (0,)), ((), ()))),
        ((2, 3), (3, 4), (((1,), (0,)), ((), ()))),
        ((2, 4, 3), (2, 3, 5), (((2,), (1,)), ((0,), (0,)))),
        ((3, 2, 4, 2), (2, 4, 2, 3), (((0, 2), (3, 1)), ((3, 1), (0, 2)))),
        ((3,), (3,), (((0,), (0,)), ((), ()))),
        ((2,), (3,), (((), ()), ((), ()))),
    ],
)
def test_affine_dot_coefficient_blocks(
    dtype, compiled, reverse, counts, a_shape, b_shape, dims, monkeypatch
):
    """Compare whole blocks to per-coefficient JAX dots and interval matmuls."""
    from jnp_bounds import interval_arithmetic as ia

    # Small dyadic values keep reference contractions exactly representable.
    a = (jnp.arange(np.prod(a_shape), dtype=dtype).reshape(a_shape) % 7 - 3) / 8
    b = (jnp.arange(np.prod(b_shape), dtype=dtype).reshape(b_shape) % 5 - 2) / 4
    if reverse:
        a, b = b, a
        dims = ((dims[0][1], dims[0][0]), (dims[1][1], dims[1][0]))
    params = {
        "dimension_numbers": dims,
        "precision": (jax.lax.Precision.HIGH, jax.lax.Precision.HIGHEST),
        "preferred_element_type": dtype,
    }
    eqn = jax.make_jaxpr(lambda a, b: jax.lax.dot_general(a, b, **params))(a, b).jaxpr.eqns[0]
    variable = a if reverse else b
    nr, ni = counts
    real = (
        jnp.stack([variable + i / 8 for i in range(nr)])
        if nr
        else jnp.empty((0, *variable.shape), dtype)
    )
    lo = (
        jnp.stack([variable - (i + 1) / 8 for i in range(ni)])
        if ni
        else jnp.empty((0, *variable.shape), dtype)
    )
    hi = lo + dtype(0.5)
    polynomial = MixedIntervalPolynomial(real, Interval(lo, hi), dim=1)
    arithmetic = ea.TaylorEnclosureArithmetic(
        max(1, nr + ni - 1),
        Interval(jnp.array([-1], dtype), jnp.array([1], dtype)),
        composition_algorithm="generic",
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("constant operand routed through arbitrary_bilinear")

    monkeypatch.setattr(arithmetic, "arbitrary_bilinear", forbidden)
    monkeypatch.setattr(ia, "arbitrary_bilinear", forbidden)
    push = ie._dot_general_pushforward_fun(arithmetic)

    def run(poly, point, actual=None):
        const = ie.constant_intermediate_enclosure(point, dim=1)
        varying = ie.IntermediateEnclosure(poly, actual)
        lhs, rhs = (varying, const) if reverse else (const, varying)
        return push(lhs, rhs, eqn.outvars, **eqn.params)[0]

    point = b if reverse else a
    out = (jax.jit(run) if compiled else run)(polynomial, point).enclosure
    out_shape = eqn.outvars[0].aval.shape
    assert out.real_coeffs.shape == (nr, *out_shape)
    assert out.interval_coeffs.shape == (ni, *out_shape)
    assert out.real_coeffs.dtype == out.interval_coeffs.lower.dtype == np.dtype(dtype)
    for i in range(nr):
        expected = (
            jax.lax.dot_general(real[i], point, **params)
            if reverse
            else jax.lax.dot_general(point, real[i], **params)
        )
        np.testing.assert_array_equal(out.real_coeffs[i], expected)
    for i in range(ni):
        interval = Interval(lo[i], hi[i])
        expected = (
            ia.matrix_multiplication(interval, point, **params)
            if reverse
            else ia.matrix_multiplication(point, interval, **params)
        )
        np.testing.assert_array_equal(out.interval_coeffs.lower[i], expected.lower)
        np.testing.assert_array_equal(out.interval_coeffs.upper[i], expected.upper)

    # A constant number of full-block dots, independent of coefficient count.
    traced = jax.make_jaxpr(run)(polynomial, point).jaxpr
    dots = [e for e in traced.eqns if e.primitive is jax.lax.dot_general_p]
    assert len(dots) == bool(nr) + 3 * bool(ni)

    actual = Interval(variable - dtype(0.25), variable + dtype(0.25))
    value = (jax.jit(run) if compiled else run)(polynomial, point, actual)
    assert value.trust_region.shape == out_shape
    # Correlated endpoint witnesses are independent native evaluations; interval
    # transport must enclose them even though it permits more combinations.
    samples = (
        [variable - dtype(0.25), variable, variable + dtype(0.25)]
        if (nr, ni) != (1, 0)
        else [real[0]]
    )
    for sample in samples:
        truth = (
            jax.lax.dot_general(sample, point, **params)
            if reverse
            else jax.lax.dot_general(point, sample, **params)
        )
        assert np.all(ia.lower(value.trust_region) <= truth)
        assert np.all(truth <= ia.upper(value.trust_region))


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("algorithm", [False, True])
def test_affine_dot_outer_vmap_and_precision(dtype, algorithm):
    """Ordinary vmap preserves [C,B,H] with constant weights unmapped."""
    precision = (jax.lax.Precision.HIGH, jax.lax.Precision.HIGHEST)
    if algorithm:
        precision = (
            jax.lax.DotAlgorithmPreset.F32_F32_F32
            if dtype == jnp.float32
            else jax.lax.DotAlgorithmPreset.F64_F64_F64
        )
    w = jnp.arange(12, dtype=dtype).reshape(4, 3) / 8
    real = jnp.arange(18, dtype=dtype).reshape(2, 3, 3) / 16
    lo = real[:1] - dtype(0.25)
    poly = MixedIntervalPolynomial(real, Interval(lo, lo + dtype(0.5)), dim=1)
    params = {
        "dimension_numbers": (((1,), (0,)), ((), ())),
        "precision": precision,
        "preferred_element_type": dtype,
    }
    eqn = jax.make_jaxpr(lambda w, x: jax.lax.dot_general(w, x, **params))(
        w, real[0, 0]
    ).jaxpr.eqns[0]
    arithmetic = ea.TaylorEnclosureArithmetic(
        2, Interval(jnp.array([-1], dtype), jnp.array([1], dtype)), composition_algorithm="generic"
    )
    push = ie._dot_general_pushforward_fun(arithmetic)

    def run(poly, w, *, precision=eqn.params["precision"]):
        return push(
            ie.constant_intermediate_enclosure(w, dim=1),
            ie.IntermediateEnclosure(poly),
            eqn.outvars,
            **(eqn.params | {"precision": precision}),
        )[0].enclosure

    out = jax.jit(jax.vmap(run, in_axes=(1, None), out_axes=1))(poly, w)
    assert out.real_coeffs.shape == (2, 3, 4)
    assert out.interval_coeffs.shape == (1, 3, 4)
    for batch in range(3):
        # The dyadic dot products are exact in both dtypes. Let the backend
        # select the single-query algorithm; CUDA can reject F64_F64_F64
        # for one coefficient row even when the batched dot supports it.
        expected = run(jax.tree.map(lambda x: x[:, batch], poly), w, precision=None)
        np.testing.assert_array_equal(out.real_coeffs[:, batch], expected.real_coeffs)
        np.testing.assert_array_equal(
            out.interval_coeffs.lower[:, batch], expected.interval_coeffs.lower
        )
        np.testing.assert_array_equal(
            out.interval_coeffs.upper[:, batch], expected.interval_coeffs.upper
        )
    traced = jax.make_jaxpr(run)(jax.tree.map(lambda x: x[:, 0], poly), w).jaxpr
    dots = [e for e in traced.eqns if e.primitive is jax.lax.dot_general_p]
    assert len(dots) == 4
    assert dots[0].params["precision"] == (
        eqn.params["precision"] if algorithm else precision[::-1]
    )
    assert dots[0].params["dimension_numbers"] == (((1,), (1,)), ((), ()))
    assert dots[0].invars[0].aval.shape == ((4, 3) if algorithm else (2, 3))
    for dot in dots[1:]:
        # Both coefficient blocks now use the same operand orientation;
        # per-operand precision follows the operand, not its former side.
        assert dot.params["precision"] == dots[0].params["precision"]
        assert dot.invars[0].aval.shape == ((4, 3) if algorithm else (1, 3))
        assert dot.params["preferred_element_type"] == np.dtype(dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("case", ["matrix_vector", "matrix_matrix", "batched"])
def test_affine_dot_explicit_sharding(dtype, compiled, reverse, case):
    """Feature/batch sharding stays off the coefficient axis, including empty blocks."""
    from jax.sharding import AxisType, Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    mesh = Mesh(np.asarray(jax.devices()[:1]), ("s",), axis_types=(AxisType.Explicit,))
    with jax.set_mesh(mesh):
        a_shape, b_shape, dims, spec = {
            "matrix_vector": ((4, 3), (3,), (((1,), (0,)), ((), ())), P("s")),
            "matrix_matrix": ((2, 3), (3, 4), (((1,), (0,)), ((), ())), P("s")),
            "batched": ((2, 4, 3), (2, 3, 5), (((2,), (1,)), ((0,), (0,))), P(None, "s")),
        }[case]
        a = jax.device_put(jnp.ones(a_shape, dtype), NamedSharding(mesh, P()))
        b = jax.device_put(jnp.ones(b_shape, dtype), NamedSharding(mesh, P()))
        if reverse:
            a, b = b, a
            dims = ((dims[0][1], dims[0][0]), (dims[1][1], dims[1][0]))
        sharding = NamedSharding(mesh, spec)
        eqn = jax.make_jaxpr(lambda a, b: jax.lax.dot_general(a, b, dims, out_sharding=sharding))(
            a, b
        ).jaxpr.eqns[0]
        arithmetic = ea.TaylorEnclosureArithmetic(
            2,
            Interval(jnp.array([-1], dtype), jnp.array([1], dtype)),
            composition_algorithm="generic",
        )
        push = ie._dot_general_pushforward_fun(arithmetic)  # pyright: ignore[reportPrivateUsage]
        variable, point = (a, b) if reverse else (b, a)

        def run(poly, point, *, explicit):
            varying, constant = (
                ie.IntermediateEnclosure(poly),
                ie.constant_intermediate_enclosure(point, dim=1),
            )
            lhs, rhs = (varying, constant) if reverse else (constant, varying)
            params = dict(eqn.params, out_sharding=eqn.params["out_sharding"] if explicit else None)
            return push(lhs, rhs, eqn.outvars, **params)[0].enclosure

        for interval_count in (0, 1):
            lo = jnp.full((interval_count, *variable.shape), 0.5, dtype)
            poly = MixedIntervalPolynomial(
                jnp.stack((variable, variable * 2)), Interval(lo, lo + 1), dim=1
            )
            build = lambda p, w: run(p, w, explicit=True)
            actual = (jax.jit(build) if compiled else build)(poly, point)
            reference = run(poly, point, explicit=False)
            partitions = spec.partitions + (None,) * (actual.real_coeffs.ndim - 1 - len(spec))
            expected_spec = P(None, *partitions)
            for leaf, expected in zip(
                jax.tree.leaves(actual), jax.tree.leaves(reference), strict=True
            ):
                assert leaf.sharding.spec == expected_spec
                assert leaf.sharding.memory_kind == sharding.memory_kind
                np.testing.assert_array_equal(leaf, expected)
            if compiled:
                queries = jax.tree.map(lambda x: jnp.stack((x, x), axis=1), poly)
                mapped = jax.jit(jax.vmap(build, in_axes=(1, None), out_axes=1))(queries, point)
                for leaf, expected in zip(
                    jax.tree.leaves(mapped), jax.tree.leaves(actual), strict=True
                ):
                    assert leaf.sharding.spec == P(None, None, *partitions)
                    np.testing.assert_array_equal(leaf, jnp.stack((expected, expected), axis=1))


@pytest.mark.parametrize("dtype", _DTYPES)
def test_affine_dot_rejects_unsupported_sharding(dtype):
    from jax.sharding import SingleDeviceSharding

    a, b = jnp.ones((2, 3), dtype), jnp.ones(3, dtype)
    eqn = jax.make_jaxpr(lambda a, b: a @ b)(a, b).jaxpr.eqns[0]
    arithmetic = ea.TaylorEnclosureArithmetic(
        2, Interval(jnp.array([-1], dtype), jnp.array([1], dtype)), composition_algorithm="generic"
    )
    with pytest.raises(NotImplementedError, match=r"NamedSharding or None.*SingleDeviceSharding"):
        ie._dot_general_pushforward_fun(arithmetic)(
            ie.constant_intermediate_enclosure(a, dim=1),
            ie.constant_intermediate_enclosure(b, dim=1),
            eqn.outvars,
            **dict(eqn.params, out_sharding=SingleDeviceSharding(jax.devices()[0])),
        )


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("reduction", ["sum", "dot"])
def test_public_sum_squares(dtype, batched, compiled, reduction):
    """Exercise both pass-through reduction and polynomial dot dispatch."""
    from jnp_bounds.autobounds import taylor_bounds

    def forward(x):
        return jnp.sum(x**2) if reduction == "sum" else jnp.dot(x, x)

    centers = jnp.asarray([[0.25, -0.5], [1.0, 0.5]], dtype)
    if not batched:
        centers = centers[0]
    build = taylor_bounds(forward, 2, composition_algorithm="generic", batched=batched)
    bounds = (jax.jit(build) if compiled else build)(
        centers, trust_region_size=jnp.asarray(0.5, dtype)
    )
    for points in (centers, centers + dtype(0.125)):
        actual = bounds(points)
        expected = jax.vmap(forward)(points) if batched else forward(points)
        if isinstance(actual, Interval):
            assert np.all(np.asarray(actual.lower) <= np.asarray(expected))
            assert np.all(np.asarray(expected) <= np.asarray(actual.upper))
        else:
            np.testing.assert_array_equal(actual, expected)


# Coverage-matrix gate: every test in this file must collectively cover
# dtype ∈ {fp32, fp64} via parametrize, OR opt out with
# @pytest.mark.no_required_axes (registry/dispatch surface tests don't
# depend on numeric dtype). Enforced at collection time by
# tests/conftest.py::pytest_collection_modifyitems.
pytestmark = pytest.mark.required_axes(
    dtype={"float32", "float64"},
)


# ─── 1. constant_intermediate_enclosure ───────────────────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("dim", [1, 3])
def test_constant_intermediate_enclosure_structural(dtype, dim):
    """Structural: returned IntermediateEnclosure has
      - real_coeffs == [val] expanded along axis 0
      - empty interval_coeffs (zero-length)
      - trust_region = [val, val] (degenerate)
    Dtype must be preserved."""
    val = jnp.asarray([1.0, 2.0, 3.0], dtype=dtype)
    inter = ie.constant_intermediate_enclosure(val, dim=dim)

    # Trust region is the degenerate point [val, val].
    assert np.array_equal(np.asarray(inter.trust_region.lower), np.asarray(val))
    assert np.array_equal(np.asarray(inter.trust_region.upper), np.asarray(val))
    assert inter.trust_region.lower.dtype == dtype

    # Enclosure has 1 real coeff (the constant), 0 interval coeffs.
    enc = inter.enclosure
    assert isinstance(enc, MixedIntervalPolynomial)
    assert enc.dim == dim and enc.degree == 0
    assert enc.real_coeffs.shape == (1, *val.shape)
    assert np.array_equal(np.asarray(enc.real_coeffs[0]), np.asarray(val))
    assert enc.interval_coeffs.lower.shape == (0, *val.shape)
    assert enc.interval_coeffs.upper.shape == (0, *val.shape)
    assert enc.interval_coeffs.lower.dtype == dtype, (
        f"interval lower dtype {enc.interval_coeffs.lower.dtype} != {dtype}"
    )
    assert enc.interval_coeffs.upper.dtype == dtype


@pytest.mark.parametrize("dtype", _DTYPES)
def test_constant_intermediate_enclosure_scalar_input(dtype):
    """Scalar input — real_coeffs gets a leading axis of length 1."""
    val = jnp.asarray(0.5, dtype=dtype)
    inter = ie.constant_intermediate_enclosure(val, dim=3)
    assert inter.enclosure.dim == 3
    assert inter.enclosure.real_coeffs.shape == (1,)
    assert float(inter.enclosure.real_coeffs[0]) == 0.5
    assert inter.trust_region.lower.dtype == dtype


# ─── 2. graph bindings ─────────────────────────────────────────────────


@pytest.mark.no_required_axes  # binding membership; dtype-irrelevant
def test_graph_bindings_have_core_primitives():
    """Locks in the elementwise dispatch surface so a regression that drops
    one of these surfaces loudly."""
    expected = {
        jax.lax.cos_p: bindings.Binding("cos"),
        jax.lax.exp_p: bindings.Binding("exp"),
        jax.lax.log_p: bindings.Binding("log"),
        jax.lax.logistic_p: bindings.Binding("sigmoid"),
        jax.lax.sin_p: bindings.Binding("sin"),
        jax.lax.tanh_p: bindings.Binding("tanh"),
    }
    assert expected.items() <= dict(bindings.snapshot().primitives).items()


# ─── 3. pushforward_funs dispatch dict ────────────────────────────────


@pytest.mark.no_required_axes  # dispatch dict membership; dtype-irrelevant
def test_pushforward_funs_includes_arithmetic_and_structural_rules():
    """Arithmetic/structural dispatch is independent of elemental bindings."""
    tr = Interval(jnp.zeros((2,), dtype=jnp.float32), jnp.ones((2,), dtype=jnp.float32))
    arithmetic = ea.TaylorEnclosureArithmetic(
        composition_algorithm="generic", max_degree=2, trust_region=tr
    )
    funs = ie.pushforward_funs(arithmetic)

    expected_arith = [
        jax.lax.add_p,
        jax.lax.div_p,
        jax.lax.mul_p,
        jax.lax.neg_p,
        jax.lax.sub_p,
    ]
    for prim in expected_arith:
        assert prim in funs, f"missing arithmetic primitive {prim}"

    assert jax.lax.dot_general_p in funs
    assert jax.lax.broadcast_in_dim_p in funs
    assert jax.lax.convert_element_type_p not in funs

    # All pass-through primitives must be present.
    for prim in ie._PASS_THRU_PRIMITIVES:
        assert prim in funs, f"missing pass-thru primitive {prim}"


# ─── 4. broadcast_in_dim pushforward soundness ────────────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
def test_pass_thru_pushforward_fun_applies_primitive_to_each_coeff(dtype):
    """``_pass_thru_pushforward_fun`` returns a function that maps a
    primitive over each coefficient of the enclosure. Verify with the
    reshape primitive: the output's real_coeffs[0] must equal
    ``primitive.bind(real_coeffs[0], **params)``."""
    val = jnp.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=dtype)
    inter = ie.constant_intermediate_enclosure(val, dim=2)
    fn = ie._pass_thru_pushforward_fun(jax.lax.reshape_p)
    # Trace reshape to get its params.
    jaxpr = jax.make_jaxpr(lambda v: v.reshape(6))(val).jaxpr
    eqn = next(e for e in jaxpr.eqns if e.primitive is jax.lax.reshape_p)
    out_enc = fn(inter, **eqn.params)[0].enclosure
    assert out_enc.dim == inter.enclosure.dim == 2
    # The constant's only coeff (val) reshaped to (6,) lives at axis 0.
    assert out_enc.real_coeffs.shape == (1, 6)
    expected = val.reshape(6)
    assert np.array_equal(np.asarray(out_enc.real_coeffs[0]), np.asarray(expected))


# ─── 7. _PASS_THRU_PRIMITIVES registry membership ─────────────────────


@pytest.mark.no_required_axes  # frozenset membership; dtype-irrelevant
def test_pass_thru_primitives_registry_locked_in():
    """Pin the pass-through primitive set. Dropping one silently breaks
    every jaxpr that uses that primitive in a bound walk."""
    expected = {
        jax.lax.reshape_p,
        jax.lax.reduce_sum_p,
        jax.lax.reduce_window_sum_p,
        jax.lax.squeeze_p,
        jax.lax.transpose_p,
    }
    registered = set(ie._PASS_THRU_PRIMITIVES)
    missing = expected - registered
    assert not missing, f"missing pass-thru primitives: {missing}"


@pytest.mark.parametrize("dtype", _DTYPES)
def test_only_exact_gelu_has_semantic_binding(dtype):
    """Exact GELU binds its provider; approximate GELU uses its own graph."""
    from jnp_bounds import autobounds as ab
    from jnp_bounds import interval_arithmetic as ia
    from tests._containment import ContainmentCheck

    x = jnp.zeros((2,), dtype)
    from jnp_bounds import tracing

    def bound_names(f):
        graph = tracing.plan(jax.make_jaxpr(f)(x), bindings.snapshot())

        def names(graph):
            return [
                name
                for operation in graph.operations
                for name in (
                    [operation.binding.primitive]
                    if operation.binding is not None
                    else names(operation.body)
                    if operation.body is not None
                    else []
                )
            ]

        return names(graph)

    assert bound_names(lambda v: jax.nn.gelu(v, approximate=False)) == ["gelu"]
    assert "gelu" not in bound_names(jax.nn.gelu)

    center, width = jnp.asarray([0.3, -1.2], dtype), jnp.asarray(1.0, dtype)
    approximate_gelu = lambda v: jax.nn.gelu(v)
    build = ab.taylor_bounds(approximate_gelu, 2, composition_algorithm="generic")
    bound = jax.jit(lambda c: build(c, trust_region_size=width))(center)
    check = ContainmentCheck(dtype=np.dtype(dtype), ulp_tolerance=4)
    for t in np.linspace(-0.5, 0.5, 11):
        points = center + dtype(t) * width
        lower, upper = (np.asarray(v) for v in ia.endpoints(bound(points)))
        check.observe(lower, upper, np.asarray(jax.nn.gelu(points)), msg=f"approximate t={t}")
    check.finish()


# ─── 9. _pass_thru_pushforward_fun on squeeze/transpose ────────────────


def _enclosure_with_intervals(data_shape, dtype):
    """Build a tiny MIP with both real and interval coeffs matching the
    given per-coeff data_shape. Used by pass-thru tests so that vmap over
    the interval-coeffs axis traces a real (non-zero-length) batch."""
    real = jnp.ones((1, *data_shape), dtype=dtype) * 0.5
    intv_lo = jnp.zeros((1, *data_shape), dtype=dtype)
    intv_hi = jnp.ones((1, *data_shape), dtype=dtype)
    enc = MixedIntervalPolynomial(
        real_coeffs=real,
        interval_coeffs=Interval(intv_lo, intv_hi),
        dim=1,
    )
    return enc


@pytest.mark.parametrize("dtype", _DTYPES)
def test_pass_thru_pushforward_fun_squeeze_structural(dtype):
    """Squeeze drops a size-1 axis on each coefficient. Use an enclosure
    with both real + interval coeffs so the interval-branch vmap also
    executes."""
    enc = _enclosure_with_intervals((1, 3), dtype)
    tr = Interval(jnp.full(enc.data_shape, -100.0, dtype), jnp.full(enc.data_shape, 100.0, dtype))
    inter = ie.IntermediateEnclosure(enclosure=enc, trust_region=tr)
    fn = ie._pass_thru_pushforward_fun(jax.lax.squeeze_p)
    result = fn(inter, dimensions=(0,))[0]
    np.testing.assert_array_equal(result.trust_region.lower, tr.lower[0])
    np.testing.assert_array_equal(result.trust_region.upper, tr.upper[0])
    out = result.enclosure
    # Per-coeff shape (1, 3) → (3,) after squeeze on axis 0.
    assert out.real_coeffs.shape == (1, 3)
    assert out.interval_coeffs.lower.shape == (1, 3)
    assert np.array_equal(
        np.asarray(out.real_coeffs[0]),
        np.asarray(jax.lax.squeeze(enc.real_coeffs[0], dimensions=(0,))),
    )
    assert np.array_equal(
        np.asarray(out.interval_coeffs.lower[0]),
        np.asarray(jax.lax.squeeze(enc.interval_coeffs.lower[0], dimensions=(0,))),
    )


@pytest.mark.parametrize("dtype", _DTYPES)
def test_pass_thru_pushforward_fun_transpose_structural(dtype):
    """Transpose permutes axes on each coeff (real + interval branches)."""
    enc = _enclosure_with_intervals((2, 3), dtype)
    tr = Interval(jnp.full(enc.data_shape, -100.0, dtype), jnp.full(enc.data_shape, 100.0, dtype))
    inter = ie.IntermediateEnclosure(enclosure=enc, trust_region=tr)
    fn = ie._pass_thru_pushforward_fun(jax.lax.transpose_p)
    result = fn(inter, permutation=(1, 0))[0]
    np.testing.assert_array_equal(result.trust_region.lower, tr.lower.T)
    np.testing.assert_array_equal(result.trust_region.upper, tr.upper.T)
    out = result.enclosure
    assert out.real_coeffs.shape == (1, 3, 2)
    assert out.interval_coeffs.upper.shape == (1, 3, 2)
    assert np.array_equal(
        np.asarray(out.real_coeffs[0]),
        np.asarray(jnp.transpose(enc.real_coeffs[0], (1, 0))),
    )
    assert np.array_equal(
        np.asarray(out.interval_coeffs.upper[0]),
        np.asarray(jnp.transpose(enc.interval_coeffs.upper[0], (1, 0))),
    )


@pytest.mark.parametrize(
    "dtype,target",
    [
        (jnp.float64, jnp.float32),
        (jnp.float32, jnp.float64),
        (jnp.float32, jnp.float16),
        (jnp.float32, jnp.int32),
        (jnp.float32, jnp.bool_),
    ],
)
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("batched", [False, True])
def test_bounds_rejects_dtype_conversions(dtype, target, compiled, batched):
    """Casts of bounded values must fail, including inside a nested JIT call."""
    from jnp_bounds.autobounds import taylor_bounds

    forward = lambda x: x.astype(target)
    build = taylor_bounds(
        jax.jit(forward) if compiled else forward,
        2,
        composition_algorithm="generic",
        batched=batched,
    )
    build = jax.jit(build) if compiled else build
    centers = jnp.full((2, 1) if batched else (1,), 1.25, dtype)
    with pytest.raises(
        NotImplementedError, match="No enclosure transfer rule for convert_element_type"
    ):
        build(centers, trust_region_size=dtype(0.5))


# ─── 10. _broadcast_in_dim_pushforward_fun soundness ──────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
def test_broadcast_in_dim_pushforward_applies_to_each_coeff(dtype):
    """``_broadcast_in_dim_pushforward_fun`` must broadcast each coefficient
    via jax.lax.broadcast_in_dim. Verify against a hand-broadcast result on
    a non-degenerate enclosure (multi-coeff)."""
    # Build a 1-D dim=1 deg=1 enclosure: 2 real coeffs, scalar shape.
    real = jnp.asarray([[1.0], [3.0]], dtype=dtype)  # shape (2, 1)
    empty = jnp.asarray([], dtype=dtype).reshape(0, 1)
    enc = MixedIntervalPolynomial(
        real_coeffs=real, interval_coeffs=Interval(empty, empty), dim=1
    )
    tr = Interval(jnp.asarray([0.0], dtype=dtype), jnp.asarray([1.0], dtype=dtype))
    inter = ie.IntermediateEnclosure(enclosure=enc, trust_region=tr)
    # Broadcast (1,) → (1, 4): broadcast_dimensions=(1,)
    out_enc = ie._broadcast_in_dim_pushforward_fun(inter, shape=(2, 4), broadcast_dimensions=(1,))[
        0
    ].enclosure
    # Each coeff (shape (1,)) gets broadcast to shape (2, 4).
    assert out_enc.real_coeffs.shape == (2, 2, 4)
    expected_c0 = jax.lax.broadcast_in_dim(real[0], (2, 4), (1,))
    expected_c1 = jax.lax.broadcast_in_dim(real[1], (2, 4), (1,))
    assert np.array_equal(np.asarray(out_enc.real_coeffs[0]), np.asarray(expected_c0))
    assert np.array_equal(np.asarray(out_enc.real_coeffs[1]), np.asarray(expected_c1))


# ─── 11. pushforward_funs: numeric exercise of arithmetic ops ─────────


@pytest.mark.parametrize("dtype", _DTYPES)
def test_pushforward_funs_add_two_constants_numeric(dtype):
    """The dispatch entry for add_p, applied to two constant IntermediateEnclosures,
    must produce the elementwise sum (real-only, exact)."""
    tr = Interval(jnp.zeros((1,), dtype=dtype), jnp.ones((1,), dtype=dtype))
    arithmetic = ea.TaylorEnclosureArithmetic(
        composition_algorithm="generic", max_degree=2, trust_region=tr
    )
    funs = ie.pushforward_funs(arithmetic)
    a = ie.constant_intermediate_enclosure(jnp.asarray([2.0, -1.0], dtype=dtype), dim=1)
    b = ie.constant_intermediate_enclosure(jnp.asarray([0.5, 4.0], dtype=dtype), dim=1)
    out_enc = funs[jax.lax.add_p](a, b)[0].enclosure
    # Constants only have a degree-0 (single real) coefficient.
    assert out_enc.real_coeffs.shape[0] == 1
    assert np.allclose(
        np.asarray(out_enc.real_coeffs[0]),
        np.asarray([2.5, 3.0]),
        atol=4 * np.finfo(np.asarray(out_enc.real_coeffs).dtype).eps,
    )


@pytest.mark.parametrize("dtype", _DTYPES)
def test_pushforward_funs_neg_numeric(dtype):
    """Negation must flip sign on each coefficient."""
    tr = Interval(jnp.zeros((1,), dtype=dtype), jnp.ones((1,), dtype=dtype))
    arithmetic = ea.TaylorEnclosureArithmetic(
        composition_algorithm="generic", max_degree=2, trust_region=tr
    )
    funs = ie.pushforward_funs(arithmetic)
    a = ie.constant_intermediate_enclosure(jnp.asarray([2.0, -0.5], dtype=dtype), dim=1)
    out_enc = funs[jax.lax.neg_p](a)[0].enclosure
    assert np.array_equal(np.asarray(out_enc.real_coeffs[0]), np.asarray([-2.0, 0.5]))


@pytest.mark.parametrize("dtype", _DTYPES)
def test_pow_binding_rejects_runtime_exponent(dtype):
    from jnp_bounds.autobounds import taylor_bounds

    build = taylor_bounds(
        lambda exponent, x: jax.lax.pow(x, exponent), 2, composition_algorithm="generic"
    )
    with pytest.raises(NotImplementedError, match="static exponent"):
        jax.jit(
            lambda exponent: build(exponent, jnp.ones((1,), dtype), trust_region_size=dtype(0.5))
        )(dtype(1.5))


# ─── 13. _elementwise_pushforward_fun numeric on constant input ───────


@pytest.mark.parametrize("dtype", _DTYPES)
def test_elementwise_pushforward_fun_exp_bracket_holds_on_trust_region(dtype):
    """``_elementwise_pushforward_fun`` wraps an enclosure-generator
    against an intermediate (enclosure + trust_region). For the identity
    input enclosure x (degree-1, coeffs [0, 1]) over a small trust region,
    the resulting MIP must bracket the true exp(x) at sampled points."""
    rng = np.random.default_rng(seed=20260513)
    radius = 0.25
    tr = Interval(jnp.asarray([-radius], dtype=dtype), jnp.asarray([radius], dtype=dtype))
    arithmetic = ea.TaylorEnclosureArithmetic(
        composition_algorithm="generic", max_degree=2, trust_region=tr
    )
    # At target degree two, the identity has fixed constant and linear terms.
    real = jnp.asarray([[0.0], [1.0]], dtype=dtype)
    empty = jnp.empty((0, 1), dtype=dtype)
    enc_x = MixedIntervalPolynomial(real, Interval(empty, empty), dim=1)
    inter = ie.IntermediateEnclosure(enclosure=enc_x, trust_region=tr)

    fn = ie._elementwise_pushforward_fun(arithmetic, bindings.Binding("exp"))
    out_enc = fn(inter)[0].enclosure

    # Bracket-check at sampled points x ∈ [-radius, radius] (the trust region).
    # Reconstruct the MIP as a polynomial in x; interval coeffs contribute a
    # worst-case ± at their multiplied monomial. For dim=1 degree=2:
    # exponents are [(0,), (1,), (2,)] — first num_real are real, rest are intervals.
    n_samples = 256
    xs = jnp.asarray(rng.uniform(-radius, radius, size=(n_samples,)), dtype=dtype)
    real = np.asarray(out_enc.real_coeffs)  # (n_real, 1)
    n_real = out_enc.num_real_coeffs
    lo_ic = np.asarray(out_enc.interval_coeffs.lower)  # (n_intv, 1)
    hi_ic = np.asarray(out_enc.interval_coeffs.upper)  # (n_intv, 1)
    # Exponents for dim=1 degree=2: (0,), (1,), (2,).
    from jnp_bounds.utils.dim_degree_coefficients import (
        dim_coeff_len_to_degree_cache,
        dim_degree_to_exponents_cache,
    )

    deg = dim_coeff_len_to_degree_cache[(1, out_enc.num_coeffs)]
    exps = np.asarray(dim_degree_to_exponents_cache.np[(1, deg)][0])
    xs_np = np.asarray(xs)
    truth = np.exp(xs_np)
    # Polynomial-of-monomials lower/upper at each sample point.
    lower = np.zeros_like(xs_np)
    upper = np.zeros_like(xs_np)
    for i in range(n_real):
        m = xs_np ** int(exps[i, 0])
        lower += float(real[i, 0]) * m
        upper += float(real[i, 0]) * m
    for j in range(out_enc.num_interval_coeffs):
        m = xs_np ** int(exps[n_real + j, 0])
        # Interval coeff [lo, hi] times monomial m: get [min, max] elementwise.
        a = float(lo_ic[j, 0]) * m
        b = float(hi_ic[j, 0]) * m
        lower += np.minimum(a, b)
        upper += np.maximum(a, b)
    eps = np.finfo(np.asarray(real).dtype).eps
    slack = 32 * eps * np.maximum(np.abs(truth), 1.0)
    assert np.all(lower <= truth + slack), (
        f"lower bound violated: max gap {np.max(lower - truth - slack)}"
    )
    assert np.all(truth <= upper + slack), (
        f"upper bound violated: max gap {np.max(truth - upper - slack)}"
    )


def _interpreter_context(dtype, *, batched=False, trace_hook=None):
    from jnp_bounds.interpreter import Context

    shape = (2, 1) if batched else (1,)
    region = Interval(jnp.full(shape, -0.25, dtype), jnp.full(shape, 0.25, dtype))
    make_arithmetic = lambda region: ea.TaylorEnclosureArithmetic(
        2, region, composition_algorithm="generic"
    )
    arithmetic = make_arithmetic(region if not batched else jax.tree.map(lambda v: v[0], region))
    return Context(
        arithmetic,
        make_arithmetic,
        region,
        bindings.snapshot(),
        batched=batched,
        trace_hook=trace_hook,
    )


@pytest.mark.parametrize("dtype", _DTYPES)
def test_interpreter_native_multiple_results_and_dropvar(dtype):
    """Native point rules obey multiple_results even when one result is dropped."""
    import jax.extend as jex

    from jnp_bounds import tracing
    from jnp_bounds.interpreter import Value, evaluate

    primitive = jex.core.Primitive("point_pair")
    primitive.multiple_results = True
    primitive.def_impl(lambda x: (x, x + 1))
    primitive.def_abstract_eval(lambda aval: (aval, aval))
    point = jnp.asarray([2.0], dtype)
    context = _interpreter_context(dtype)
    graph = tracing.plan(jax.make_jaxpr(lambda x: primitive.bind(x)[1])(point), context.registry)
    outputs = evaluate(graph, (Value(ie.constant_intermediate_enclosure(point, dim=1)),), context)
    assert len(outputs) == 1
    assert outputs[0].intermediate.enclosure.real_coeffs.shape == (1, 1)
    np.testing.assert_array_equal(outputs[0].intermediate.constant_value(), point + 1)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_recursive_call_preserves_static_magnitude_and_shared_outputs(dtype):
    from jnp_bounds import tracing
    from jnp_bounds.interpreter import Value, evaluate

    nested = jax.jit(jax.jit(lambda weight, exponent, x: (weight, exponent.reshape(1), x)))
    weight = jnp.asarray([[2.0]], dtype)
    exponent = jnp.asarray(1.5, dtype)
    points = jnp.asarray([[0.1], [0.2]], dtype)
    context = _interpreter_context(dtype, batched=True)
    graph = tracing.plan(jax.make_jaxpr(nested)(weight, exponent, points[0]), context.registry)
    magnitude = jnp.abs(weight)
    outputs = evaluate(
        graph,
        (
            Value(ie.constant_intermediate_enclosure(weight, dim=1), magnitude=magnitude),
            Value(ie.constant_intermediate_enclosure(exponent, dim=1), static=exponent),
            Value(ie.constant_intermediate_enclosure(points, dim=1), mapped=True),
        ),
        context,
    )
    assert outputs[0].magnitude is magnitude
    assert not outputs[0].mapped and not outputs[1].mapped and outputs[2].mapped
    np.testing.assert_array_equal(outputs[1].static, exponent.reshape(1))
    assert outputs[2].intermediate.enclosure.real_coeffs.shape == (1, 2, 1)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_interpreter_reports_invalid_rule_output_with_source(dtype, monkeypatch):
    from jnp_bounds import tracing
    from jnp_bounds.interpreter import Value, evaluate

    context = _interpreter_context(dtype)
    center = jnp.asarray([0.0], dtype)
    graph = tracing.plan(jax.make_jaxpr(jnp.sin)(center), context.registry, path=("shape_check",))
    identity = MixedIntervalPolynomial(
        jnp.asarray([[0.0], [1.0]], dtype),
        Interval(jnp.empty((0, 1), dtype), jnp.empty((0, 1), dtype)),
        dim=1,
    )
    monkeypatch.setattr(
        ie,
        "apply",
        lambda *args, **kwargs: (
            ie.constant_intermediate_enclosure(jnp.zeros((2,), dtype), dim=1),
        ),
    )
    with pytest.raises(ValueError, match=r"shape_check: sin.*Expected output shape"):
        evaluate(graph, (Value(ie.IntermediateEnclosure(identity)),), context)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_degree_zero_query_value_stays_mapped_through_nested_call(dtype):
    from jnp_bounds.autobounds import taylor_bounds

    centers = jnp.asarray([[0.1], [0.4]], dtype)
    forward = jax.jit(lambda x: jax.jit(lambda v: (v**0 + x, jnp.asarray(3.0, dtype)))(x))
    bounds, shared = jax.jit(
        taylor_bounds(forward, 2, composition_algorithm="generic", batched=True)
    )(centers, trust_region_size=dtype(0.25))
    from jnp_bounds import interval_arithmetic as ia

    for endpoint in ia.endpoints(bounds(centers)):
        np.testing.assert_array_equal(endpoint, 1 + centers)
    for endpoint in ia.endpoints(shared(centers)):
        np.testing.assert_array_equal(endpoint, jnp.full((2,), 3, dtype))


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("optimize", [False, True])
def test_interpreter_observes_actual_fused_operation(dtype, optimize, monkeypatch):
    """A hook observes one source span when fused, or original steps if disabled."""
    from dataclasses import replace

    from jnp_bounds import graph_optimizations, tracing
    from jnp_bounds.interpreter import Value, evaluate

    point = jnp.asarray([2.0], dtype)
    events = []
    context = replace(
        _interpreter_context(dtype, trace_hook=lambda *event: events.append(event)),
        optimize=optimize,
    )
    graph = tracing.plan(jax.make_jaxpr(lambda x: (x + 1) + 2)(point), context.registry)
    fused_operation = tracing.Operation(
        tuple(graph.closed.jaxpr.eqns),
        tuple(graph.closed.jaxpr.invars),
        tuple(graph.closed.jaxpr.outvars),
    )
    fusion = graph_optimizations.Fusion(
        fused_operation,
        len(graph.operations),
        lambda values, need_range: (
            ie.constant_intermediate_enclosure(values[0].intermediate.constant_value() + 3, dim=1),
        ),
    )
    monkeypatch.setattr(graph_optimizations, "candidates", lambda *args: {0: (fusion,)})
    outputs = evaluate(graph, (Value(ie.constant_intermediate_enclosure(point, dim=1)),), context)
    np.testing.assert_array_equal(outputs[0].intermediate.constant_value(), point + 3)
    assert len(events) == (1 if optimize else 2)
    assert len(events[0][0].eqns) == (2 if optimize else 1)
    assert events[0][0].outvars == (
        fused_operation.outvars if optimize else graph.operations[0].outvars
    )


@pytest.mark.parametrize("dtype", _DTYPES)
def test_exp_of_multiterm_dot_contains_native_and_reuses_eager_trace(dtype):
    from jnp_bounds import mixed_polynomials_arithmetic as ipoly
    from jnp_bounds.autobounds import taylor_bounds

    signs = jnp.array([[1.0, -1.0]], dtype)
    rows = jnp.stack([signs, signs])

    def forward(x):
        lhs, rhs = (1 + x) * rows, x * signs
        return jnp.exp(jax.lax.dot_general(lhs, rhs, (((1, 2), (0, 1)), ((), ()))))

    build = taylor_bounds(forward, 1, composition_algorithm="generic")
    x0 = jnp.zeros(1, dtype)
    bound = build(x0, trust_region_size=dtype(0.5))
    for point in (jnp.array([0.25], dtype), jnp.array([-0.25], dtype)):
        interval = bound(point)
        lower, upper = interval.lower, interval.upper
        truth = forward(point)
        assert jnp.all(lower <= truth) and jnp.all(truth <= upper)
    warm = ipoly.arbitrary_bilinear._cache_size()
    for _ in range(3):
        build(x0, trust_region_size=dtype(0.5))
    assert ipoly.arbitrary_bilinear._cache_size() == warm


@pytest.mark.parametrize("dtype", _DTYPES)
def test_empty_dot_returns_exact_zero(dtype):
    from jnp_bounds.autobounds import taylor_bounds

    def forward(x):
        empty = x[:0]
        return empty @ empty

    bound = taylor_bounds(forward, 2, composition_algorithm="generic")(
        jnp.array([1.0], dtype), trust_region_size=dtype(0.5)
    )
    poly = bound.polynomial_enclosure
    assert poly.num_coeffs == poly.num_real_coeffs == 1
    np.testing.assert_array_equal(poly.real_coeffs, [0.0])


@pytest.mark.no_required_axes
@pytest.mark.parametrize("vector", [False, True])
def test_boundary_reuses_compact_storage_and_regroups_changed_axis(vector):
    from types import SimpleNamespace

    from jnp_bounds import interpreter
    from jnp_bounds.types import ScalarRadius

    shape = (3,) if vector else ()
    region = Interval(-jnp.ones(1), jnp.ones(1))
    arithmetic = ea.TaylorEnclosureArithmetic(1, region, composition_algorithm="generic")
    boxes = Interval(jnp.full((2, 1), -1.), jnp.ones((2, 1)))
    context = SimpleNamespace(arithmetic=arithmetic, region=boxes)
    eqn = jax.make_jaxpr(jnp.negative)(jnp.ones(shape)).jaxpr.eqns[0]
    real = jnp.ones((1, 2, *shape))
    target = -1 if vector else None
    target_shape = (*real.shape[:-1], 1) if vector else real.shape
    for axis, radius_shape in (
        (target, target_shape),
        (None if vector else -1, real.shape if vector else (*real.shape[:-1], 1)),
        (target, (1,)),
    ):
        top = ScalarRadius(real, jnp.ones(radius_shape), axis)
        out = ie.IntermediateEnclosure(MixedIntervalPolynomial(real, top, dim=1))
        (actual,) = interpreter._boundary(eqn, (out,), True, context)
        assert actual.enclosure.interval_coeffs.vector_axis == target
        assert actual.enclosure.interval_coeffs.radius.shape == target_shape
        assert (actual is out) == (axis == target and radius_shape == target_shape)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "left_shape,right_shape,dims",
    [
        ((2,), (3,), (((), ()), ((), ()))),
        ((2, 3, 1), (2, 1, 4), (((2,), (1,)), ((0,), (0,)))),
    ],
)
def test_single_product_dots_use_four_corners(dtype, left_shape, right_shape, dims):
    def varying(shape):
        slope = jnp.ones(shape, dtype)
        top = Interval(slope[None], slope[None])
        poly = MixedIntervalPolynomial(jnp.zeros_like(slope[None]), top, dim=1)
        return ie.IntermediateEnclosure(poly, Interval(-slope, slope))

    left, right = varying(left_shape), varying(right_shape)
    dot = lambda x, y: jax.lax.dot_general(x, y, dims)
    (eqn,) = jax.make_jaxpr(dot)(left.trust_region.lower, right.trust_region.lower).jaxpr.eqns
    region = Interval(-jnp.ones(1, dtype), jnp.ones(1, dtype))
    arithmetic = ea.TaylorEnclosureArithmetic(1, region, composition_algorithm="generic")
    (result,) = ie._dot_general_pushforward_fun(arithmetic)(left, right, eqn.outvars, **eqn.params)
    np.testing.assert_array_equal(result.trust_region.lower, -1.0)
    np.testing.assert_array_equal(result.trust_region.upper, 1.0)
