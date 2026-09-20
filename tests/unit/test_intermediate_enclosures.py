"""Hardened unit tests for ``jnp_bounds.intermediate_enclosures``.

The module's main contributions:
  - ``constant_intermediate_enclosure``: builds a degenerate-interval
    intermediate from a scalar/array literal. Dtype contract + structural.
  - ``register_elementwise_primitive`` / ``_register_elementwise_function``:
    state-mutating registry. Test that the expected primitives are
    registered after import (no production code edits — just inspection).
  - ``pushforward_funs``: returns a dispatch dict from primitive →
    enclosure-generating function. Structural test: every elementwise
    primitive in the project's registry must appear, plus the bilinear
    + pass-through groups.
  - ``_broadcast_in_dim_pushforward_fun``: smoke + soundness via
    map_over_enclosure on a small fixture.

Coverage scope: intermediate dispatch surface only. End-to-end taylor-
bound tests live in ``tests/integration/test_taylor_bounds_mlp.py``.
"""

from __future__ import annotations

import os
import sys
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from jnp_bounds import enclosure_arithmetic as ea
from jnp_bounds import intermediate_enclosures as ie
from jnp_bounds.types import Interval, MixedIntervalPolynomial

_DTYPES = [jnp.float32, jnp.float64]


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("case", ["fixed", "variable_lhs", "matrix_rhs", "batched", "algorithm"])
def test_affine_dot_orientation_and_precision(dtype, case, monkeypatch):
    """Swap only fixed matrix-vector terms; preserve interval/fallback routes."""
    w = jnp.ones((2, 4, 3) if case == "batched" else (4, 3), dtype)
    x = jnp.ones((2, 3) if case == "batched" else (3, 2) if case == "matrix_rhs" else (3,), dtype)
    dims = (((2,), (1,)), ((0,), (0,))) if case == "batched" else (((1,), (0,)), ((), ()))
    precision = (jax.lax.Precision.HIGH, jax.lax.Precision.HIGHEST)
    if case == "algorithm":
        precision = (
            jax.lax.DotAlgorithmPreset.F32_F32_F32
            if dtype == jnp.float32
            else jax.lax.DotAlgorithmPreset.F64_F64_F64
        )
    params = {"dimension_numbers": dims, "precision": precision, "preferred_element_type": dtype}
    eqn = jax.make_jaxpr(lambda w, x: jax.lax.dot_general(w, x, **params))(w, x).jaxpr.eqns[0]
    lhs, rhs = map(ie.constant_intermediate_enclosure, (w, x))
    rhs = ie.IntermediateEnclosure(
        MixedIntervalPolynomial.create(jnp.stack((x, x)), Interval(-x[None], x[None]), dim=1)
    )
    if case == "variable_lhs":
        lhs = ie.IntermediateEnclosure(
            MixedIntervalPolynomial.create(jnp.stack((w, w)), lhs.enclosure.interval_coeffs, dim=1)
        )
    arithmetic = Mock()
    ie._dot_general_pushforward_fun(arithmetic)(lhs, rhs, eqn.outvars, **eqn.params)
    bilinear = arithmetic.arbitrary_bilinear.call_args.args[2]
    traced = jax.make_jaxpr(bilinear)(w, x).jaxpr
    if case == "fixed":
        dot = traced.eqns[0]
        assert dot.primitive is jax.lax.dot_general_p
        assert dot.invars == traced.invars[::-1]
        assert dot.params["dimension_numbers"] == (((0,), (1,)), ((), ()))
        assert dot.params["precision"] == precision[::-1]
        assert dot.params["preferred_element_type"] == np.dtype(dtype)
    else:
        # Nested jits are part of the existing fallback; inspect their dot.
        def dots(jaxpr):
            for e in jaxpr.eqns:
                if e.primitive is jax.lax.dot_general_p:
                    yield e
                elif "jaxpr" in e.params:
                    yield from dots(e.params["jaxpr"].jaxpr)

        (dot,) = dots(traced)
        assert dot.params == eqn.params

    if case != "variable_lhs":
        from jnp_bounds import interval_arithmetic as ia

        # Constant matrices must never use generic interval bilinear arithmetic,
        # including matrix RHS, batched contractions and explicit algorithms.
        def forbidden(*args, **kwargs):
            raise AssertionError("constant matrix routed through arbitrary_bilinear")

        monkeypatch.setattr(ia, "arbitrary_bilinear", forbidden)
        interval = Interval(-x, x)
        actual = bilinear(w, interval)
        expected = ia.matrix_multiplication(w, interval, **params)
        np.testing.assert_array_equal(actual.lower, expected.lower)
        np.testing.assert_array_equal(actual.upper, expected.upper)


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
def test_constant_intermediate_enclosure_structural(dtype):
    """Structural: returned IntermediateEnclosure has
      - real_coeffs == [val] expanded along axis 0
      - empty interval_coeffs (zero-length)
      - trust_region = [val, val] (degenerate)
    Dtype must be preserved."""
    val = jnp.asarray([1.0, 2.0, 3.0], dtype=dtype)
    inter = ie.constant_intermediate_enclosure(val)

    # Trust region is the degenerate point [val, val].
    assert np.array_equal(np.asarray(inter.trust_region.lower), np.asarray(val))
    assert np.array_equal(np.asarray(inter.trust_region.upper), np.asarray(val))
    assert inter.trust_region.lower.dtype == dtype

    # Enclosure has 1 real coeff (the constant), 0 interval coeffs.
    enc = inter.enclosure
    assert isinstance(enc, MixedIntervalPolynomial)
    assert enc.real_coeffs.shape == (1, *val.shape)
    assert np.array_equal(np.asarray(enc.real_coeffs[0]), np.asarray(val))
    assert enc.interval_coeffs.lower.shape == (0,)
    assert enc.interval_coeffs.lower.dtype == dtype, (
        f"interval lower dtype {enc.interval_coeffs.lower.dtype} != {dtype}"
    )
    assert enc.interval_coeffs.upper.dtype == dtype


@pytest.mark.parametrize("dtype", _DTYPES)
def test_constant_intermediate_enclosure_scalar_input(dtype):
    """Scalar input — real_coeffs gets a leading axis of length 1."""
    val = jnp.asarray(0.5, dtype=dtype)
    inter = ie.constant_intermediate_enclosure(val)
    assert inter.enclosure.real_coeffs.shape == (1,)
    assert float(inter.enclosure.real_coeffs[0]) == 0.5
    assert inter.trust_region.lower.dtype == dtype


# ─── 2. _ELEMENTWISE_PRIMITIVE_ENCLOSURES registry ────────────────────


@pytest.mark.no_required_axes  # registry membership; dtype-irrelevant
def test_elementwise_primitive_registry_has_core_primitives():
    """The module must register enclosure functions for every JAX
    primitive that the autobounds engine knows how to push through.
    Locks in the dispatch surface so a regression that drops one of
    these surfaces loudly."""
    expected = {
        jax.lax.abs_p,
        jax.lax.cbrt_p,
        jax.lax.exp_p,
        jax.lax.log_p,
        jax.lax.logistic_p,
        jax.lax.rsqrt_p,
        jax.lax.sqrt_p,
    }
    registered = set(ie._ELEMENTWISE_PRIMITIVE_ENCLOSURES.keys())
    missing = expected - registered
    assert not missing, f"missing primitives: {missing}"


@pytest.mark.no_required_axes  # registry mutation; dtype-irrelevant
def test_register_elementwise_primitive_adds_entry():
    """Adding a fresh primitive should appear in the registry. Use a
    throwaway primitive name to avoid leaking state into other tests."""
    import jax.extend as jex

    name = "_test_only_throwaway_prim"
    p = jex.core.Primitive(name)
    p.def_abstract_eval(lambda x: jax.core.ShapedArray(x.shape, x.dtype))

    def fake_enclosure(x0, trust_region, degree):
        # Not actually called, just registered.
        return None

    try:
        ie.register_elementwise_primitive(p, fake_enclosure)
        assert ie._ELEMENTWISE_PRIMITIVE_ENCLOSURES[p] is fake_enclosure
    finally:
        ie._ELEMENTWISE_PRIMITIVE_ENCLOSURES.pop(p, None)


# ─── 3. pushforward_funs dispatch dict ────────────────────────────────


@pytest.mark.no_required_axes  # dispatch dict membership; dtype-irrelevant
def test_pushforward_funs_includes_arithmetic_and_elementwise():
    """The returned dict must dispatch:
    - core arithmetic primitives (add, mul, neg, sub, div, pow,
      integer_pow)
    - bilinear primitives (dot_general; broadcast_in_dim)
    - all registered elementwise primitives
    - all pass-through primitives (reshape, squeeze, transpose, etc.)
    """
    rng = np.random.default_rng(seed=20240507)
    val = jnp.asarray(rng.normal(size=(2,)), dtype=jnp.float32)
    tr = Interval(jnp.zeros((2,), dtype=jnp.float32), jnp.ones((2,), dtype=jnp.float32))
    arithmetic = ea.TaylorEnclosureArithmetic(max_degree=2, trust_region=tr)
    funs = ie.pushforward_funs(arithmetic)

    expected_arith = [
        jax.lax.add_p,
        jax.lax.div_p,
        jax.lax.integer_pow_p,
        jax.lax.mul_p,
        jax.lax.neg_p,
        jax.lax.pow_p,
        jax.lax.sub_p,
    ]
    for prim in expected_arith:
        assert prim in funs, f"missing arithmetic primitive {prim}"

    assert jax.lax.dot_general_p in funs
    assert jax.lax.broadcast_in_dim_p in funs

    # All registered elementwise primitives must be present.
    for prim in ie._ELEMENTWISE_PRIMITIVE_ENCLOSURES:
        assert prim in funs, f"missing elementwise primitive {prim}"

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
    inter = ie.constant_intermediate_enclosure(val)
    fn = ie._pass_thru_pushforward_fun(jax.lax.reshape_p)
    # Trace reshape to get its params.
    jaxpr = jax.make_jaxpr(lambda v: v.reshape(6))(val).jaxpr
    eqn = next(e for e in jaxpr.eqns if e.primitive is jax.lax.reshape_p)
    out_enc = fn(inter, **eqn.params)
    # The constant's only coeff (val) reshaped to (6,) lives at axis 0.
    assert out_enc.real_coeffs.shape == (1, 6)
    expected = val.reshape(6)
    assert np.array_equal(np.asarray(out_enc.real_coeffs[0]), np.asarray(expected))


# ─── 5. get_intermediate dispatch ─────────────────────────────────────


@pytest.mark.no_required_axes  # jaxpr-introspection / Literal dispatch; dtype-irrelevant
def test_get_intermediate_returns_constant_for_literal():
    """``get_intermediate`` falls back to ``constant_intermediate_enclosure``
    for jaxpr Literals. Construct one via jax.make_jaxpr."""
    import jax.extend as jex

    # Build a jaxpr that involves a literal so we can extract one.
    def f(x):
        return x + 3.5

    jaxpr = jax.make_jaxpr(f)(jnp.asarray(0.0)).jaxpr
    # Find a Literal in the eqns.
    literal = None
    for eqn in jaxpr.eqns:
        for invar in eqn.invars:
            if isinstance(invar, jex.core.Literal):
                literal = invar
                break
        if literal is not None:
            break
    if literal is None:
        pytest.skip("no Literal in this jaxpr — JAX inlined the constant")
    inter = ie.get_intermediate(literal, var_to_intermediate={})
    # Must produce a degenerate-interval IntermediateEnclosure.
    assert float(inter.trust_region.lower) == float(inter.trust_region.upper)
    assert float(inter.trust_region.lower) == float(literal.val)


# ─── 6. get_intermediate Var branch ───────────────────────────────────


@pytest.mark.no_required_axes  # dispatch via dict lookup; dtype-irrelevant
def test_get_intermediate_returns_mapped_intermediate_for_var():
    """When invar is a jex.core.Var, ``get_intermediate`` must return the
    mapped IntermediateEnclosure verbatim — by identity, not a copy."""
    jaxpr = jax.make_jaxpr(lambda x: x + 1.0)(jnp.asarray(0.0)).jaxpr
    var = jaxpr.invars[0]
    sentinel = ie.constant_intermediate_enclosure(jnp.asarray(7.0))
    out = ie.get_intermediate(var, var_to_intermediate={var: sentinel})
    assert out is sentinel, "Var branch must return the mapped object by identity"


# ─── 7. _PASS_THRU_PRIMITIVES registry membership ─────────────────────


@pytest.mark.no_required_axes  # frozenset membership; dtype-irrelevant
def test_pass_thru_primitives_registry_locked_in():
    """Pin the pass-through primitive set. Dropping one silently breaks
    every jaxpr that uses that primitive in a bound walk."""
    expected = {
        jax.lax.convert_element_type_p,
        jax.lax.reshape_p,
        jax.lax.reduce_sum_p,
        jax.lax.reduce_window_sum_p,
        jax.lax.squeeze_p,
        jax.lax.transpose_p,
    }
    registered = set(ie._PASS_THRU_PRIMITIVES)
    missing = expected - registered
    assert not missing, f"missing pass-thru primitives: {missing}"


# ─── 8. _register_elementwise_function adds a rewrite rule ─────────────


@pytest.mark.no_required_axes  # registry mutation; dtype-irrelevant
def test_register_elementwise_function_adds_rewrite_rules_per_dtype():
    """``_register_elementwise_function`` must (a) register the primitive
    in ``_ELEMENTWISE_PRIMITIVE_ENCLOSURES`` and (b) append rewrite-rule
    callables that yield jaxpr-pattern pairs for both fp32 and fp64
    (mixed-precision dispatch depends on dtype-aware rules)."""
    rules_before = len(ie._JAXPR_REWRITE_RULES)
    prim_before = set(ie._ELEMENTWISE_PRIMITIVE_ENCLOSURES.keys())
    names_before = set(ie._PRIMITIVE_NAMES)

    def my_unique_fn_for_test(x):
        return x * x

    def my_fake_enclosure(x0, trust_region, degree):
        return None

    try:
        ie._register_elementwise_function(my_unique_fn_for_test, my_fake_enclosure)
        # Two rewrite rules added (one per dtype).
        assert len(ie._JAXPR_REWRITE_RULES) == rules_before + 2
        # One new primitive registered.
        new_prims = set(ie._ELEMENTWISE_PRIMITIVE_ENCLOSURES.keys()) - prim_before
        assert len(new_prims) == 1
        new_prim = next(iter(new_prims))
        assert ie._ELEMENTWISE_PRIMITIVE_ENCLOSURES[new_prim] is my_fake_enclosure
        # The latest rule callable must be invokable and return two jaxprs.
        rule = ie._JAXPR_REWRITE_RULES[-1]
        pattern_jaxpr, replacement_jaxpr = rule()
        import jax.extend as jex

        assert isinstance(pattern_jaxpr, jex.core.Jaxpr)
        assert isinstance(replacement_jaxpr, jex.core.Jaxpr)
    finally:
        # Restore state — never leak registry mutations.
        ie._JAXPR_REWRITE_RULES[:] = ie._JAXPR_REWRITE_RULES[:rules_before]
        for p in set(ie._ELEMENTWISE_PRIMITIVE_ENCLOSURES.keys()) - prim_before:
            ie._ELEMENTWISE_PRIMITIVE_ENCLOSURES.pop(p, None)
        ie._PRIMITIVE_NAMES.clear()
        ie._PRIMITIVE_NAMES.update(names_before)


# ─── 9. _pass_thru_pushforward_fun on squeeze/transpose ────────────────


def _enclosure_with_intervals(data_shape, dtype):
    """Build a tiny MIP with both real and interval coeffs matching the
    given per-coeff data_shape. Used by pass-thru tests so that vmap over
    the interval-coeffs axis traces a real (non-zero-length) batch."""
    real = jnp.ones((1, *data_shape), dtype=dtype) * 0.5
    intv_lo = jnp.zeros((1, *data_shape), dtype=dtype)
    intv_hi = jnp.ones((1, *data_shape), dtype=dtype)
    enc = MixedIntervalPolynomial.create(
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
    tr = Interval(jnp.zeros((1,), dtype=dtype), jnp.ones((1,), dtype=dtype))
    inter = ie.IntermediateEnclosure(enclosure=enc, trust_region=tr)
    fn = ie._pass_thru_pushforward_fun(jax.lax.squeeze_p)
    out = fn(inter, dimensions=(0,))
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
    tr = Interval(jnp.zeros((1,), dtype=dtype), jnp.ones((1,), dtype=dtype))
    inter = ie.IntermediateEnclosure(enclosure=enc, trust_region=tr)
    fn = ie._pass_thru_pushforward_fun(jax.lax.transpose_p)
    out = fn(inter, permutation=(1, 0))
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


@pytest.mark.parametrize("dtype", _DTYPES)
def test_pass_thru_pushforward_fun_convert_element_type(dtype):
    """convert_element_type changes coeff dtype but preserves values."""
    val = jnp.asarray([1.0, 2.0, 3.0], dtype=dtype)
    inter = ie.constant_intermediate_enclosure(val)
    fn = ie._pass_thru_pushforward_fun(jax.lax.convert_element_type_p)
    target = jnp.float64 if dtype == jnp.float32 else jnp.float32
    out = fn(inter, new_dtype=target, weak_type=False, sharding=None)
    assert out.real_coeffs.dtype == target
    assert np.allclose(np.asarray(out.real_coeffs[0]), np.asarray(val))


# ─── 10. _broadcast_in_dim_pushforward_fun soundness ──────────────────


@pytest.mark.parametrize("dtype", _DTYPES)
def test_broadcast_in_dim_pushforward_applies_to_each_coeff(dtype):
    """``_broadcast_in_dim_pushforward_fun`` must broadcast each coefficient
    via jax.lax.broadcast_in_dim. Verify against a hand-broadcast result on
    a non-degenerate enclosure (multi-coeff)."""
    # Build a 1-D dim=1 deg=1 enclosure: 2 real coeffs, scalar shape.
    real = jnp.asarray([[1.0], [3.0]], dtype=dtype)  # shape (2, 1)
    empty = jnp.asarray([], dtype=dtype).reshape(0, 1)
    enc = MixedIntervalPolynomial.create(
        real_coeffs=real, interval_coeffs=Interval(empty, empty), dim=1
    )
    tr = Interval(jnp.asarray([0.0], dtype=dtype), jnp.asarray([1.0], dtype=dtype))
    inter = ie.IntermediateEnclosure(enclosure=enc, trust_region=tr)
    # Broadcast (1,) → (1, 4): broadcast_dimensions=(1,)
    out_enc = ie._broadcast_in_dim_pushforward_fun(inter, shape=(2, 4), broadcast_dimensions=(1,))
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
    arithmetic = ea.TaylorEnclosureArithmetic(max_degree=2, trust_region=tr)
    funs = ie.pushforward_funs(arithmetic)
    a = ie.constant_intermediate_enclosure(jnp.asarray([2.0, -1.0], dtype=dtype))
    b = ie.constant_intermediate_enclosure(jnp.asarray([0.5, 4.0], dtype=dtype))
    out_enc = funs[jax.lax.add_p](a, b)
    # Constants only have a degree-0 (single real) coefficient.
    assert out_enc.real_coeffs.shape[0] == 1
    assert np.allclose(
        np.asarray(out_enc.real_coeffs[0]),
        np.asarray([2.5, 3.0]),
        atol=4 * np.finfo(np.asarray(out_enc.real_coeffs).dtype).eps,
    )


@pytest.mark.parametrize("dtype", _DTYPES)
def test_pushforward_funs_integer_pow_on_constant_numeric(dtype):
    """integer_pow on a constant intermediate must yield value**y."""
    tr = Interval(jnp.zeros((1,), dtype=dtype), jnp.ones((1,), dtype=dtype))
    arithmetic = ea.TaylorEnclosureArithmetic(max_degree=3, trust_region=tr)
    funs = ie.pushforward_funs(arithmetic)
    a = ie.constant_intermediate_enclosure(jnp.asarray([2.0, 3.0], dtype=dtype))
    out_enc = funs[jax.lax.integer_pow_p](a, y=3)
    assert out_enc.real_coeffs.shape[0] == 1
    assert np.allclose(
        np.asarray(out_enc.real_coeffs[0]),
        np.asarray([8.0, 27.0]),
        atol=4 * np.finfo(np.asarray(out_enc.real_coeffs).dtype).eps,
    )


@pytest.mark.parametrize("dtype", _DTYPES)
def test_pushforward_funs_neg_numeric(dtype):
    """Negation must flip sign on each coefficient."""
    tr = Interval(jnp.zeros((1,), dtype=dtype), jnp.ones((1,), dtype=dtype))
    arithmetic = ea.TaylorEnclosureArithmetic(max_degree=2, trust_region=tr)
    funs = ie.pushforward_funs(arithmetic)
    a = ie.constant_intermediate_enclosure(jnp.asarray([2.0, -0.5], dtype=dtype))
    out_enc = funs[jax.lax.neg_p](a)
    assert np.array_equal(np.asarray(out_enc.real_coeffs[0]), np.asarray([-2.0, 0.5]))


@pytest.mark.parametrize("dtype", _DTYPES)
def test_pushforward_pow_rejects_nonconstant_exponent(dtype):
    """``pushforward_pow`` must raise NotImplementedError when the
    exponent is not a constant intermediate."""
    tr = Interval(jnp.zeros((1,), dtype=dtype), jnp.ones((1,), dtype=dtype))
    arithmetic = ea.TaylorEnclosureArithmetic(max_degree=2, trust_region=tr)
    funs = ie.pushforward_funs(arithmetic)
    base = ie.constant_intermediate_enclosure(jnp.asarray([2.0], dtype=dtype))
    # Build a non-constant exponent: deg-1 enclosure with 2 real coeffs.
    real = jnp.asarray([[1.0], [0.5]], dtype=dtype)
    empty = jnp.asarray([], dtype=dtype).reshape(0, 1)
    enc_exp = MixedIntervalPolynomial.create(
        real_coeffs=real, interval_coeffs=Interval(empty, empty), dim=1
    )
    exp_intermediate = ie.IntermediateEnclosure(enclosure=enc_exp, trust_region=tr)
    with pytest.raises(NotImplementedError):
        funs[jax.lax.pow_p](base, exp_intermediate)


# ─── 12. _conv_general_dilated raises NotImplementedError ──────────────


@pytest.mark.no_required_axes  # raises path; dtype-irrelevant
def test_conv_general_dilated_pushforward_is_non_functional():
    """``_conv_general_dilated_pushforward_fun`` is wired but the surface is
    non-functional: the inner ``pairwise_batched_bilinear`` body raises
    NotImplementedError unconditionally, AND the wrapper call into
    ``arithmetic.arbitrary_bilinear`` is missing the required
    ``output_data_shape`` kwarg, so the call raises TypeError before ever
    reaching the bilinear. Lock either failure in: any attempt to use
    this path must fail loudly, not silently return a bad enclosure."""
    tr = Interval(jnp.zeros((2,), dtype=jnp.float32), jnp.ones((2,), dtype=jnp.float32))
    arithmetic = ea.TaylorEnclosureArithmetic(max_degree=2, trust_region=tr)
    fn = ie._conv_general_dilated_pushforward_fun(arithmetic)
    real = jnp.asarray([[1.0, 2.0]], dtype=jnp.float32)
    empty = jnp.asarray([], dtype=jnp.float32).reshape(0, 2)
    enc = MixedIntervalPolynomial.create(
        real_coeffs=real, interval_coeffs=Interval(empty, empty), dim=2
    )
    inter = ie.IntermediateEnclosure(enclosure=enc, trust_region=tr)
    with pytest.raises((NotImplementedError, TypeError)):
        fn(inter, inter, outvars=[], dimension_numbers=(((0,), (0,)), ((), ())), precision=None)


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
    arithmetic = ea.TaylorEnclosureArithmetic(max_degree=2, trust_region=tr)
    # Build an identity enclosure: P(x) = x, dim=1, degree=1.
    # Real coeffs at degrees [0, ..., N-1] = [const, lin]; here const=0, lin=1.
    # For dim=1 degree=1, num_real_coeffs=1 (degree<1), num_interval_coeffs=1.
    # We use degenerate intervals at the leading degree.
    real_coeffs = jnp.asarray([[0.0]], dtype=dtype)  # constant term = 0
    intv = jnp.asarray([[1.0]], dtype=dtype)  # linear term = 1 (degenerate)
    enc_x = MixedIntervalPolynomial.create(
        real_coeffs=real_coeffs, interval_coeffs=Interval(intv, intv), dim=1
    )
    inter = ie.IntermediateEnclosure(enclosure=enc_x, trust_region=tr)

    get_exp = ie._ELEMENTWISE_PRIMITIVE_ENCLOSURES[jax.lax.exp_p]
    fn = ie._elementwise_pushforward_fun(arithmetic, get_exp)
    out_enc = fn(inter)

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
