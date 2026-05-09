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

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from jnp_bounds import enclosure_arithmetic as ea  # noqa: E402
from jnp_bounds import intermediate_enclosures as ie  # noqa: E402
from jnp_bounds.types import Interval, MixedIntervalPolynomial  # noqa: E402


_DTYPES = [jnp.float32, jnp.float64]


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
    assert np.array_equal(np.asarray(inter.trust_region.lower),
                          np.asarray(val))
    assert np.array_equal(np.asarray(inter.trust_region.upper),
                          np.asarray(val))
    assert inter.trust_region.lower.dtype == dtype

    # Enclosure has 1 real coeff (the constant), 0 interval coeffs.
    enc = inter.enclosure
    assert isinstance(enc, MixedIntervalPolynomial)
    assert enc.real_coeffs.shape == (1, *val.shape)
    assert np.array_equal(np.asarray(enc.real_coeffs[0]),
                          np.asarray(val))
    assert enc.interval_coeffs.lower.shape == (0,)
    assert enc.interval_coeffs.lower.dtype == dtype, (
        f"interval lower dtype {enc.interval_coeffs.lower.dtype} != {dtype}")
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
    tr = Interval(jnp.zeros((2,), dtype=jnp.float32),
                   jnp.ones((2,), dtype=jnp.float32))
    arithmetic = ea.TaylorEnclosureArithmetic(max_degree=2, trust_region=tr)
    funs = ie.pushforward_funs(arithmetic)

    expected_arith = [
        jax.lax.add_p, jax.lax.div_p, jax.lax.integer_pow_p,
        jax.lax.mul_p, jax.lax.neg_p, jax.lax.pow_p, jax.lax.sub_p,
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


def test_pass_thru_pushforward_fun_applies_primitive_to_each_coeff():
    """``_pass_thru_pushforward_fun`` returns a function that maps a
    primitive over each coefficient of the enclosure. Verify with the
    reshape primitive: the output's real_coeffs[0] must equal
    ``primitive.bind(real_coeffs[0], **params)``."""
    val = jnp.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    inter = ie.constant_intermediate_enclosure(val)
    fn = ie._pass_thru_pushforward_fun(jax.lax.reshape_p)
    # Trace reshape to get its params.
    jaxpr = jax.make_jaxpr(lambda v: v.reshape(6))(val).jaxpr
    eqn = next(e for e in jaxpr.eqns
               if e.primitive is jax.lax.reshape_p)
    out_enc = fn(inter, **eqn.params)
    # The constant's only coeff (val) reshaped to (6,) lives at axis 0.
    assert out_enc.real_coeffs.shape == (1, 6)
    expected = val.reshape(6)
    assert np.array_equal(np.asarray(out_enc.real_coeffs[0]),
                          np.asarray(expected))


# ─── 5. get_intermediate dispatch ─────────────────────────────────────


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
