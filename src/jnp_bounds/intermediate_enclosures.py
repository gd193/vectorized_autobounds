"""Uniform enclosure transfer rules and elemental backend adapters."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.extend as jex
import jax.numpy as jnp
from jax.core import ShapedArray

from jnp_bounds import enclosure_arithmetic, interval_arithmetic
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.primitives import bindings
from jnp_bounds.types import *

if TYPE_CHECKING:
    from jnp_bounds.interpreter import Value
    from jnp_bounds.tracing import Operation


# Set of primitives that can be applied separately to each coefficient of a
# TaylorEnclosure. Dtype conversions do not commute with polynomial evaluation
# and are unsupported for bounded operands.
_PASS_THRU_PRIMITIVES = frozenset(
    [
        jax.lax.reshape_p,
        jax.lax.slice_p,
        jax.lax.reduce_sum_p,
        jax.lax.reduce_window_sum_p,
        jax.lax.squeeze_p,
        jax.lax.transpose_p,
        # TODO(mstreeter): add more of these
    ]
)


def _broadcast_in_dim_pushforward_fun(
    intermediate: IntermediateEnclosure,
    shape: tuple[int, ...],
    broadcast_dimensions: tuple[int, ...],
    *,
    outvars=None,
    sharding=None,
    need_range=True,
    **params,
) -> tuple[IntermediateEnclosure, ...]:
    """Enclosure-generating function for jax.lax.broadcast_in_dim."""
    enclosure = intermediate.enclosure

    def broadcast_ndarray(a: jax_NDArray) -> jax_NDArray:
        return jax.lax.broadcast_in_dim_p.bind(
            a, shape=shape, broadcast_dimensions=broadcast_dimensions, sharding=sharding, **params
        )

    return (
        IntermediateEnclosure(
            enclosure_arithmetic.map_over_enclosure(enclosure, broadcast_ndarray),
            None
            if not need_range or intermediate.trust_region is None
            else interval_arithmetic.map_structure(broadcast_ndarray, intermediate.trust_region),
        ),
    )


def constant_intermediate_enclosure(
    val: jax_NDArray, *, dim: int, like: IntervalRep | None = None
) -> IntermediateEnclosure:
    val = jnp.asarray(val)
    # Pin empty interval-coeff arrays to val's dtype: under x64=True with
    # fp32 input, jnp.array([]) defaults to fp64 and the dtype mismatch
    # propagates through downstream concatenations (e.g. Group A inner_real
    # construction in enclosure_arithmetic), breaking mixed-precision
    # dispatch.
    empty = jnp.empty((0, *val.shape), dtype=val.dtype)
    return IntermediateEnclosure(
        enclosure=MixedIntervalPolynomial(
            jnp.expand_dims(val, axis=0), interval_arithmetic.from_point(empty, like=like), dim=dim
        ),
        trust_region=interval_arithmetic.from_point(val, like=like),
    )


@functools.cache
def _dot_bilinear(assume_product, params):
    return functools.partial(
        interval_arithmetic.arbitrary_bilinear,
        bilinear=functools.partial(jax.lax.dot_general, **dict(params)),
        assume_product=assume_product,
    )


def _dot_general_pushforward_fun(
    arithmetic: enclosure_arithmetic.TaylorEnclosureArithmetic, *, need_range=True
):
    """Dispatch point-operand contractions separately from polynomial products."""

    def fun(
        lhs_intermediate: IntermediateEnclosure,
        rhs_intermediate: IntermediateEnclosure,
        outvars: list[jex.core.Var],
        point_weights=None,
        **params,
    ):
        if len(outvars) != 1:
            raise NotImplementedError("dot_general with multiple outputs not supported")
        lhs, rhs = lhs_intermediate.enclosure, rhs_intermediate.enclosure
        output = cast(ShapedArray, outvars[0].aval)
        # dot_general pairs equal-sized contraction axes on lhs and rhs.
        contracted_axes = params["dimension_numbers"][0][0]
        terms = math.prod(lhs.data_shape[axis] for axis in contracted_axes)
        if terms == 0:
            zero = jnp.zeros(
                output.shape, dtype=output.dtype, out_sharding=params.get("out_sharding")
            )
            return (constant_intermediate_enclosure(zero, dim=lhs.dim, like=lhs.interval_coeffs),)
        lhs_is_point = lhs.num_coeffs == lhs.num_real_coeffs == 1
        if lhs_is_point or rhs.num_coeffs == rhs.num_real_coeffs == 1:
            arithmetic._validate_taylor_enclosure(lhs)  # pyright: ignore[reportPrivateUsage]
            arithmetic._validate_taylor_enclosure(rhs)  # pyright: ignore[reportPrivateUsage]
            point, poly = (lhs, rhs) if lhs_is_point else (rhs, lhs)
            result = ipoly.matmul_by_point(
                poly,
                point.real_coeffs[0],
                polynomial_on_left=not lhs_is_point,
                output_shape=output.shape,
                output_dtype=output.dtype,
                point_weights=point_weights,
                **params,
            )
            value_range = None
            varying = rhs_intermediate if lhs_is_point else lhs_intermediate
            if need_range and lhs_is_point and rhs.num_coeffs == rhs.num_real_coeffs == 1:
                value_range = interval_arithmetic.from_point(
                    result.real_coeffs[0], like=result.interval_coeffs
                )
            elif need_range and varying.trust_region is not None:
                lhs_range = (
                    lhs.real_coeffs[0]
                    if lhs_is_point
                    else _value_range(lhs_intermediate, arithmetic)
                )
                rhs_range = (
                    rhs.real_coeffs[0]
                    if not lhs_is_point
                    else _value_range(rhs_intermediate, arithmetic)
                )
                value_range = interval_arithmetic.matrix_multiplication(
                    lhs_range, rhs_range, point_weights=point_weights, **params
                )
            return (IntermediateEnclosure(arithmetic._truncate_if_necessary(result), value_range),)

        bilinear = _dot_bilinear(terms == 1, tuple(sorted(params.items())))
        return (
            IntermediateEnclosure(
                arithmetic.arbitrary_bilinear(lhs, rhs, bilinear, output_data_shape=output.shape),
                bilinear(
                    _value_range(lhs_intermediate, arithmetic),
                    _value_range(rhs_intermediate, arithmetic),
                )
                if need_range
                else None,
            ),
        )

    return fun


def _value_range(intermediate, arithmetic):
    value = intermediate.trust_region
    if value is None:
        return arithmetic.value_range(intermediate.enclosure)
    return value


def _elementwise_pushforward_fun(
    arithmetic, binding: bindings.Binding, *, query_region=None, need_range=True
):
    f = arithmetic.get_elementwise_fun(
        binding.primitive,
        params=binding.params,
        query_region=query_region,
        return_intermediate=need_range,
    )

    def g(intermediate, **params):
        result = f(intermediate.enclosure, intermediate.trust_region)
        return (result if need_range else IntermediateEnclosure(result),)

    return g


def _pass_thru_pushforward_fun(primitive, *, need_range=True):
    def fun(intermediate, *, outvars: list[jex.core.Var] | None = None, **params):
        array_fun = functools.partial(primitive.bind, **params)
        interval_fun = None
        if primitive in (
            jax.lax.reduce_sum_p,
            jax.lax.reduce_window_sum_p,
        ):
            # Native dispatch preserves the endpoint primitive's rounding order;
            # ia.sum uses different, outward-rounded arithmetic.
            interval_fun = functools.partial(interval_arithmetic.apply_elementwise_fn, fn=array_fun)
        value_range = intermediate.trust_region if need_range else None
        if value_range is not None:
            value_range = (
                interval_arithmetic.sum(value_range, axis=params["axes"])
                if primitive is jax.lax.reduce_sum_p
                else interval_arithmetic.apply_elementwise_fn(value_range, fn=array_fun)
            )
        return (
            IntermediateEnclosure(
                enclosure_arithmetic.map_over_enclosure(
                    intermediate.enclosure, array_fun, interval_fun=interval_fun
                ),
                value_range,
            ),
        )

    return fun


def pushforward_funs(
    arithmetic: enclosure_arithmetic.TaylorEnclosureArithmetic,
    *,
    need_range=True,
) -> dict[jex.core.Primitive, Callable[..., tuple[IntermediateEnclosure, ...]]]:
    """Structural and arithmetic rules returning ordered enclosure tuples."""

    def wrap(f, interval_fun):
        def g(*args, **params):
            return (
                IntermediateEnclosure(
                    f(*[intermediate.enclosure for intermediate in args]),
                    None
                    if not need_range
                    or any(intermediate.trust_region is None for intermediate in args)
                    else interval_fun(
                        *[_value_range(intermediate, arithmetic) for intermediate in args]
                    ),
                ),
            )

        return g

    primitive_to_enclosure_fun = {
        jax.lax.add_p: wrap(arithmetic.add, interval_arithmetic.add),
        jax.lax.div_p: wrap(
            arithmetic.divide,
            lambda a, b: interval_arithmetic.multiply(a, interval_arithmetic.reciprocal(b)),
        ),
        jax.lax.mul_p: wrap(arithmetic.multiply, interval_arithmetic.multiply),
        jax.lax.neg_p: wrap(arithmetic.negative, interval_arithmetic.negative),
        jax.lax.sub_p: wrap(arithmetic.subtract, interval_arithmetic.subtract),
        # TODO(mstreeter): handle all bilinear primitives in a uniform way.
        jax.lax.dot_general_p: _dot_general_pushforward_fun(arithmetic, need_range=need_range),
        jax.lax.broadcast_in_dim_p: functools.partial(
            _broadcast_in_dim_pushforward_fun, need_range=need_range
        ),
    }
    primitive_to_enclosure_fun.update(
        {
            primitive: _pass_thru_pushforward_fun(primitive, need_range=need_range)
            for primitive in _PASS_THRU_PRIMITIVES
        }
    )
    return primitive_to_enclosure_fun


def supports_batched(
    binding: bindings.Binding | None,
    arithmetic: enclosure_arithmetic.TaylorEnclosureArithmetic,
) -> bool:
    """Whether the elemental backend accepts coefficient-major query batches."""
    return binding is not None and arithmetic.composition_implementation == "warp"


def apply(
    operation: Operation,
    values: tuple[Value, ...],
    arithmetic: enclosure_arithmetic.TaylorEnclosureArithmetic,
    binding: bindings.Binding | None,
    *,
    query_region: IntervalRep | None = None,
    need_range: bool = True,
) -> tuple[IntermediateEnclosure, ...]:
    """Apply one uniform rule, keeping operand-specific metadata in the adapter.

    Elemental bindings select their provider independently of the graph primitive.
    A binding can consume static parameter operands after its first (bounded)
    operand; those parameters have already been resolved by the registry.
    """
    inputs = tuple(value.intermediate for value in values)
    if binding is not None:
        return _elementwise_pushforward_fun(
            arithmetic, binding, query_region=query_region, need_range=need_range
        )(inputs[0])
    if len(operation.eqns) != 1:
        raise NotImplementedError("An unbound multi-equation operation has no transfer rule")
    eqn = operation.eqns[0]
    rule = pushforward_funs(arithmetic, need_range=need_range).get(eqn.primitive)
    if rule is None:
        raise NotImplementedError(f"No enclosure transfer rule for {eqn.primitive}")
    params = eqn.params
    if eqn.primitive is jax.lax.dot_general_p:
        magnitudes = [
            value.point_weights
            for value in values
            if value.point_weights is not None and value.intermediate.is_constant()
        ]
        if len(magnitudes) == 1:
            params = dict(params, point_weights=magnitudes[0])
    return rule(*inputs, outvars=operation.outvars, **params)
