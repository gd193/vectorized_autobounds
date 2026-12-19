"""Uniform enclosure transfer rules and elemental composition adapters."""

from __future__ import annotations

import functools
import math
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
    return_value_range: bool = True,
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
            if not return_value_range or intermediate.value_range is None
            else interval_arithmetic.map_structure(broadcast_ndarray, intermediate.value_range),
        ),
    )


def constant_intermediate_enclosure(
    val: jax_NDArray, *, dim: int, like: IntervalRep | None = None
) -> IntermediateEnclosure:
    val = jnp.asarray(val)
    # An untyped empty array would promote fp32 coefficients under x64.
    empty = jnp.empty((0, *val.shape), dtype=val.dtype)
    return IntermediateEnclosure(
        enclosure=MixedIntervalPolynomial(
            jnp.expand_dims(val, axis=0), interval_arithmetic.from_point(empty, like=like), dim=dim
        ),
        value_range=interval_arithmetic.from_point(val, like=like),
    )


@functools.cache
def _dot_bilinear(assume_product, params):
    return functools.partial(
        interval_arithmetic.arbitrary_bilinear,
        bilinear=functools.partial(
            jax.lax.dot_general, **interval_arithmetic.full_precision(dict(params))
        ),
        assume_product=assume_product,
    )


def _dot_general_pushforward_fun(
    arithmetic: enclosure_arithmetic.TaylorEnclosureArithmetic, *, return_value_range: bool = True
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
            if return_value_range and lhs_is_point and rhs.num_coeffs == rhs.num_real_coeffs == 1:
                value_range = interval_arithmetic.from_point(
                    result.real_coeffs[0], like=result.interval_coeffs
                )
            elif return_value_range and varying.value_range is not None:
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
                value_range = cast(
                    IntervalRep,
                    interval_arithmetic.matrix_multiplication(
                        lhs_range, rhs_range, point_weights=point_weights, **params
                    ),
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
                if return_value_range
                else None,
            ),
        )

    return fun


def _value_range(intermediate, arithmetic):
    value = intermediate.value_range
    if value is None:
        return arithmetic.value_range(intermediate.enclosure)
    return value


def _elementwise_pushforward_fun(
    arithmetic,
    binding: bindings.Binding,
    *,
    supplied_ranges: bool = True,
    query_region=None,
    return_value_range: bool = True,
):
    f = arithmetic.get_elementwise_fun(
        binding.primitive,
        params=binding.params,
        query_region=query_region,
        return_value_range=return_value_range,
    )

    def g(intermediate, **params):
        result = f(intermediate.enclosure, intermediate.value_range if supplied_ranges else None)
        return (result if return_value_range else IntermediateEnclosure(result),)

    return g


def _pass_thru_pushforward_fun(primitive, *, return_value_range: bool = True):
    def fun(intermediate, *, outvars: list[jex.core.Var] | None = None, **params):
        array_fun = functools.partial(primitive.bind, **params)
        interval_fun = None
        if primitive is jax.lax.reduce_sum_p:
            interval_fun = functools.partial(interval_arithmetic.sum, axis=params["axes"])
        elif primitive is jax.lax.reduce_window_sum_p:
            interval_fun = functools.partial(
                interval_arithmetic.sum_window,
                fn=array_fun,
                terms=math.prod(params["window_dimensions"]),
            )
        value_range = intermediate.value_range if return_value_range else None
        if value_range is not None:
            value_range = (
                interval_fun(value_range)
                if interval_fun is not None
                else interval_arithmetic.map_structure(array_fun, value_range)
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


_ARITHMETIC_RULES = {
    jax.lax.add_p: ("add", interval_arithmetic.add),
    jax.lax.mul_p: ("multiply", interval_arithmetic.multiply),
    jax.lax.neg_p: ("negative", interval_arithmetic.negative),
    jax.lax.sub_p: ("subtract", interval_arithmetic.subtract),
}


def _pushforward_rule(primitive, arithmetic, *, return_value_range: bool = True):
    """Bind only the transfer rule selected by this equation."""
    if primitive in _PASS_THRU_PRIMITIVES:
        return _pass_thru_pushforward_fun(primitive, return_value_range=return_value_range)
    if primitive is jax.lax.dot_general_p:
        return _dot_general_pushforward_fun(arithmetic, return_value_range=return_value_range)
    if primitive is jax.lax.broadcast_in_dim_p:
        return functools.partial(
            _broadcast_in_dim_pushforward_fun, return_value_range=return_value_range
        )
    methods = _ARITHMETIC_RULES.get(primitive)
    if methods is None:
        return None
    method, interval_fun = methods
    polynomial_fun = getattr(arithmetic, method)

    def rule(*args, **params):
        poly = polynomial_fun(*(arg.enclosure for arg in args))
        ranges = tuple(arg.value_range for arg in args)
        image = (
            interval_fun(*ranges)
            if return_value_range and all(r is not None for r in ranges)
            else None
        )
        return (IntermediateEnclosure(poly, image),)

    return rule


def apply(
    operation: Operation,
    values: tuple[Value, ...],
    arithmetic: enclosure_arithmetic.TaylorEnclosureArithmetic,
    binding: bindings.Binding | None,
    *,
    supplied_ranges: bool,
    query_region: IntervalRep | None = None,
    return_value_range: bool = True,
) -> tuple[IntermediateEnclosure, ...]:
    """Apply one uniform rule, keeping operand-specific metadata in the adapter.

    Elemental bindings select their provider independently of the graph primitive.
    A binding can consume static parameter operands after its first (bounded)
    operand; those parameters have already been resolved by the registry.
    """
    inputs = tuple(value.intermediate for value in values)
    if binding is not None:
        return _elementwise_pushforward_fun(
            arithmetic,
            binding,
            supplied_ranges=supplied_ranges,
            query_region=query_region,
            return_value_range=return_value_range,
        )(inputs[0])
    if len(operation.eqns) != 1:
        raise NotImplementedError("An unbound multi-equation operation has no transfer rule")
    eqn = operation.eqns[0]
    rule = _pushforward_rule(eqn.primitive, arithmetic, return_value_range=return_value_range)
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
