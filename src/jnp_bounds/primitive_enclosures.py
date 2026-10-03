# Copyright 2023 The autobound Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
A library of Taylor enclosures for various primitive functions.
For now this only supports elementwise functions.
"""

import functools
import math
from collections.abc import Callable

import jax
import jax.numpy as jnp

from jnp_bounds import elementwise_functions as elementwise_functions
from jnp_bounds import interval_arithmetic as ia
from jnp_bounds._softplus_enclosures import (
    softplus_cubic_coefficient_bounds,
    softplus_linear_ratio_bounds,
    softplus_ratio_bounds,
)
from jnp_bounds.types import (
    ElementwiseTaylorEnclosure,
    IntervalRep,
    MixedIntervalPolynomial,
    jax_NDArray,
)
from jnp_bounds.utils.numeric import pow_kth_deriv_sign


def _select_3way_per_index(
    decreasing_val: jax_NDArray,
    increasing_val: jax_NDArray,
    fallback_val: jax_NDArray,
    decreasing_mask: jax_NDArray,
    increasing_mask: jax_NDArray,
) -> jax_NDArray:
    """Per-index pick: decreasing_mask → decreasing_val,
    else increasing_mask → increasing_val, else fallback_val."""
    return jnp.where(
        decreasing_mask,
        decreasing_val,
        jnp.where(increasing_mask, increasing_val, fallback_val),
    )


def endpoint(
    enclosure_if_decreasing: ElementwiseTaylorEnclosure,
    enclosure_if_increasing: ElementwiseTaylorEnclosure,
    fallback_enclosure: ElementwiseTaylorEnclosure,
    decreasing: jax_NDArray,
    increasing: jax_NDArray,
) -> IntervalRep:
    """Pick per-index between three candidate enclosures' last
    (interval-coeff) slot using monotonicity masks."""
    pick = functools.partial(
        _select_3way_per_index, decreasing_mask=decreasing, increasing_mask=increasing
    )
    return ia.map_structure(
        pick,
        enclosure_if_decreasing.interval_coeffs,
        enclosure_if_increasing.interval_coeffs,
        fallback_enclosure.interval_coeffs,
    )


# @functools.partial(jax.jit, static_argnames=('function_id', 'degree'))
def get_elementwise_taylor_enclosure(
    function_id: elementwise_functions.FunctionId,
    x0: jax_NDArray,
    trust_region: IntervalRep,
    degree: int,
) -> ElementwiseTaylorEnclosure:
    """Returns ElementwiseTaylorEnclosure for function with given ID.

    Args:
      function_id: an `elementwise_functions.FunctionId`
      x0: reference point
      trust_region: trust region over which enclosure is valid
      degree: the degree of the returned `ElementwiseTaylorEnclosure`

    Returns:
      an `ElementwiseTaylorEnclosure` for the elementwise function specified by
      `function_id`. Callers are responsible for using Taylor enclosures only
      where the function is differentiable to the requested degree.
    """
    f = elementwise_functions.get_function(function_id)
    deriv_id = function_id.derivative_id(degree)
    deriv_data = elementwise_functions.get_function_data(deriv_id)
    taylor_coefficients = functools.partial(
        elementwise_functions.get_taylor_polynomial_coefficients, function_id, x0=x0
    )

    if function_id == elementwise_functions.SOFTPLUS and degree in (1, 3):
        coeffs = taylor_coefficients(degree)
        lo, hi = ia.endpoints(trust_region)
        if degree == 1:
            left, right = softplus_linear_ratio_bounds(x0, lo), softplus_linear_ratio_bounds(x0, hi)
            interval = (left.lower, right.upper)
        else:
            bound = softplus_cubic_coefficient_bounds(x0, lo, hi)
            interval = (bound.lower, bound.upper)
        return combine_coefficients_and_interval(
            taylor_coefficents=coeffs[:degree],
            final_interval_coeff_lower=interval[0],
            final_interval_coeff_upper=interval[1],
            like=trust_region,
        )

    if deriv_data.monotonically_increasing or deriv_data.monotonically_decreasing:
        return sharp_enclosure_monotonic_derivative(
            x0,
            degree,
            trust_region,
            f,
            taylor_coefficients(degree),
            deriv_data.monotonically_increasing,
        )

    elif degree == 2 and deriv_data.even_symmetric:
        coeffs = taylor_coefficients(degree)
        ratio_bounds_fn = (
            functools.partial(softplus_ratio_bounds, x0)
            if function_id == elementwise_functions.SOFTPLUS
            else None
        )
        return sharp_quadratic_enclosure_even_symmetric_hessian(
            x0, trust_region, f, coeffs, ratio_bounds_fn
        )
    else:
        # For indices where the derivative is monotonically decreasing or
        # monotonically increasing over the trust region, we return the sharp
        # enclosure.  For other indices, we fall back to using the enclosure
        # based on the range of the derivative.
        coeffs = taylor_coefficients(degree)
        enclosure_if_decreasing = sharp_enclosure_monotonic_derivative(
            x0, degree, trust_region, f, coeffs, False
        )
        enclosure_if_increasing = sharp_enclosure_monotonic_derivative(
            x0, degree, trust_region, f, coeffs, True
        )
        decreasing, increasing = deriv_data.monotone_over(trust_region)
        deriv_range = elementwise_functions.get_range(deriv_id, trust_region)
        fallback = bounded_derivative_enclosure(degree, coeffs[:-1], deriv_range)
        final_interval = endpoint(
            enclosure_if_decreasing, enclosure_if_increasing, fallback, decreasing, increasing
        )
        return combine_coefficients_and_interval(
            taylor_coefficents=coeffs[:-1],
            final_interval_coeff_lower=ia.lower(final_interval),
            final_interval_coeff_upper=ia.upper(final_interval),
            like=trust_region,
        )


abs_enclosure = functools.partial(get_elementwise_taylor_enclosure, elementwise_functions.ABS)
exp_enclosure = functools.partial(get_elementwise_taylor_enclosure, elementwise_functions.EXP)
log_enclosure = functools.partial(get_elementwise_taylor_enclosure, elementwise_functions.LOG)
sigmoid_enclosure = functools.partial(
    get_elementwise_taylor_enclosure, elementwise_functions.SIGMOID
)
softplus_enclosure = functools.partial(
    get_elementwise_taylor_enclosure, elementwise_functions.SOFTPLUS
)
swish_enclosure = functools.partial(get_elementwise_taylor_enclosure, elementwise_functions.SWISH)
relu_enclosure = functools.partial(get_elementwise_taylor_enclosure, elementwise_functions.RELU)
leaky_relu_enclosure = functools.partial(
    get_elementwise_taylor_enclosure, elementwise_functions.LEAKY_RELU
)
gelu_enclosure = functools.partial(get_elementwise_taylor_enclosure, elementwise_functions.GELU)
hard_silu_enclosure = functools.partial(
    get_elementwise_taylor_enclosure, elementwise_functions.HARD_SILU
)


@functools.partial(jax.jit, static_argnames=("exponent", "inf_bound", "comparison_fn"))
def _interval_endpoint(
    enc_pos_bound: jax_NDArray,
    enc_neg_bound: jax_NDArray,
    trust_region: IntervalRep,
    exponent: float,
    inf_bound: float,
    comparison_fn: Callable[[jax_NDArray, jax_NDArray], jax_NDArray],
) -> jax_NDArray:
    endpoint_if_always_positive = enc_pos_bound
    if exponent % 1 != 0:
        # If exponent is not an integer, then z**exponent is undefined for z < 0.
        # We return the interval (-inf, inf) in this case.
        endpoint_if_always_negative = inf_bound
        endpoint_if_possibly_zero = endpoint_if_always_negative
    elif exponent < 0:
        endpoint_if_always_negative = enc_neg_bound
        endpoint_if_possibly_zero = inf_bound
    else:
        endpoint_if_always_negative = enc_neg_bound
        endpoint_if_possibly_zero = comparison_fn(
            endpoint_if_always_positive, endpoint_if_always_negative
        )

    return jnp.where(
        ia.lower(trust_region) >= 0,
        endpoint_if_always_positive,
        jnp.where(
            ia.upper(trust_region) <= 0, endpoint_if_always_negative, endpoint_if_possibly_zero
        ),
    )


@functools.partial(jax.jit, static_argnames=("exponent", "i"))
def interval_endpoint(
    enc_pos: ElementwiseTaylorEnclosure,
    enc_neg: ElementwiseTaylorEnclosure,
    trust_region: IntervalRep,
    exponent: float,
    i: int,
) -> jax_NDArray:
    """Returns lower (i == 0) or upper (i == 1) endpoint of interval."""

    # For each index i, the interval between ia.lower(trust_region)[i] and
    # ia.upper(trust_region)[i] either contains zero,
    # or contains only positive values, or contains only negative values.
    # Compute the endpoints for all three cases, and combine the results using
    # jnp.where().
    def cond0(
        enc_pos: ElementwiseTaylorEnclosure,
        enc_neg: ElementwiseTaylorEnclosure,
        trust_region: IntervalRep,
    ) -> jax_NDArray:
        return _interval_endpoint(
            ia.lower(enc_pos.interval_coeffs),
            ia.lower(enc_neg.interval_coeffs),
            trust_region,
            exponent,
            -jnp.inf,
            jnp.minimum,
        )

    def cond1(
        enc_pos: ElementwiseTaylorEnclosure,
        enc_neg: ElementwiseTaylorEnclosure,
        trust_region: IntervalRep,
    ) -> jax_NDArray:
        return _interval_endpoint(
            ia.upper(enc_pos.interval_coeffs),
            ia.upper(enc_neg.interval_coeffs),
            trust_region,
            exponent,
            jnp.inf,
            jnp.maximum,
        )

    if i == 0:
        return cond0(enc_pos, enc_neg, trust_region)
    elif i == 1:
        return cond1(enc_pos, enc_neg, trust_region)
    else:
        raise ValueError(f"Invalid value for i: {i}. Expected 0 or 1.")


# TODO(mstreeter): we could implement pow_enclosure in terms of
# get_elementwise_taylor_enclosure if we allowed FunctionIds to have parameters
# (in this case, the exponent).
def pow_enclosure(
    exponent: float, x0: jax_NDArray, trust_region: IntervalRep, degree: int
) -> ElementwiseTaylorEnclosure:
    """Returns an ElementwiseTaylorEnclosure for x**exponent in terms of x-x0."""
    i_s = jnp.arange(0, degree + 1)
    cs = jnp.cumprod(exponent - i_s)
    cs = jnp.insert(cs[:-1], 0, 1.0)
    factorials = jnp.asarray([math.factorial(i) for i in range(degree + 1)], dtype=x0.dtype)
    taylor_coefficients_at_x0 = cs * jnp.pow(x0, exponent - i_s) / factorials

    # Compute sharp enclosures of x**exponent for the case x > 0 (enc_pos below),
    # and the case x < 0 (enc_neg below).
    #
    # In each of these cases, the (degree)th derivative of x**exponent will
    # either be monotonically increasing or monotonically decreasing.  Compute
    # the sharp enclosures for both cases (increasing or decreasing), then use
    # the sign of the (degree+1)st derivative to determine which one works for
    # the cases x > 0 and x < 0.
    enc_decreasing = sharp_enclosure_monotonic_derivative(
        x0, degree, trust_region, lambda x: x**exponent, taylor_coefficients_at_x0, False
    )
    enc_increasing = sharp_enclosure_monotonic_derivative(
        x0, degree, trust_region, lambda x: x**exponent, taylor_coefficients_at_x0, True
    )
    _deriv_sign_pos = pow_kth_deriv_sign(1, exponent, degree + 1)

    if _deriv_sign_pos >= 0:
        enc_pos = enc_increasing
    else:
        enc_pos = enc_decreasing

    if exponent % 1 != 0:
        enc_neg = MixedIntervalPolynomial.create(
            real_coeffs=jnp.array([]),
            interval_coeffs=ia.from_endpoints(
                jnp.full((degree + 1,), -jnp.inf),
                jnp.full((degree + 1,), jnp.inf),
                like=trust_region,
            ),
            dim=1,
        )
    else:
        _deriv_sign_neg = pow_kth_deriv_sign(-1, exponent, degree + 1)
        if _deriv_sign_neg >= 0:
            enc_neg = enc_increasing
        else:
            enc_neg = enc_decreasing

    _ = interval_endpoint(enc_pos, enc_neg, trust_region, exponent, 0)
    final_interval_coeff_lower = interval_endpoint(enc_pos, enc_neg, trust_region, exponent, 0)
    final_interval_coeff_upper = interval_endpoint(enc_pos, enc_neg, trust_region, exponent, 1)

    return combine_coefficients_and_interval(
        taylor_coefficents=taylor_coefficients_at_x0[:-1],
        final_interval_coeff_lower=final_interval_coeff_lower,
        final_interval_coeff_upper=final_interval_coeff_upper,
        like=trust_region,
    )


def bounded_derivative_enclosure(
    degree: int,
    taylor_coefficients_at_x0: jax_NDArray,
    derivative_bound: IntervalRep,
) -> ElementwiseTaylorEnclosure:
    if len(taylor_coefficients_at_x0) != degree:
        raise ValueError()
    out_dtype = taylor_coefficients_at_x0.dtype
    degree_factorial = jnp.asarray(math.factorial(degree), dtype=out_dtype)

    return combine_coefficients_and_interval(
        taylor_coefficents=taylor_coefficients_at_x0,
        final_interval_coeff_lower=ia.lower(derivative_bound) / degree_factorial,
        final_interval_coeff_upper=ia.upper(derivative_bound) / degree_factorial,
        like=derivative_bound,
    )


def combine_coefficients_and_interval(
    taylor_coefficents: jax_NDArray,
    final_interval_coeff_lower: jax_NDArray,
    final_interval_coeff_upper: jax_NDArray,
    *,
    like: IntervalRep | None = None,
) -> ElementwiseTaylorEnclosure:
    """Combines polynomial coefficients and an interval into an enclosure."""
    if taylor_coefficents.ndim > 1 and taylor_coefficents.shape[1] != 1:
        raise ValueError(taylor_coefficents)

    if final_interval_coeff_lower.ndim < taylor_coefficents.ndim:
        final_interval_coeff_lower = jnp.expand_dims(final_interval_coeff_lower, axis=-1)
        final_interval_coeff_upper = jnp.expand_dims(final_interval_coeff_upper, axis=-1)

    return MixedIntervalPolynomial.create(
        real_coeffs=taylor_coefficents,
        interval_coeffs=ia.from_endpoints(
            final_interval_coeff_lower, final_interval_coeff_upper, like=like
        ),
        dim=1,
    )


def sharp_enclosure_monotonic_derivative(
    x0: jax_NDArray,
    degree: int,
    trust_region: IntervalRep,
    fun: Callable[[jax_NDArray], jax_NDArray],
    taylor_coefficients_at_x0: jax_NDArray,
    increasing: bool,
) -> ElementwiseTaylorEnclosure:
    """Returns sharp degree-k enclosure assuming monotone k-th derivative.

    Args:
      x0: the center point for the Taylor enclosure
      degree: the degree of the enclosure to return
      trust_region: the trust region over which to compute an enclosure
      fun: the function for which to compute a sharp polynomial enclosure
      taylor_coefficients_at_x0: the first (degree+1) coefficients of the
        Taylor series expansion of fun at x0.
      increasing: whether the (degree)th derivative of fun is increasing
        or decreasing

    Returns:
      a sharp ElementwiseTaylorEnclosure for fun
    """
    if degree < 0:
        raise ValueError(degree)
    ratio = functools.partial(taylor_remainder_ratio, x0, degree, fun, taylor_coefficients_at_x0)
    a, b = ia.lower(trust_region), ia.upper(trust_region)
    if increasing:
        final_interval_coeff_lower, final_interval_coeff_upper = ratio(a), ratio(b)
    elif not increasing:
        final_interval_coeff_lower, final_interval_coeff_upper = ratio(b), ratio(a)
    else:
        raise ValueError(increasing)

    return combine_coefficients_and_interval(
        taylor_coefficents=taylor_coefficients_at_x0[:degree],
        final_interval_coeff_lower=final_interval_coeff_lower,
        final_interval_coeff_upper=final_interval_coeff_upper,
        like=trust_region,
    )


def sharp_quadratic_enclosure_even_symmetric_hessian(
    x0: jax_NDArray,
    trust_region: IntervalRep,
    fun: Callable[[jax_NDArray], jax_NDArray],
    taylor_coefficients_at_x0: jax_NDArray,
    ratio_bounds_fn: Callable[[jax_NDArray], IntervalRep] | None = None,
) -> ElementwiseTaylorEnclosure:
    """Returns sharp quadratic enclosure for function with even-symmetric Hessian.

    It's assumed that the Hessian is decreasing at z >= 0.

    Args:
      x0: the center point for the Taylor enclosure
      trust_region: the trust region over which to compute an enclosure
      fun: the elementwise function for which to compute a Taylor enclosure
      taylor_coefficients_at_x0: the first two coefficients of the Taylor
        series expansion of `fun` at x0.
      ratio_bounds_fn: optional outward bounds for the quadratic remainder ratio.
    """
    if ratio_bounds_fn is None:
        scalar_ratio = functools.partial(
            taylor_remainder_ratio, x0, 2, fun, taylor_coefficients_at_x0
        )

        def scalar_ratio_bounds(x: jax_NDArray) -> IntervalRep:
            value = scalar_ratio(x)
            return ia.from_point(value, like=trust_region)

        ratio_bounds_fn = scalar_ratio_bounds

    max_ratio = ratio_bounds_fn(jnp.clip(-x0, ia.lower(trust_region), ia.upper(trust_region)))
    min_ratio_lower = jnp.minimum(
        ia.lower(ratio_bounds_fn(ia.lower(trust_region))),
        ia.lower(ratio_bounds_fn(ia.upper(trust_region))),
    )
    return combine_coefficients_and_interval(
        taylor_coefficents=taylor_coefficients_at_x0[:2],
        final_interval_coeff_lower=min_ratio_lower,
        final_interval_coeff_upper=ia.upper(max_ratio),
        like=trust_region,
    )


def taylor_remainder_ratio(
    x0: jax_NDArray,
    degree: int,
    fun: Callable[[jax_NDArray], jax_NDArray],
    taylor_coefficients_at_x0: jax_NDArray,
    x: jax_NDArray,
) -> jax_NDArray:
    """Returns R_{degree - 1}(x; fun, x0) / (x - x0)**degree."""
    if len(taylor_coefficients_at_x0) != degree + 1:
        raise ValueError(degree, taylor_coefficients_at_x0)
    if taylor_coefficients_at_x0.ndim != 1 and taylor_coefficients_at_x0.shape[1] != 1:
        raise ValueError(taylor_coefficients_at_x0)
    # Let r_k denote the degree k Taylor series remainder.
    #
    # Letting k = degree, we want to return r_{k-1} / (x-x0)**k, but in a way that
    # is numerically stable when x-x0 is small (and that is well-defined when
    # x=x0).
    #
    # We do so using:
    #     r_{k-1} / (x-x0)**k = (r_k + c_k*(x-x0)**k) / (x-x0)**k
    #                         = c_k + r_k / (x-x0)**k.
    f_of_x = fun(x)
    exponents = jnp.arange(0, degree + 1)
    x_minus_x0_to_the_k = jnp.power(x - x0, exponents).reshape(taylor_coefficients_at_x0.shape)
    taylor_of_x = jnp.sum(taylor_coefficients_at_x0 * x_minus_x0_to_the_k, axis=0)
    r_k = f_of_x - taylor_of_x
    denom = jnp.pow(x - x0, degree)
    # Return r_k * 1 / denom, capping the magnitude of 1 / denom at 1e12.
    # TODO(mstreeter): this results in an enclosure that's  not strictly valid when denom is very small.
    # 1e-12 is a Python float — under x64=True with fp32 input, jnp.maximum
    # silently upcasts the result to fp64. Pin to x's dtype.
    eps = jnp.asarray(1e-12, dtype=x.dtype)
    return taylor_coefficients_at_x0[degree] + r_k * jnp.sign(denom) / jnp.maximum(
        eps, jnp.abs(denom)
    )
