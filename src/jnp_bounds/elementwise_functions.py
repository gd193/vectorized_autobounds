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

"""Library that lists properties of various one-dimensional functions."""

import dataclasses
import functools
import math
from collections.abc import Callable
from functools import partial
from typing import Protocol

import jax
import jax.numpy as jnp
from jax.tree_util import register_pytree_node_class

# pylint: disable=g-multiple-import
from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.types import *


class ReductionOp(Protocol):
    def __call__(self, a: jax_NDArray, axis: int) -> jax_NDArray: ...


@dataclasses.dataclass(eq=True, frozen=True)
class FunctionId:
    """An identifier for an one-dimensional function."""

    # Functions are identified by a unique name and a derivative order.  For
    # example, the third derivative of the sigmoid function has name == 'sigmoid'
    # and derivative_order == 3.
    #
    # In some cases, multiple FunctionIDs refer to the same mathematical function.
    # For example, the sigmoid function can be represented by the FunctionId
    # with name == 'sigmoid' and derivative_order == 0, or by the FunctionId
    # with name == 'softplus' and derivative_order == 1.
    name: str
    derivative_order: int = 0
    # x_min and x_max specify the domain of function.
    x_min: float = -jnp.inf
    x_max: float = jnp.inf

    def derivative_id(self, order: int):
        """Returns `FunctionID` for order `order` derivative of this function."""
        return FunctionId(
            self.name, self.derivative_order + order, x_min=self.x_min, x_max=self.x_max
        )

    def tree_flatten(self):
        """Flattens the object into a list of children and auxiliary data."""
        children = (self.derivative_order, self.x_min, self.x_max)
        aux_data = (self.name,)
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data: tuple[str], children: tuple[int, float, float]):
        """Reconstructs the object from auxiliary data and children."""
        (name,) = aux_data
        derivative_order, x_min, x_max = children
        return cls(name=name, derivative_order=derivative_order, x_min=x_min, x_max=x_max)


# Register the class with JAX's PyTree utility
register_pytree_node_class(FunctionId)


@dataclasses.dataclass(eq=True, frozen=True)
class FunctionData:
    """An object that lists properties of a one-dimensional function."""

    # The lists of local minima and maxima include all minima/maxima over the
    # domain of the function, in ascending order.
    local_minima: tuple[float, ...]
    local_maxima: tuple[float, ...]
    monotonically_decreasing: bool = False
    monotonically_increasing: bool = False
    even_symmetric: bool = False  # whether f(x) = f(-x) for all x.

    @functools.partial(jax.jit, static_argnames=("self",))
    def monotone_over(self, region: IntervalRep) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Returns jnp.ndarray showing whether the function is monotone over `region`.

        Args:
          region: an `IntervalRep`
        Returns:
          a pair of boolean jnp.ndarray `(decreasing, increasing)`, where the
          elements of `decreasing` (resp `increasing`) indicate whether the
          function is monotonically decreasing (resp increasing) over the interval
          specified by the corresponding elements of `region`.
        """
        x_min = ia.lower(region)[None]
        x_max = ia.upper(region)[None]
        local_minima = jnp.asarray(self.local_minima)
        local_maxima = jnp.asarray(self.local_maxima)
        extrema = jnp.concatenate([local_minima, local_maxima])

        # Handle the edge case of no extrema at all.
        if extrema.shape[0] == 0:
            always_decreasing = jnp.full(x_min.shape, self.monotonically_decreasing, dtype=bool)
            always_increasing = jnp.full(x_min.shape, self.monotonically_increasing, dtype=bool)
            return always_decreasing, always_increasing

        is_minimum_flags = jnp.concatenate(
            [
                jnp.ones_like(local_minima, dtype=bool),
                jnp.zeros_like(local_maxima, dtype=bool),
            ]
        )
        sort_idxs = jnp.argsort(extrema)
        sorted_extrema = extrema[sort_idxs]
        is_minimum = is_minimum_flags[sort_idxs]

        # The boundaries are -inf, all extrema, and +inf.
        interval_lower_bounds = jnp.insert(sorted_extrema, 0, -jnp.inf)
        interval_upper_bounds = jnp.append(sorted_extrema, jnp.inf)

        # To reach a minimum, the function must be decreasing.
        # To reach a maximum, it must be increasing.
        # After a minimum, it becomes increasing.
        # After a maximum, it becomes decreasing.
        is_decreasing_interval = jnp.concatenate([is_minimum[:1], ~is_minimum])
        is_increasing_interval = jnp.concatenate([~is_minimum[:1], is_minimum])

        # x_min and x_max are (n,), bounds are (b+1,) -> broadcast with [None]
        # containment_mask[i, j] is True if region `i` is inside monotonic interval `j`.
        containment_mask = jnp.logical_and(
            x_min[:, None] >= interval_lower_bounds[None, :],
            x_max[:, None] <= interval_upper_bounds[None, :],
        )

        # checks for each row (each input region) if any `True` values align with is_decreasing/is_increasing
        decreasing = jnp.any(
            jnp.logical_and(containment_mask, is_decreasing_interval[None, :]), axis=1
        )
        increasing = jnp.any(
            jnp.logical_and(containment_mask, is_increasing_interval[None, :]), axis=1
        )
        return decreasing, increasing


# FunctionIds for various elementwise functions.
ABS = FunctionId("abs")
EXP = FunctionId("exp")
LOG = FunctionId("log", x_min=0.0)
SIGMOID = FunctionId("sigmoid")
SOFTPLUS = FunctionId("softplus")
SWISH = FunctionId("swish")
RELU = FunctionId("relu")
LEAKY_RELU = FunctionId("leaky_relu")
GELU = FunctionId("gelu")
HARD_SILU = FunctionId("hard_silu")

FUNCTION_NAME_MAP = {
    ABS.name: 0,
    EXP.name: 1,
    LOG.name: 2,
    SIGMOID.name: 3,
    SOFTPLUS.name: 4,
    SWISH.name: 5,
    RELU.name: 6,
    LEAKY_RELU.name: 7,
    GELU.name: 8,
    HARD_SILU.name: 9,
}


def get_function(function_id: FunctionId) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Returns a callable version of a function with a given `FunctionId`."""
    function_index = FUNCTION_NAME_MAP.get(function_id.name)
    if function_index is None:
        raise NotImplementedError(f"Function '{function_id.name}' not implemented.")

    def get_abs_fn(x: jax_NDArray) -> jax_NDArray:
        def derivative_0(x: jax_NDArray) -> jax_NDArray:
            return jnp.abs(x)

        def derivative_1(x: jax_NDArray) -> jax_NDArray:
            return jnp.sign(x)

        def derivative_2(x: jax_NDArray) -> jax_NDArray:
            return jnp.zeros_like(x)

        def derivative_3(x: jax_NDArray) -> jax_NDArray:
            return jnp.zeros_like(x)

        return jax.lax.switch(
            function_id.derivative_order,
            [derivative_0, derivative_1, derivative_2, derivative_3],
            x,
        )

    def get_exp_fn(x: jax_NDArray) -> jax_NDArray:
        return jnp.exp(x)

    def get_log_fn(x: jax_NDArray) -> jax_NDArray:
        k = function_id.derivative_order
        sign = (k % 2) * 2 - 1  # 1 if k odd, -1 if k even
        if k == 0:
            return jnp.log(x)
        else:
            return sign * jnp.asarray(math.factorial(k - 1), dtype=x.dtype) * jnp.power(x, -k)

    def get_sigmoid_fn(x: jax_NDArray) -> jax_NDArray:
        return _sigmoid_derivative(function_id.derivative_order, x)

    def get_softplus_fn(x: jax_NDArray) -> jax_NDArray:
        return _softplus_derivative(function_id.derivative_order, x)

    def get_swish_fn(x: jax_NDArray) -> jax_NDArray:
        return _swish_derivative(function_id.derivative_order, x)

    switch_branches = [
        get_abs_fn,
        get_exp_fn,
        get_log_fn,
        get_sigmoid_fn,
        get_softplus_fn,
        get_swish_fn,
        lambda x: _relu_derivative(function_id.derivative_order, x),
        lambda x: _leaky_relu_derivative(function_id.derivative_order, x),
        lambda x: _gelu_derivative(function_id.derivative_order, x),
        lambda x: _hard_silu_derivative(function_id.derivative_order, x),
    ]

    def return_fn(x: jax_NDArray) -> jax_NDArray:
        # Function identity is static. Evaluate in the input arithmetic, not
        # fp64 followed by a cast: those are different rounded computations.
        return switch_branches[function_index](x).astype(x.dtype)

    return return_fn


def get_function_data(function_id: FunctionId) -> FunctionData:
    """Gets `FunctionData` given `FunctionId`."""
    if function_id.name == EXP.name:
        return FunctionData((), (), monotonically_increasing=True)
    elif function_id.name == LOG.name:
        k = function_id.derivative_order
        # The domain of the log function is (0, infinity).  Over this domain,
        # none of the derivatives have any local extrema.
        return FunctionData(
            (),
            (),
            monotonically_decreasing=(k % 2 == 1),
            monotonically_increasing=(k % 2 == 0),
        )
    elif function_id.name == SIGMOID.name:
        # Sigmoid is 1st derivative of softplus, so kth derivative of sigmoid is
        # (k+1)st derivative of softplus.
        return get_function_data(SOFTPLUS.derivative_id(1 + function_id.derivative_order))
    elif function_id in _FUNCTION_DATA:
        return _FUNCTION_DATA[function_id]
    else:
        raise NotImplementedError(function_id)


@functools.partial(jax.jit, static_argnames=("function_id", "degree"))
def get_taylor_polynomial_coefficients(
    function_id: FunctionId, degree: int, x0: jnp.ndarray
) -> jnp.ndarray:
    """Returns the Taylor polynomial coefficients for a given function at `x0`.
    Args:
      function_id: a `FunctionId`
      degree: the degree of the Taylor polynomial whose coefficients we return
      x0: jnp.ndarray (n,) the reference point
    Returns:
      jnp.ndarray (degree+1, n) of Taylor polynomial coefficients
    """

    def compute_coeff(i: int) -> jnp.ndarray:
        f_deriv = get_function(function_id.derivative_id(i))
        return f_deriv(x0) / jnp.asarray(math.factorial(i), dtype=x0.dtype)

    if x0.shape == ():
        coefficients = jnp.zeros((degree + 1,), dtype=x0.dtype)
    else:
        coefficients = jnp.zeros((degree + 1, x0.shape[0]), dtype=x0.dtype)
    for i in range(degree + 1):
        coefficients = coefficients.at[i].set(compute_coeff(i))
    return coefficients


def _extreme_value(
    f: Callable[[jnp.ndarray], jnp.ndarray],
    x_min: jnp.ndarray,
    x_max: jnp.ndarray,
    sorted_local_extrema: jnp.ndarray,
    elementwise_comparison: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
    reduction_op: ReductionOp,
    invalid_value: float,
):
    if sorted_local_extrema.shape[0] == 0:
        return elementwise_comparison(f(x_min), f(x_max))
    boundary_extremum = elementwise_comparison(f(x_min), f(x_max))
    f_vals_extrema = jax.vmap(f)(sorted_local_extrema)
    mask = jnp.logical_and(
        x_min[:, None] <= sorted_local_extrema[None, :],
        sorted_local_extrema[None, :] <= x_max[:, None],
    )
    # If an extremum is outside replace its val with invalid_value (-jnp.inf for max, jnp.inf for min)
    internal_extrema = jnp.where(mask, f_vals_extrema[None, :], invalid_value)
    internal_extrema = reduction_op(internal_extrema, axis=1)

    return elementwise_comparison(boundary_extremum, internal_extrema)


def maximum_value(
    f: Callable[[jnp.ndarray], jnp.ndarray],
    x_min: jnp.ndarray,
    x_max: jnp.ndarray,
    sorted_local_maxima: jnp.ndarray,
) -> jnp.ndarray:
    """Returns maximum value of `f` over `[x_min, x_max]`."""
    return _extreme_value(f, x_min, x_max, sorted_local_maxima, jnp.maximum, jnp.max, -jnp.inf)


def minimum_value(
    f: Callable[[jnp.ndarray], jnp.ndarray],
    x_min: jnp.ndarray,
    x_max: jnp.ndarray,
    sorted_local_minima: jnp.ndarray,
) -> jnp.ndarray:
    """Returns minimum value of `f` over `[x_min, x_max]`."""
    return _extreme_value(f, x_min, x_max, sorted_local_minima, jnp.minimum, jnp.min, jnp.inf)


def _get_range(
    f: Callable[[jnp.ndarray], jnp.ndarray],
    x_min: jnp.ndarray,
    x_max: jnp.ndarray,
    local_minima: jnp.ndarray,
    local_maxima: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Returns the minimum and maximum values of `f` over the interval `[x_min, x_max]`."""
    f_vals_minima = jax.vmap(f)(local_minima)
    f_vals_maxima = jax.vmap(f)(local_maxima)
    if x_min.shape == ():
        x_min = x_min[None]
    if x_max.shape == ():
        x_max = x_max[None]
    sorted_local_minima = local_minima[jnp.argsort(f_vals_minima, descending=False)]
    sorted_local_maxima = local_maxima[jnp.argsort(f_vals_maxima, descending=True)]
    minval = minimum_value(f, x_min, x_max, sorted_local_minima)
    maxval = maximum_value(f, x_min, x_max, sorted_local_maxima)
    return minval, maxval


def get_range(function_id: FunctionId, trust_region: IntervalRep) -> IntervalRep:
    """Returns exact range of specified function over `trust_region`."""
    f = get_function(function_id)
    function_data = get_function_data(function_id)
    # local_minima/maxima are Python floats; jnp.asarray defaults to fp64 under
    # x64=True, which silently widens the returned interval. Pin to trust_region's dtype.
    out_dtype = trust_region.dtype
    return ia.from_endpoints(
        *_get_range(
            f,
            ia.lower(trust_region),
            ia.upper(trust_region),
            jnp.asarray(function_data.local_minima, dtype=out_dtype),
            jnp.asarray(function_data.local_maxima, dtype=out_dtype),
        ),
        like=trust_region,
    )


def _sigmoid(x: jnp.ndarray) -> jnp.ndarray:
    return jnp.where(x >= 0, 1 / (1 + jnp.exp(-x)), jnp.exp(x) / (1 + jnp.exp(x)))


def _sigmoid_derivative(order: int, x: jnp.ndarray) -> jnp.ndarray:
    """Returns the (elementwise) derivative of a specified order."""
    # Note: we could make this work for arbitrary order using autodiff, but we
    # don't because this module is backend-agnostic, and we don't have a way to
    # do autodiff in a backend-agnostic way.
    # Note by EV: should refactor this as vec autobound only supports jax
    s = _sigmoid(x)
    sm = _sigmoid(-x)

    def case_0():
        return s

    def case_1():
        return s * sm

    def case_2():
        return s * sm * (1 - 2 * s)

    def case_3():
        return s * sm * ((1 - 2 * s) ** 2 - 2 * s * sm)

    def case_4():
        return s * sm * (1 - 2 * s) * ((1 - 2 * s) ** 2 - 2 * s * sm) + s * sm * (
            -4 * (1 - 2 * s) * s * sm - 2 * s * sm * (1 - 2 * s)
        )

    branches = [case_0, case_1, case_2, case_3, case_4]
    result = jax.lax.switch(order, branches)
    return result


def _softplus(x: jnp.ndarray) -> jnp.ndarray:
    return jax.nn.softplus(x)


@partial(jax.jit, static_argnames=("order",))
def _softplus_derivative(order: int, x: jnp.ndarray) -> jnp.ndarray:
    if order == 0:
        return _softplus(x)
    elif order == 1:
        # Match JAX's AD rule, not an algebraically equivalent sigmoid with
        # different rounding. JVP is expanded at tracing time and remains fusible.
        return jax.jvp(_softplus, (x,), (jnp.ones_like(x),))[1]
    else:
        return _sigmoid_derivative(order - 1, x)


def _swish(x: jnp.ndarray) -> jnp.ndarray:
    return x * _sigmoid(x)


@partial(jax.jit, static_argnames=("order",))
def _swish_derivative(order: int, x: jnp.ndarray) -> jnp.ndarray:
    if order == 0:
        return _swish(x)
    else:
        return order * _sigmoid_derivative(order - 1, x) + x * _sigmoid_derivative(order, x)


def _relu_derivative(order: int, x: jnp.ndarray) -> jnp.ndarray:
    if order == 0:
        return jnp.maximum(0, x)
    elif order == 1:
        return jnp.where(x > 0, 1.0, 0.0)
    else:
        return jnp.zeros_like(x)


def _leaky_relu_derivative(order: int, x: jnp.ndarray, alpha: float = 0.01) -> jnp.ndarray:
    if order == 0:
        return jnp.where(x > 0, x, alpha * x)
    elif order == 1:
        return jnp.where(x > 0, 1.0, alpha)
    else:
        return jnp.zeros_like(x)


def _gelu_derivative(order: int, x: jnp.ndarray) -> jnp.ndarray:
    # GELU(x) = x * Phi(x)
    # Phi(x) = 0.5 * (1 + erf(x/sqrt(2)))
    # phi(x) = exp(-x^2/2) / sqrt(2*pi)
    # f' = Phi(x) + x * phi(x)
    # f'' = phi(x) * (2 - x^2)
    # f''' = x * phi(x) * (x^2 - 4)
    if order == 0:
        return 0.5 * x * (1 + jax.scipy.special.erf(x / jnp.sqrt(2.0)))
    elif order == 1:
        return 0.5 * (1 + jax.scipy.special.erf(x / jnp.sqrt(2.0))) + x * jax.scipy.stats.norm.pdf(
            x
        )
    elif order == 2:
        return jax.scipy.stats.norm.pdf(x) * (2.0 - x**2)
    elif order == 3:
        return x * jax.scipy.stats.norm.pdf(x) * (x**2 - 4.0)
    else:
        # For n >= 2, with probabilists' Hermite polynomials He_n,
        #   d^n[x Phi(x)] = (-1)^(n-2) (He_{n-2}(x) - He_n(x)) phi(x).
        # Build the static-order recurrence directly: this is vectorized over any
        # x shape, preserves its dtype, and remains valid while lax.switch traces
        # every function branch under jit.
        hermite = [jnp.ones_like(x), x]
        for n in range(1, order):
            hermite.append(x * hermite[-1] - n * hermite[-2])
        sign = -1.0 if order % 2 else 1.0
        return sign * (hermite[order - 2] - hermite[order]) * jax.scipy.stats.norm.pdf(x)


def _hard_silu_derivative(order: int, x: jnp.ndarray) -> jnp.ndarray:
    # hard_silu(x) = x * clip((x+3)/6, 0, 1)
    hs = jnp.clip((x + 3.0) / 6.0, 0.0, 1.0)
    if order == 0:
        return x * hs
    elif order == 1:
        # d/dx (x * clip((x+3)/6, 0, 1))
        # = clip((x+3)/6, 0, 1) + x * (1/6 if -3 < x < 3 else 0)
        h_prime = jnp.where(jnp.logical_and(x > -3.0, x < 3.0), 1.0 / 6.0, 0.0)
        return hs + x * h_prime
    elif order == 2:
        # d/dx (hs + x * h_prime)
        # = h_prime + h_prime + x * h_double_prime (which is 0)
        return 2.0 * jnp.where(jnp.logical_and(x > -3.0, x < 3.0), 1.0 / 6.0, 0.0)
    else:
        return jnp.zeros_like(x)


# Dict from FunctionId to FunctionData.
_FUNCTION_DATA = {
    # ABS
    ABS: FunctionData((0.0,), (), even_symmetric=True),
    ABS.derivative_id(1): FunctionData((), (), monotonically_increasing=True),
    ABS.derivative_id(2): FunctionData((), (), even_symmetric=True),
    ABS.derivative_id(3): FunctionData((), (), even_symmetric=True),
    # SOFTPLUS
    SOFTPLUS: FunctionData((), (), monotonically_increasing=True),
    SOFTPLUS.derivative_id(1): FunctionData((), (), monotonically_increasing=True),
    SOFTPLUS.derivative_id(2): FunctionData((), (0.0,), even_symmetric=True),
    SOFTPLUS.derivative_id(3): FunctionData((1.3169578969249405,), (-1.3169578969249423,)),
    SOFTPLUS.derivative_id(4): FunctionData((0.0,), (-2.292431669561122, 2.2924316695611195)),
    SOFTPLUS.derivative_id(5): FunctionData(
        (-0.8426329481295408, 3.1443184061547065), (-3.144318406154709, 0.8426329481295388)
    ),
    # SWISH
    SWISH: FunctionData((-1.278464542761141,), ()),
    SWISH.derivative_id(1): FunctionData((-2.399357280515326,), (2.399357280515324,)),
    SWISH.derivative_id(2): FunctionData((-3.4358409935350243, 3.4358409935350225), (0.0,)),
    SWISH.derivative_id(3): FunctionData(
        (-4.429235100557346, 1.0319582417807385), (-1.0319582417807402, 4.429235100557342)
    ),
    SWISH.derivative_id(4): FunctionData((0.0,), (-1.8197756117249821, 1.8197756117249804)),
    SWISH.derivative_id(5): FunctionData(
        (-0.7177419231466055, 2.5062894864026024), (-2.506289486402605, 0.7177419231466035)
    ),
    # RELU
    RELU: FunctionData((), (), monotonically_increasing=True),
    RELU.derivative_id(1): FunctionData((), (), monotonically_increasing=True),
    RELU.derivative_id(2): FunctionData((), (), even_symmetric=True),
    RELU.derivative_id(3): FunctionData((), (), even_symmetric=True),
    # LEAKY_RELU
    LEAKY_RELU: FunctionData((), (), monotonically_increasing=True),
    LEAKY_RELU.derivative_id(1): FunctionData((), (), monotonically_increasing=True),
    LEAKY_RELU.derivative_id(2): FunctionData((), (), even_symmetric=True),
    LEAKY_RELU.derivative_id(3): FunctionData((), (), even_symmetric=True),
    # GELU
    GELU: FunctionData((-0.751,), ()),  # Approx local min
    GELU.derivative_id(1): FunctionData((-1.706,), ()),  # Approx local min
    GELU.derivative_id(2): FunctionData((-2.0, 2.0), (0.0,), even_symmetric=True),
    # HARD_SILU
    HARD_SILU: FunctionData((-1.5,), ()),
    HARD_SILU.derivative_id(1): FunctionData((-3.0,), ()),
    HARD_SILU.derivative_id(2): FunctionData(
        (), (), even_symmetric=True
    ),  # Constant 1/3 on [-3, 3], 0 otherwise
}
