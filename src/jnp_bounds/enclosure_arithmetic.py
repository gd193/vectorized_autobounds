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

"""Code for performing arithmetic on Taylor enclosures."""

from collections.abc import Callable, Mapping

import jax
import jax.numpy as jnp

from jnp_bounds import interval_arithmetic
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.primitives import dispatch, registry
from jnp_bounds.primitives.composition import Params
from jnp_bounds.runtime import stages
from jnp_bounds.types import (
    IntermediateEnclosure,
    IntervalInput,
    IntervalRep,
    MixedIntervalPolynomial,
    TaylorEnclosure,
)

_PRECISION_MODES = {
    "fp32": jnp.float32,
    "fp64": jnp.float64,
}


class TaylorEnclosureArithmetic:
    """Taylor enclosure arithmetic.

    Given a specified trust region and maximum polynomial degree D,
    this class allows you to perform arithmetic operations on
    TaylorEnclosures, and get back TaylorEnclosures of degree <= D.

    What does it mean to perform arithmetic operations on Taylor enclosures?
    Let op(arg_0(x), arg_1(x)) be some binary operation (such as addition or
    multiplication).  Let enclosure_i be a Taylor enclosure for arg_i:

        arg_i(x) in enclosure_i(x)  for x-x0 in trust_region.

    Then, op(enclosure_0, enclosure_1) is a Taylor enclosure f, such that:

        op(arg_0(x), arg_1(x)) in f(x)  for x-x0 in trust_region.

    Inputs are MixedIntervalPolynomial instances. Construct the trust region
    through an interval representation such as Interval(lower, upper).
    """

    def __init__(
        self,
        max_degree: int,
        trust_region: IntervalRep,
        *,
        composition_algorithm: registry.Algorithm,
        precision_mode: str | None = None,
        providers: Mapping[str, str] | registry.Providers | None = None,
    ):
        """Initializer.

        Args:
          max_degree: the maximum degree polynomial output by any of the functions
            in this class
          trust_region: an interval that contains x-x0 (not x!).
          composition_algorithm: required mathematical composition strategy:
            ``"generic"`` uses generic polynomial composition throughout.
            ``"specialized"`` selects registered primitive-specific transfers. Missing specializations use
            generic composition where supported. See ``primitives.dispatch``.
          providers: primitive -> provider id; other primitives use their
            default provider (see ``primitives.registry``).
          precision_mode: required operand storage dtype ("fp32" or "fp64").
            None uses the operand dtype.
        """
        self.max_degree = max_degree
        self.trust_region = trust_region
        self.selection = dispatch.Selection(
            degree=max_degree,
            dim=self.dim,
            algorithm=composition_algorithm,
            providers=registry.providers(providers),
        )
        if precision_mode is not None and precision_mode not in _PRECISION_MODES:
            raise ValueError(
                f"unknown precision_mode {precision_mode!r}; "
                f"expected one of {tuple(_PRECISION_MODES)} or None"
            )
        self.precision_mode = precision_mode

    @property
    def dim(self) -> int:
        return self.trust_region.shape[0]

    def add(self, a: TaylorEnclosure, b: TaylorEnclosure) -> TaylorEnclosure:
        """Returns the (possibly-truncated) sum of two TaylorEnclosures."""
        sum_ab = ipoly.add(a, b)
        return self._truncate_if_necessary(sum_ab)

    def arbitrary_bilinear(
        self,
        a: TaylorEnclosure,
        b: TaylorEnclosure,
        pairwise_bilinear: Callable[[IntervalInput, IntervalInput], IntervalInput],
        output_data_shape: tuple[int],
    ) -> TaylorEnclosure:
        """Apply pairwise_bilinear to coefficient pairs, then reduce to the working degree.

        The callback acts on the data axes of each pair. The polynomial product
        combines terms with the same summed exponent before degree reduction.
        """
        self._validate_taylor_enclosure(a)
        self._validate_taylor_enclosure(b)
        bil_result_polynomial = ipoly.arbitrary_bilinear(
            a, b, pairwise_bilinear, output_data_shape=output_data_shape
        )
        return self._truncate_if_necessary(bil_result_polynomial)

    def validate_storage_dtype(self, storage_dtype):
        """Check that operand storage satisfies the requested precision."""
        if self.precision_mode is None:
            return
        expected = _PRECISION_MODES[self.precision_mode]
        if storage_dtype != expected:
            raise ValueError(
                f"precision_mode={self.precision_mode!r} requires {jnp.dtype(expected)} "
                f"storage, got {storage_dtype}"
            )

    def value_range(self, enclosure):
        """Polynomial-derived value range when no independent interval is available."""
        result = ipoly.enclose_in_trust_region(enclosure, self.trust_region, 0).interval_coeffs[0]
        return result

    def get_elementwise_fun(
        self,
        primitive: str,
        *,
        params: Params = (),
        query_region: IntervalRep | None = None,
        return_value_range: bool = False,
    ) -> Callable:
        """Elementwise operation on TaylorEnclosures, planned by primitives.dispatch.

        params are its static parameters; with query_region, coefficients are
        [C,B,...] and the region [B,D]. return_value_range also propagates the
        provider's value range from the composition kernel.
        """

        def func(arg_enclosure: TaylorEnclosure, supplied_range: IntervalRep | None = None):
            self._validate_taylor_enclosure(arg_enclosure)
            region = self.trust_region if query_region is None else query_region
            for name, value in (("Region", region), ("Supplied value range", supplied_range)):
                if value is not None:
                    interval_arithmetic.validate(value)
                    if value.dtype != arg_enclosure.dtype:
                        raise TypeError(f"{name} must have the coefficient dtype")
            if arg_enclosure.interval_coeffs.dtype != arg_enclosure.dtype:
                raise TypeError("Fixed and interval coefficients must share a dtype")
            if (
                supplied_range is not None
                and jnp.broadcast_shapes(supplied_range.shape, arg_enclosure.data_shape)
                != arg_enclosure.data_shape
            ):
                raise ValueError("Supplied value range must broadcast to the polynomial data shape")
            self.validate_storage_dtype(arg_enclosure.dtype)
            selected = dispatch.plan(
                primitive,
                arg_enclosure,
                self.selection,
                params,
            )
            enclosure, image = selected.launch(
                arg_enclosure,
                region,
                supplied_range,
                batched=query_region is not None,
                return_value_range=return_value_range,
            )
            self._validate_taylor_enclosure(enclosure)
            return IntermediateEnclosure(enclosure, image) if return_value_range else enclosure

        return func

    def multiply(
        self,
        a: TaylorEnclosure,
        b: TaylorEnclosure,
    ) -> TaylorEnclosure:
        """Returns elementwise product of two TaylorEnclosures.

        A point operand scales the other. Supported layouts use a native
        product kernel. Other layouts use polynomial multiplication and truncation.
        """
        self._validate_taylor_enclosure(a)
        self._validate_taylor_enclosure(b)
        for point, poly in ((a, b), (b, a)):
            if (
                point.num_coeffs == point.num_real_coeffs == 1
                and jnp.broadcast_shapes(point.data_shape, poly.data_shape) == poly.data_shape
            ):
                return ipoly.scalar_multiply(poly, point.real_coeffs[0])
        self.validate_storage_dtype(a.dtype)
        if stages.supported_product(a, b, self.max_degree):
            return stages.multiply_enclosures(a, b, self.trust_region, degree=self.max_degree)
        product = ipoly.multiply_interval_polynomials(a, b)
        return self._truncate_if_necessary(product)

    def negative(self, a: TaylorEnclosure) -> TaylorEnclosure:
        """Returns the negative of a TaylorEnclosure."""
        self._validate_taylor_enclosure(a)
        return MixedIntervalPolynomial(
            real_coeffs=-a.real_coeffs,
            interval_coeffs=interval_arithmetic.negative(a.interval_coeffs),
            dim=a.dim,
            basis=a.basis,
        )

    def subtract(self, a: TaylorEnclosure, b: TaylorEnclosure) -> TaylorEnclosure:
        self._validate_taylor_enclosure(a)
        self._validate_taylor_enclosure(b)
        return self.add(a, self.negative(b))

    def _truncate_if_necessary(self, a: MixedIntervalPolynomial) -> TaylorEnclosure:
        return ipoly.enclose_in_trust_region(a, self.trust_region, self.max_degree)

    def _validate_taylor_enclosure(self, a: TaylorEnclosure):
        if a.dim != self.dim:
            raise ValueError(f"Polynomial dimension {a.dim} does not match arithmetic {self.dim}")
        degree_a = a.degree
        if degree_a > self.max_degree:
            raise ValueError((degree_a, self.max_degree, a))


def map_over_enclosure(
    a: TaylorEnclosure,
    fun: Callable[[jnp.ndarray], jnp.ndarray],
    *,
    interval_fun: Callable[[IntervalRep], IntervalRep] | None = None,
) -> TaylorEnclosure:
    """Map shape/index transforms, or an explicit native interval operation."""
    mapped_fun = jax.vmap(fun)
    new_interval_coeffs = (
        interval_arithmetic.map_structure(mapped_fun, a.interval_coeffs)
        if interval_fun is None
        else jax.vmap(interval_fun)(a.interval_coeffs)
    )
    return MixedIntervalPolynomial(
        real_coeffs=mapped_fun(a.real_coeffs),
        interval_coeffs=new_interval_coeffs,
        dim=a.dim,
        basis=a.basis,
    )
