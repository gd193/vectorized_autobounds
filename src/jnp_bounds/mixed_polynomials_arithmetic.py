import functools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding

from jnp_bounds import interval_arithmetic
from jnp_bounds.types import *
from jnp_bounds.utils.bilinear import bilinear_exponents_cache
from jnp_bounds.utils.degree_reduction import degree_reduction_cache
from jnp_bounds.utils.dim_degree_coefficients import (
    dim_degree_to_exponents_cache,
)


def eval(poly: MixedIntervalPolynomial, x: IntervalInput) -> IntervalInput:
    """
    Evaluates a mixed interval polynomial at a given real or interval input.
    Args:
        poly: The mixed interval polynomial to evaluate.
        x: The input at which to evaluate the polynomial. Can be a real array or an interval.
    Returns:
        The resulting interval after evaluating the polynomial at x.
    """
    result = jnp.zeros(poly.data_shape, dtype=poly.dtype)
    dim, degree = poly.dim, poly.degree
    if (x.shape[0] if x.shape else 1) != dim:
        raise ValueError("Evaluation coordinates must match the polynomial dimension")
    exponents = jnp.asarray(dim_degree_to_exponents_cache.static[(dim, degree)][0])
    if interval_arithmetic.is_interval(x):
        powers = interval_arithmetic.stack(
            [interval_arithmetic.power(x, e) for e in range(degree + 1)],
        )
    for i in range(poly.num_coeffs):
        x_to_the_exp = (
            powers[exponents[i], jnp.arange(dim)]
            if interval_arithmetic.is_interval(x)
            else jax.vmap(interval_arithmetic.power)(x, exponents[i])
        )
        x_to_the_exp = interval_arithmetic.prod(x_to_the_exp, axis=0)
        result = interval_arithmetic.add(
            result,
            interval_arithmetic.multiply(poly[i], x_to_the_exp),
        )
    return result


def _add_real_prefix(coeffs: jax_NDArray, prefix: jax_NDArray) -> jax_NDArray:
    """Add known leading coefficients without a scatter or padded zero block."""
    n = prefix.shape[0]
    updated = coeffs[:n] + prefix
    return updated if n == coeffs.shape[0] else jnp.concatenate((updated, coeffs[n:]), axis=0)


def _broadcast_polynomial(
    poly: MixedIntervalPolynomial, data_shape: tuple[int, ...]
) -> MixedIntervalPolynomial:
    """Broadcast output dimensions, keeping the coefficient axis independent."""
    if poly.data_shape == data_shape:
        return poly

    def broadcast(coeffs):
        shape = (coeffs.shape[0],) + (1,) * (len(data_shape) - len(poly.data_shape))
        return jnp.broadcast_to(
            coeffs.reshape((*shape, *poly.data_shape)), (coeffs.shape[0], *data_shape)
        )

    return MixedIntervalPolynomial(
        broadcast(poly.real_coeffs),
        interval_arithmetic.map_structure(broadcast, poly.interval_coeffs),
        dim=poly.dim,
        basis=poly.basis,
    )


def _same_dim(a: MixedIntervalPolynomial, b: MixedIntervalPolynomial) -> int:
    if a.dim != b.dim:
        raise ValueError(f"Polynomial dimensions must match: {a.dim} != {b.dim}")
    return a.dim


@jax.jit
def add_real_coeffs_only(
    poly_a: MixedIntervalPolynomial, poly_b: MixedIntervalPolynomial
) -> MixedIntervalPolynomial:
    """
    Adds two mixed interval polynomials with only real coefficients.
    Args:
        poly_a: The first mixed interval polynomial.
        poly_b: The second mixed interval polynomial.
    Returns:
        A new MixedIntervalPolynomial representing the sum of poly_a and poly_b.
    """
    dim = _same_dim(poly_a, poly_b)
    degree_a, degree_b = poly_a.degree, poly_b.degree
    data_shape = jnp.broadcast_shapes(poly_a.data_shape, poly_b.data_shape)
    real_a, real_b = (
        _broadcast_polynomial(poly, data_shape).real_coeffs for poly in (poly_a, poly_b)
    )
    new_intv_coeffs = interval_arithmetic.from_point(
        jnp.zeros((0, *data_shape), dtype=poly_a.dtype), like=poly_a.interval_coeffs
    )
    if degree_a == degree_b:
        new_real_coeffs = real_a + real_b
    else:
        higher, lower = (real_a, real_b) if degree_a > degree_b else (real_b, real_a)
        new_real_coeffs = _add_real_prefix(higher, lower)
    return MixedIntervalPolynomial(
        new_real_coeffs, new_intv_coeffs, dim=dim, basis=poly_a.basis
    )


@jax.jit
def add(
    poly_a: MixedIntervalPolynomial, poly_b: MixedIntervalPolynomial
) -> MixedIntervalPolynomial:
    """Adds two mixed interval polynomials."""
    dim = _same_dim(poly_a, poly_b)
    if poly_a.num_interval_coeffs == 0 and poly_b.num_interval_coeffs == 0:
        return add_real_coeffs_only(poly_a, poly_b)
    data_shape = jnp.broadcast_shapes(poly_a.data_shape, poly_b.data_shape)
    poly_a, poly_b = (_broadcast_polynomial(poly, data_shape) for poly in (poly_a, poly_b))
    degree_a, degree_b = poly_a.degree, poly_b.degree

    if degree_a == degree_b:
        min_num_real_coeffs = min(poly_a.num_real_coeffs, poly_b.num_real_coeffs)
        new_real_coeffs = (
            poly_a.real_coeffs[:min_num_real_coeffs] + poly_b.real_coeffs[:min_num_real_coeffs]
        )
        if poly_a.num_real_coeffs == poly_b.num_real_coeffs:
            new_intv_coeffs = interval_arithmetic.add(
                poly_a.interval_coeffs, poly_b.interval_coeffs
            )
        else:

            def interval_tail(poly):
                if poly.num_real_coeffs == min_num_real_coeffs:
                    return poly.interval_coeffs
                return interval_arithmetic.concatenate(
                    [
                        interval_arithmetic.from_point(
                            poly.real_coeffs[min_num_real_coeffs:], like=poly.interval_coeffs
                        ),
                        poly.interval_coeffs,
                    ]
                )

            new_intv_coeffs = interval_arithmetic.add(interval_tail(poly_a), interval_tail(poly_b))

    else:
        higher_degree_poly = poly_a if degree_a > degree_b else poly_b
        lower_degree_poly = poly_b if degree_a > degree_b else poly_a
        num_indices_to_add = lower_degree_poly.num_coeffs
        if (
            lower_degree_poly.num_interval_coeffs == 0
            and num_indices_to_add <= higher_degree_poly.num_real_coeffs
        ):
            return MixedIntervalPolynomial(
                _add_real_prefix(higher_degree_poly.real_coeffs, lower_degree_poly.real_coeffs),
                higher_degree_poly.interval_coeffs,
                dim=dim,
                basis=higher_degree_poly.basis,
            )

        min_num_real_coeffs = higher_degree_poly.num_real_coeffs
        if lower_degree_poly.num_interval_coeffs != 0:
            min_num_real_coeffs = min(
                higher_degree_poly.num_real_coeffs,
                lower_degree_poly.num_real_coeffs,
            )
        _add_dtype = higher_degree_poly.dtype
        new_real_coeffs = jnp.zeros(
            ((min_num_real_coeffs, *higher_degree_poly.data_shape)), dtype=_add_dtype
        )
        new_intv_coeff_shape = (
            higher_degree_poly.num_coeffs - min_num_real_coeffs,
            *higher_degree_poly.data_shape,
        )
        new_intv_coeffs = interval_arithmetic.from_point(
            jnp.zeros(new_intv_coeff_shape, dtype=_add_dtype),
            like=higher_degree_poly.interval_coeffs,
        )

        if min_num_real_coeffs > 0:
            new_real_coeffs += higher_degree_poly.real_coeffs[:min_num_real_coeffs]
        if higher_degree_poly.num_real_coeffs > min_num_real_coeffs:
            new_intv_coeffs = interval_arithmetic.at_set(
                new_intv_coeffs,
                jnp.arange(higher_degree_poly.num_real_coeffs - min_num_real_coeffs),
                higher_degree_poly.real_coeffs[min_num_real_coeffs:],
            )
            new_intv_coeffs = interval_arithmetic.at_set(
                new_intv_coeffs,
                jnp.arange(higher_degree_poly.num_interval_coeffs)
                + (higher_degree_poly.num_real_coeffs - min_num_real_coeffs),
                higher_degree_poly.interval_coeffs,
            )
        else:
            new_intv_coeffs = higher_degree_poly.interval_coeffs

        for idx_to_add_at in range(num_indices_to_add):
            if idx_to_add_at < min_num_real_coeffs:
                new_real_coeffs = new_real_coeffs.at[idx_to_add_at].add(
                    lower_degree_poly[idx_to_add_at]
                )
            else:
                new_intv_coeffs = interval_arithmetic.at_add(
                    new_intv_coeffs,
                    idx_to_add_at - min_num_real_coeffs,
                    lower_degree_poly[idx_to_add_at],
                )

    return MixedIntervalPolynomial(
        new_real_coeffs, new_intv_coeffs, dim=dim, basis=poly_a.basis
    )


def scalar_multiply(
    poly: MixedIntervalPolynomial, scalar: IntervalInput
) -> MixedIntervalPolynomial:
    """Multiplies a mixed interval polynomial by a scalar (which can be real or an interval)."""
    if isinstance(scalar, jnp.ndarray):
        new_real_coeffs = poly.real_coeffs * scalar
        if poly.num_interval_coeffs:
            new_intv_coeffs = interval_arithmetic.multiply(poly.interval_coeffs, scalar)
        else:
            # Skip directed rounding of an empty block; it only inflates the trace.
            empty = jnp.zeros((0, *new_real_coeffs.shape[1:]), dtype=poly.dtype)
            new_intv_coeffs = interval_arithmetic.from_point(empty, like=poly.interval_coeffs)
    else:
        new_real_coeffs = jnp.empty((0, *poly.data_shape), dtype=poly.dtype)
        new_intv_coeffs = interval_arithmetic.concatenate(
            [
                interval_arithmetic.from_point(poly.real_coeffs, like=poly.interval_coeffs),
                poly.interval_coeffs,
            ],
            axis=0,
        )
        new_intv_coeffs = interval_arithmetic.multiply(new_intv_coeffs, scalar)
    return MixedIntervalPolynomial(
        real_coeffs=new_real_coeffs,
        interval_coeffs=new_intv_coeffs,
        dim=poly.dim,
        basis=poly.basis,
    )


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=("real_coeffs", "top"),
    meta_fields=("dim", "representation"),
)
@dataclass(frozen=True)
class PreparedMatmulPolynomial:
    """Fixed coefficients and a prepared top block; not a polynomial enclosure."""

    real_coeffs: jax_NDArray
    top: Any
    dim: int
    representation: type[IntervalRep]


def matmul_by_point(
    poly: MixedIntervalPolynomial | PreparedMatmulPolynomial,
    point: jax_NDArray,
    *,
    polynomial_on_left: bool,
    output_shape: tuple[int, ...],
    output_dtype: Any,
    point_weights: jax_NDArray | None = None,
    **params: Any,
) -> MixedIntervalPolynomial:
    """Apply a point-operand dot to whole coefficient blocks, keeping C first.

    The point operand has degree zero and no interval coefficients; it may be
    a runtime input, not an IR constant. Axis/sharding changes are trace-time metadata. Both fixed and interval
    blocks use the same contraction; interval arithmetic owns endpoint rounding.
    """
    prepared = isinstance(poly, PreparedMatmulPolynomial)
    if prepared:
        top = poly.top
        num_top = jax.tree.leaves(top)[0].shape[0]
        backend = interval_arithmetic.get_interval_backend(poly.representation)
        basis = "monomial"
    else:
        top = poly.interval_coeffs
        num_top = poly.num_interval_coeffs
        basis = poly.basis
    data_shape = poly.real_coeffs.shape[1:]
    (lc, rc), (lb, rb) = params["dimension_numbers"]
    if polynomial_on_left:
        dims = ((tuple(d + 1 for d in lc), rc), (tuple(d + 1 for d in lb), rb))
        coefficient_axis = len(lb)
    else:
        dims = ((lc, tuple(d + 1 for d in rc)), (lb, tuple(d + 1 for d in rb)))
        coefficient_axis = point.ndim - len(lc)

    out_sharding = params.get("out_sharding")
    if out_sharding is not None and not isinstance(out_sharding, NamedSharding):
        raise NotImplementedError(
            "Coefficient-block dot_general requires NamedSharding or None "
            f"for out_sharding; got {type(out_sharding).__name__}"
        )

    def block_sharding(axis: int) -> NamedSharding | None:
        if out_sharding is None:
            return None
        spec = out_sharding.spec
        partitions = spec.partitions + (None,) * (len(output_shape) - len(spec))
        return out_sharding.update(
            spec=spec.update(partitions=(*partitions[:axis], None, *partitions[axis:]))
        )

    output_sharding = block_sharding(0)
    block_params = dict(
        params, dimension_numbers=dims, out_sharding=block_sharding(coefficient_axis)
    )

    def contract(
        block: Any,
        *,
        prepared_block: bool = False,
        left: bool = polynomial_on_left,
        dot_params: dict[str, Any] = block_params,
        axis: int = coefficient_axis,
    ) -> IntervalInput:
        if prepared_block:
            result = backend.prepared_matmul(
                block, point, prepared_on_left=left, point_weights=point_weights, **dot_params
            )
        else:
            lhs, rhs = (block, point) if left else (point, block)
            result = interval_arithmetic.matrix_multiplication(
                lhs, rhs, point_weights=point_weights, **dot_params
            )

        def coefficient_first(x: jax_NDArray) -> jax_NDArray:
            return jnp.moveaxis(x, axis, 0)

        return (
            interval_arithmetic.map_structure(coefficient_first, result)
            if interval_arithmetic.is_interval(result)
            else coefficient_first(result)
        )

    # W @ vector uses coefficient blocks @ W.T so both real and interval
    # results are coefficient-first. This retains the tested real/JVP layout.
    # Algorithm-specific precision is not swapped.
    precision = params.get("precision")
    standard_precision = (
        precision is None
        or isinstance(precision, jax.lax.Precision)
        or (
            isinstance(precision, tuple)
            and all(isinstance(p, jax.lax.Precision) for p in precision)
        )
    )
    if (
        not polynomial_on_left
        and point.ndim == 2
        and len(data_shape) == 1
        and params["dimension_numbers"] == (((1,), (0,)), ((), ()))
        and standard_precision
    ):
        canonical_params = dict(
            params, dimension_numbers=(((1,), (1,)), ((), ())), out_sharding=output_sharding
        )
        if isinstance(precision, tuple):
            canonical_params["precision"] = precision[::-1]
        contract = functools.partial(contract, left=True, dot_params=canonical_params, axis=0)

    empty = jnp.empty((0, *output_shape), dtype=output_dtype, out_sharding=output_sharding)
    real = cast(jax_NDArray, contract(poly.real_coeffs)) if poly.real_coeffs.shape[0] else empty
    interval = (
        cast(IntervalRep, contract(top, prepared_block=prepared))
        if num_top or prepared
        else interval_arithmetic.from_point(empty, like=top)
    )
    return MixedIntervalPolynomial(real, interval, dim=poly.dim, basis=basis)


@functools.partial(jax.jit, static_argnames=("bilinear_form", "output_data_shape"))
def arbitrary_bilinear(
    poly_a: MixedIntervalPolynomial,
    poly_b: MixedIntervalPolynomial,
    bilinear_form: Callable[[IntervalInput, IntervalInput], IntervalInput],
    output_data_shape: tuple[int, ...],
) -> MixedIntervalPolynomial:
    """
    Computes the application of an arbitrary bilinear form to two mixed interval polynomials.
    Implements formula (2.14) from the autobound paper.
    Args:
        poly_a: The first mixed interval polynomial.
        poly_b: The second mixed interval polynomial.
        bilinear_form: A callable that takes two IntervalInput arguments and returns an IntervalInput.
        output_data_shape: The shape of the data in the resulting polynomial coefficients.
    Returns:
        A new MixedIntervalPolynomial resulting from applying the bilinear form to poly_a and poly_b
    """
    dim = _same_dim(poly_a, poly_b)
    degree_a, degree_b = poly_a.degree, poly_b.degree
    _, _, inverse_indices_tuple = bilinear_exponents_cache.static[(dim, degree_a, degree_b)]
    result_exponents = dim_degree_to_exponents_cache.static[(dim, degree_a + degree_b)][0]
    if poly_a.num_interval_coeffs == 0 and poly_b.num_interval_coeffs == 0:
        min_num_real_coeffs = len(result_exponents)
    elif poly_a.num_interval_coeffs == 0:
        min_num_real_coeffs = poly_b.num_real_coeffs
    elif poly_b.num_interval_coeffs == 0:
        min_num_real_coeffs = poly_a.num_real_coeffs
    else:
        min_num_real_coeffs = min(poly_a.num_real_coeffs, poly_b.num_real_coeffs)
    # Build per-slot contribution lists so we can assemble the result
    # with a single stack per output tensor instead of a scatter-add
    # cascade.  Each (i, j) bilinear pair maps to exactly one output
    # slot (real or interval); multiple pairs can map to the same slot
    # and must be summed.
    num_intv_slots = len(result_exponents) - min_num_real_coeffs
    real_slot_contribs: list[list] = [[] for _ in range(min_num_real_coeffs)]
    intv_slot_contribs: list[list] = [[] for _ in range(num_intv_slots)]

    for i in range(poly_a.num_coeffs):
        for j in range(poly_b.num_coeffs):
            val = bilinear_form(poly_a[i], poly_b[j])
            # The cache forms exponents as ``a[None, :] + b[:, None]``;
            # flattening therefore makes the poly-a index vary fastest.
            cache_index = (j * poly_a.num_coeffs) + i
            output_slot = inverse_indices_tuple[cache_index]
            if output_slot < min_num_real_coeffs:
                real_slot_contribs[output_slot].append(val)
            else:
                intv_slot_contribs[output_slot - min_num_real_coeffs].append(val)

    # Pin dtype to poly_a's storage dtype throughout; both inputs share dtype.
    out_dtype = poly_a.dtype

    def _sum_real(vals):
        if not vals:
            return jnp.zeros(output_data_shape, dtype=out_dtype)
        acc = vals[0]
        for v in vals[1:]:
            acc = acc + v
        return acc

    if min_num_real_coeffs > 0:
        result_real_coeffs = jnp.stack([_sum_real(c) for c in real_slot_contribs], axis=0)
    else:
        result_real_coeffs = jnp.zeros((0, *output_data_shape), dtype=out_dtype)

    def _sum_intv(vals):
        if not vals:
            zero = jnp.zeros(output_data_shape, dtype=out_dtype)
            return interval_arithmetic.from_point(zero, like=poly_a.interval_coeffs)
        acc = vals[0]
        for v in vals[1:]:
            acc = interval_arithmetic.add(acc, v)
        if not interval_arithmetic.is_interval(acc):
            acc = interval_arithmetic.from_point(acc, like=poly_a.interval_coeffs)
        return acc

    if num_intv_slots > 0:
        intv_sums = [_sum_intv(c) for c in intv_slot_contribs]
        result_intv_coeffs = interval_arithmetic.stack(intv_sums, axis=0)
    else:
        zero = jnp.zeros((0, *output_data_shape), dtype=out_dtype)
        result_intv_coeffs = interval_arithmetic.from_point(zero, like=poly_a.interval_coeffs)

    return MixedIntervalPolynomial(
        result_real_coeffs, result_intv_coeffs, dim=dim, basis=poly_a.basis
    )


@jax.jit
def multiply_interval_polynomials(
    poly_a: MixedIntervalPolynomial, poly_b: MixedIntervalPolynomial
) -> MixedIntervalPolynomial:
    """
    Multiplies two mixed interval polynomials using interval arithmetic.
    """
    return arbitrary_bilinear(
        poly_a,
        poly_b,
        bilinear_form=interval_arithmetic.multiply,
        # Elementwise products broadcast; e.g. a scalar constant times a field.
        output_data_shape=jnp.broadcast_shapes(poly_a.data_shape, poly_b.data_shape),
    )  # type: ignore


@functools.partial(jax.jit, static_argnames=("max_degree",))
def enclose_in_trust_region(
    poly: MixedIntervalPolynomial, trust_region: IntervalRep, max_degree: int
) -> MixedIntervalPolynomial:
    """
    Encloses a mixed interval polynomial in a trust region by reducing its degree to max_degree.
    Args:
        poly: The mixed interval polynomial to be enclosed.
        trust_region: The trust region over which to evaluate the higher-degree terms.
        max_degree: The maximum degree of the resulting polynomial after enclosure.
    Returns:
        A new MixedIntervalPolynomial with degree at most max_degree
        that encloses the original polynomial over the trust region.
    """
    dim, orig_degree = poly.dim, poly.degree
    if trust_region.shape[0] != dim:
        raise ValueError("Trust region must match the polynomial dimension")

    if max_degree == 0:
        intv = cast(IntervalRep, eval(poly, trust_region))
        # ``eval`` can promote through interval ``prod`` when x64 is enabled.
        # A narrowing cast can move an endpoint inward, so widen one target-
        # dtype ULP in each direction to preserve containment.
        if intv.dtype != poly.dtype:
            lower, upper = interval_arithmetic.endpoints(intv)
            lower = jnp.nextafter(jnp.asarray(lower, poly.dtype), jnp.asarray(-jnp.inf, poly.dtype))
            upper = jnp.nextafter(jnp.asarray(upper, poly.dtype), jnp.asarray(jnp.inf, poly.dtype))
            intv = interval_arithmetic.from_endpoints(lower, upper, like=intv)
        intv = interval_arithmetic.map_structure(lambda x: x.reshape((1, *x.shape)), intv)
        return MixedIntervalPolynomial(
            real_coeffs=jnp.empty((0, *intv.shape[1:]), dtype=poly.dtype),
            interval_coeffs=intv,
            dim=dim,
            basis=poly.basis,
        )
    if orig_degree <= max_degree:
        return poly

    low_deg_indices, ind_and_exp_list = degree_reduction_cache.static[
        (dim, orig_degree, max_degree)
    ]
    new_enclosed_coeff_shape = (len(ind_and_exp_list), *poly.data_shape)

    # Keep zero coefficients in the polynomial storage dtype, including under x64.
    poly_dtype = poly.dtype
    reduction_start_index = len(low_deg_indices)
    enclosed_real_coeffs = poly.real_coeffs[:reduction_start_index]
    enclosed_intv_coeffs = interval_arithmetic.from_point(
        jnp.zeros(new_enclosed_coeff_shape, dtype=poly_dtype), like=poly.interval_coeffs
    )
    if reduction_start_index < poly.num_real_coeffs:
        coeffs_to_enclose = interval_arithmetic.concatenate(
            [
                interval_arithmetic.from_point(
                    poly.real_coeffs[reduction_start_index:], like=poly.interval_coeffs
                ),
                poly.interval_coeffs,
            ],
            axis=0,
        )
    else:
        offset_in_intv = reduction_start_index - poly.num_real_coeffs
        coeffs_to_enclose = poly.interval_coeffs[offset_in_intv:]
        if offset_in_intv:
            enclosed_intv_coeffs = interval_arithmetic.concatenate(
                [poly.interval_coeffs[:offset_in_intv], enclosed_intv_coeffs], axis=0
            )

    # Now compute the new coefficients using (2.15) from the autobound paper.
    # We factor out the max_deg terms and evalute the remaining terms over the trust region.
    num_new_real = enclosed_real_coeffs.shape[0]
    # Exponents are cached metadata: specialize once per possible power, then
    # gather the monomials without a runtime exponent loop.
    powers = interval_arithmetic.stack(
        [interval_arithmetic.power(trust_region, e) for e in range(orig_degree - max_degree + 1)],
    )
    for i in range(len(ind_and_exp_list)):
        location_of_coeff, indices, exps = ind_and_exp_list[i]
        location_of_coeff = jnp.array(location_of_coeff)
        indices = jnp.array(indices)
        exps = jnp.array(exps)
        z_to_the_i = powers[exps, jnp.arange(dim)]
        z_to_the_i = jax.vmap(interval_arithmetic.prod)(z_to_the_i)  # product over the multiindex
        terms = jax.vmap(interval_arithmetic.multiply)(
            coeffs_to_enclose[indices - reduction_start_index], z_to_the_i
        )  # c_i * z_i
        coeff_new = interval_arithmetic.sum(terms, axis=0)
        enclosed_intv_coeffs = interval_arithmetic.at_set(
            enclosed_intv_coeffs, location_of_coeff - num_new_real, coeff_new
        )

    return MixedIntervalPolynomial(
        real_coeffs=enclosed_real_coeffs,
        interval_coeffs=enclosed_intv_coeffs,
        dim=dim,
        basis=poly.basis,
    )
