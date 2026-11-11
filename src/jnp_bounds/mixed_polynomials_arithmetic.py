import functools
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding

from jnp_bounds import interval_arithmetic
from jnp_bounds.polynomial_layout import layout_from_coeff_len
from jnp_bounds.types import *
from jnp_bounds.utils.bilinear import bilinear_exponents_cache
from jnp_bounds.utils.degree_reduction import degree_reduction_cache
from jnp_bounds.utils.dim_degree_coefficients import (
    dim_coeff_len_to_degree_cache,
    dim_degree_leq_degree_cache,
    dim_degree_to_exponents_cache,
)
from jnp_bounds.utils.integer_power import integer_power_plan_cache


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
    dim = x.shape[0] if x.shape != () else 1
    degree = dim_coeff_len_to_degree_cache[(dim, poly.num_coeffs)]
    exponents = jnp.asarray(dim_degree_to_exponents_cache.static[(dim, degree)][0])
    if interval_arithmetic.is_interval(x):
        powers = interval_arithmetic.stack(
            [interval_arithmetic.power(x, e) for e in range(degree + 1)],
        )
    for i in range(poly.num_real_coeffs):
        x_to_the_exp = (
            powers[exponents[i], jnp.arange(dim)]
            if interval_arithmetic.is_interval(x)
            else jax.vmap(interval_arithmetic.power)(x, exponents[i])
        )
        x_to_the_exp = interval_arithmetic.prod(x_to_the_exp, axis=0)
        result = interval_arithmetic.add(
            result,
            interval_arithmetic.multiply(poly.real_coeffs[i], x_to_the_exp),
        )
    for i in range(poly.num_interval_coeffs):
        x_to_the_exp = (
            powers[exponents[poly.num_real_coeffs + i], jnp.arange(dim)]
            if interval_arithmetic.is_interval(x)
            else jax.vmap(interval_arithmetic.power)(x, exponents[poly.num_real_coeffs + i])
        )
        x_to_the_exp = interval_arithmetic.prod(x_to_the_exp, axis=0)
        result = interval_arithmetic.add(
            result,
            interval_arithmetic.multiply(poly.interval_coeffs[i], x_to_the_exp),
        )
    return result


def range_over_box(
    poly: MixedIntervalPolynomial,
    lower: jax_NDArray,
    upper: jax_NDArray,
    *,
    implementation: str = "jax",
    batched: bool = False,
) -> IntervalInput:
    """Range of poly over the offset box [lower, upper] ([D], or [B, D] batched).

    JAX uses ``eval``. Warp implementations use the Warp range stage and raise
    for polynomials it does not support; they never fall back to JAX.
    """
    if implementation not in ("jax", "warp", "warp_fused"):
        raise ValueError(f"unknown range implementation {implementation!r}")
    dim = lower.shape[-1] if batched else lower.shape[0]
    if implementation != "jax":
        from jnp_bounds.warp_kernels.api import polynomial_range, supported_range

        if not supported_range(poly, dim):
            raise NotImplementedError(
                f"No {implementation} range for dimension {dim} and coefficient layout "
                f"{(poly.num_real_coeffs, poly.num_interval_coeffs)} (see supported_range)"
            )
        return polynomial_range(poly, lower, upper, batched=batched)
    if batched:
        return jax.vmap(lambda lo, hi: eval(poly, Interval(lower=lo, upper=hi)))(lower, upper)
    return eval(poly, Interval(lower=lower, upper=upper))


@functools.cache
def _coefficient_exponents(basis: str, dim: int, count: int) -> tuple[tuple[int, ...], ...]:
    layout = layout_from_coeff_len(basis, dim, count)
    return tuple(tuple(e) for e in layout.exponents_static[0])


def coefficient(poly: MixedIntervalPolynomial, exponent: tuple[int, ...]) -> IntervalInput:
    """Coefficient of a monomial; preserve its fixed/interval representation and shape."""
    exponents = _coefficient_exponents(poly.basis, len(exponent), poly.num_coeffs)
    try:
        index = exponents.index(tuple(exponent))
    except ValueError:
        raise ValueError(f"Monomial {exponent} is outside the polynomial layout") from None
    return poly[index]


def _top_degree_layout(poly: MixedIntervalPolynomial, dim: int):
    exponents = _coefficient_exponents(poly.basis, dim, poly.num_coeffs)
    degree = max(map(sum, exponents))
    fixed = sum(sum(e) < degree for e in exponents)
    if poly.num_real_coeffs not in (fixed, poly.num_coeffs):
        raise NotImplementedError("Operation requires fixed coefficients below the top degree")
    return exponents, degree


def _from_coefficient_list(values, fixed: int, like: MixedIntervalPolynomial):
    shape = like.data_shape
    empty = jnp.empty((0, *shape), dtype=like.dtype)
    real = jnp.stack(values[:fixed]) if fixed else empty
    intervals = (
        interval_arithmetic.stack(
            [interval_arithmetic.from_point(v, like=like.interval_coeffs) for v in values[fixed:]]
        )
        if fixed < len(values)
        else interval_arithmetic.from_endpoints(empty, empty, like=like.interval_coeffs)
    )
    return MixedIntervalPolynomial(real, intervals, basis=like.basis)


def differentiate(poly: MixedIntervalPolynomial, *, dim: int, axis: int) -> MixedIntervalPolynomial:
    """Differentiate the polynomial family, NOT a function enclosed by that family.

    Coefficients are treated as constants. A value enclosure alone does not imply
    a derivative enclosure for its underlying function.
    """
    exponents, degree = _top_degree_layout(poly, dim)
    if not 0 <= axis < dim:
        raise ValueError(f"Invalid derivative axis {axis} for dimension {dim}")
    zero = jnp.zeros(poly.data_shape, dtype=poly.dtype)
    if degree == 0:
        return _from_coefficient_list([zero], 1, poly)
    out_exponents = _coefficient_exponents(
        poly.basis,
        dim,
        layout_from_coeff_len(poly.basis, dim, poly.num_coeffs).num_coeffs_leq(degree - 1),
    )
    values = []
    for beta in out_exponents:
        alpha = list(beta)
        alpha[axis] += 1
        value = poly[exponents.index(tuple(alpha))]
        values.append(interval_arithmetic.multiply(value, jnp.asarray(alpha[axis], poly.dtype)))
    fixed = (
        len(values)
        if not poly.num_interval_coeffs
        else sum(sum(e) < degree - 1 for e in out_exponents)
    )
    return _from_coefficient_list(values, fixed, poly)


def restrict_to_line(
    poly: MixedIntervalPolynomial, direction: jax_NDArray
) -> MixedIntervalPolynomial:
    """Substitute z=t*direction, without shifting the center or normalizing direction.

    Direction is [D], or [D, *data_shape] for paired coefficient columns. To
    use a function enclosure, the caller must stay inside its original domain.
    """
    if direction.ndim < 1 or direction.dtype != poly.dtype:
        raise TypeError("Direction must have axis zero for dimension and match coefficient dtype")
    exponents, degree = _top_degree_layout(poly, direction.shape[0])
    values = [jnp.zeros(poly.data_shape, dtype=poly.dtype) for _ in range(degree + 1)]
    interval_scales = []
    for index, exponent in enumerate(exponents):
        scale = jnp.asarray(1, poly.dtype)
        for axis, power in enumerate(exponent):
            if power:
                scale = scale * direction[axis] ** power
        if index < poly.num_real_coeffs:
            order = sum(exponent)
            values[order] = values[order] + poly.real_coeffs[index] * scale
        else:
            interval_scales.append(jnp.broadcast_to(scale, poly.data_shape))
    if interval_scales:
        # All interval coefficients have the same (top) degree. Apply the
        # endpoint corrections once to the coefficient array, rather than
        # tracing a separate generic interval product for every monomial.
        terms = interval_arithmetic.multiply_interval_by_point(
            poly.interval_coeffs, jnp.stack(interval_scales)
        )
        values[degree] = interval_arithmetic.sum(terms, axis=0)
    return _from_coefficient_list(values, degree if poly.num_interval_coeffs else degree + 1, poly)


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

    return MixedIntervalPolynomial.create(
        broadcast(poly.real_coeffs),
        interval_arithmetic.map_structure(broadcast, poly.interval_coeffs),
        basis=poly.basis,
    )


@functools.partial(jax.jit, static_argnames=("dim",))
def add_real_coeffs_only(
    poly_a: MixedIntervalPolynomial, poly_b: MixedIntervalPolynomial, dim: int
) -> MixedIntervalPolynomial:
    """
    Adds two mixed interval polynomials with only real coefficients.
    Args:
        poly_a: The first mixed interval polynomial.
        poly_b: The second mixed interval polynomial.
        dim: The dimension of the polynomials.
    Returns:
        A new MixedIntervalPolynomial representing the sum of poly_a and poly_b.
    """
    degree_a = dim_coeff_len_to_degree_cache[(dim, poly_a.num_coeffs)]
    degree_b = dim_coeff_len_to_degree_cache[(dim, poly_b.num_coeffs)]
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
    return MixedIntervalPolynomial.create(
        real_coeffs=new_real_coeffs, interval_coeffs=new_intv_coeffs, dim=dim
    )


@functools.partial(jax.jit, static_argnames=("dim",))
def add(
    poly_a: MixedIntervalPolynomial, poly_b: MixedIntervalPolynomial, dim: int
) -> MixedIntervalPolynomial:
    """Adds two mixed interval polynomials."""
    if poly_a.num_interval_coeffs == 0 and poly_b.num_interval_coeffs == 0:
        return add_real_coeffs_only(poly_a, poly_b, dim)
    data_shape = jnp.broadcast_shapes(poly_a.data_shape, poly_b.data_shape)
    poly_a, poly_b = (_broadcast_polynomial(poly, data_shape) for poly in (poly_a, poly_b))
    degree_a = dim_coeff_len_to_degree_cache[(dim, poly_a.num_coeffs)]
    degree_b = dim_coeff_len_to_degree_cache[(dim, poly_b.num_coeffs)]

    if degree_a == degree_b:
        min_num_real_coeffs = min(poly_a.num_real_coeffs, poly_b.num_real_coeffs)
        new_real_coeffs = (
            poly_a.real_coeffs[:min_num_real_coeffs] + poly_b.real_coeffs[:min_num_real_coeffs]
        )
        if poly_a.num_real_coeffs == poly_b.num_real_coeffs:
            new_intv_coeffs = interval_arithmetic.add(
                poly_a.interval_coeffs, poly_b.interval_coeffs
            )
        elif poly_a.num_real_coeffs > poly_b.num_real_coeffs:
            extra_real_coeffs_a = poly_a.real_coeffs[min_num_real_coeffs:]
            too_add_intv_coeffs = interval_arithmetic.concatenate(
                [
                    interval_arithmetic.from_point(
                        extra_real_coeffs_a, like=poly_a.interval_coeffs
                    ),
                    poly_a.interval_coeffs,
                ],
                axis=0,
            )
            new_intv_coeffs = interval_arithmetic.add(too_add_intv_coeffs, poly_b.interval_coeffs)
        else:  # poly_a.num_real_coeffs < poly_b.num_real_coeffs:
            extra_real_coeffs_b = poly_b.real_coeffs[min_num_real_coeffs:]
            too_add_intv_coeffs = interval_arithmetic.concatenate(
                [
                    interval_arithmetic.from_point(
                        extra_real_coeffs_b, like=poly_b.interval_coeffs
                    ),
                    poly_b.interval_coeffs,
                ],
                axis=0,
            )
            new_intv_coeffs = interval_arithmetic.add(poly_a.interval_coeffs, too_add_intv_coeffs)

    else:
        higher_degree_poly = poly_a if degree_a > degree_b else poly_b
        lower_degree_poly = poly_b if degree_a > degree_b else poly_a
        num_indices_to_add = lower_degree_poly.num_coeffs
        if (
            lower_degree_poly.num_interval_coeffs == 0
            and num_indices_to_add <= higher_degree_poly.num_real_coeffs
        ):
            return MixedIntervalPolynomial.create(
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

    return MixedIntervalPolynomial.create(
        real_coeffs=new_real_coeffs, interval_coeffs=new_intv_coeffs, dim=dim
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
    return MixedIntervalPolynomial.create(
        real_coeffs=new_real_coeffs,
        interval_coeffs=new_intv_coeffs,
    )


@functools.partial(jax.jit, static_argnames=("non_zero_degree", "dim"))
def scalar_multiply_nonzero_coeffs(
    poly: MixedIntervalPolynomial, scalar: IntervalInput, non_zero_degree: int, dim: int
) -> MixedIntervalPolynomial:
    """
    Multiplies a mixed interval polynomial by a scalar.
    Coefficients with degree<=non_zero_degree are assumed to be zero,
    hence skipping zero coeff multiplication.
    if non_zero_degree < 0, no coefficients are skipped.
    """
    if non_zero_degree < 0:
        return scalar_multiply(poly, scalar)
    degree = dim_coeff_len_to_degree_cache[(dim, poly.num_coeffs)]
    if non_zero_degree > degree:
        raise ValueError("non_zero_degree cannot be greater than the polynomial degree.")
    n_zero_indices = dim_degree_leq_degree_cache[(dim, degree, non_zero_degree)]
    n_zero_real = min(n_zero_indices, poly.num_real_coeffs)
    n_zero_intv = n_zero_indices - n_zero_real
    if isinstance(scalar, jnp.ndarray):
        new_real_coeffs = poly.real_coeffs.at[n_zero_real:].multiply(scalar)
        if n_zero_intv > 0:
            nonzero_intv = poly.interval_coeffs[n_zero_intv:]
            scaled_intv = interval_arithmetic.multiply(nonzero_intv, scalar)
            new_intv_coeffs = interval_arithmetic.concatenate(
                [poly.interval_coeffs[:n_zero_intv], scaled_intv], axis=0
            )
        else:
            new_intv_coeffs = interval_arithmetic.multiply(poly.interval_coeffs, scalar)
    else:
        new_real_coeffs = poly.real_coeffs[:n_zero_real]
        remaining_real = poly.real_coeffs[n_zero_real:]
        nonzero_intv = interval_arithmetic.concatenate(
            [
                interval_arithmetic.from_point(remaining_real, like=poly.interval_coeffs),
                poly.interval_coeffs[n_zero_intv:],
            ],
            axis=0,
        )
        scaled_intv = interval_arithmetic.multiply(nonzero_intv, scalar)
        if n_zero_intv > 0:
            new_intv_coeffs = interval_arithmetic.concatenate(
                [poly.interval_coeffs[:n_zero_intv], scaled_intv], axis=0
            )
        else:
            new_intv_coeffs = scaled_intv

    return MixedIntervalPolynomial.create(
        real_coeffs=new_real_coeffs, interval_coeffs=new_intv_coeffs, dim=dim
    )


@functools.partial(jax.jit, static_argnames=("dim", "power", "centered"))
def integer_power(
    mixed_intv_poly: MixedIntervalPolynomial, power: int, dim: int, *, centered: bool = False
) -> MixedIntervalPolynomial:
    """Polynomial power; centered=True requires an exactly zero constant."""
    degree = dim_coeff_len_to_degree_cache[(dim, mixed_intv_poly.num_coeffs)]
    num_real, groups = integer_power_plan_cache[
        (dim, degree, power, mixed_intv_poly.num_real_coeffs, centered)
    ]
    dtype = mixed_intv_poly.dtype
    zero = jnp.zeros(mixed_intv_poly.data_shape, dtype=dtype)
    real, intervals = [], []
    for index, contributions in enumerate(groups):
        is_interval = index >= num_real
        total = (
            interval_arithmetic.from_point(zero, like=mixed_intv_poly.interval_coeffs)
            if is_interval
            else zero
        )
        for multiplier, factors in contributions:
            term = jnp.ones_like(zero)
            for j, exponent in factors:
                term = interval_arithmetic.multiply(
                    term, interval_arithmetic.power(mixed_intv_poly[j], exponent)
                )
            # Zero-exponent interval factors previously promoted all-real
            # contributions to interval outputs before the multiplier.
            if is_interval and not interval_arithmetic.is_interval(term):
                term = interval_arithmetic.from_point(term, like=mixed_intv_poly.interval_coeffs)
            if multiplier != 1.0:
                term = interval_arithmetic.multiply(term, jnp.asarray(multiplier, dtype=dtype))
            total = interval_arithmetic.add(total, term)
        if is_interval:
            intervals.append(total)
        else:
            real.append(total)

    def stack(values):
        return jnp.stack(values) if values else jnp.empty((0, *zero.shape), dtype=dtype)

    return MixedIntervalPolynomial.create(
        real_coeffs=stack(real),
        interval_coeffs=(
            interval_arithmetic.stack(intervals)
            if intervals
            else interval_arithmetic.from_point(stack([]), like=mixed_intv_poly.interval_coeffs)
        ),
        dim=dim,
    )


class PreparedMatmulPolynomial(NamedTuple):
    """Fixed coefficients and a prepared top block; not a polynomial enclosure."""

    real_coeffs: jax_NDArray
    top: interval_arithmetic.PreparedMatmulOperand


def matmul_by_point(
    poly: MixedIntervalPolynomial | PreparedMatmulPolynomial,
    point: jax_NDArray,
    *,
    polynomial_on_left: bool,
    output_shape: tuple[int, ...],
    output_dtype: Any,
    point_abs: jax_NDArray | None = None,
    **params: Any,
) -> MixedIntervalPolynomial:
    """Apply a point-operand dot to whole coefficient blocks, keeping C first.

    The point operand has degree zero and no interval coefficients; it may be
    a runtime input, not an IR constant. Axis/sharding changes are trace-time metadata. Both fixed and interval
    blocks use the same contraction; interval arithmetic owns endpoint rounding.
    """
    if isinstance(poly, PreparedMatmulPolynomial):
        top = poly.top
        num_top = top.midpoint.shape[0]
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
        block: IntervalInput | interval_arithmetic.PreparedMatmulOperand,
        *,
        left: bool = polynomial_on_left,
        dot_params: dict[str, Any] = block_params,
        axis: int = coefficient_axis,
    ) -> IntervalInput:
        if isinstance(block, interval_arithmetic.PreparedMatmulOperand):
            result = interval_arithmetic.prepared_matmul(
                block, point, prepared_on_left=left, point_abs=point_abs, **dot_params
            )
        else:
            lhs, rhs = (block, point) if left else (point, block)
            result = interval_arithmetic.matrix_multiplication(
                lhs, rhs, point_abs=point_abs, **dot_params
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
        cast(IntervalRep, contract(top))
        if num_top or isinstance(top, interval_arithmetic.PreparedMatmulOperand)
        else interval_arithmetic.from_point(empty, like=top)
    )
    return MixedIntervalPolynomial.create(real, interval, basis=basis)


@functools.partial(jax.jit, static_argnames=("bilinear_form", "output_data_shape", "dim"))
def arbitrary_bilinear(
    poly_a: MixedIntervalPolynomial,
    poly_b: MixedIntervalPolynomial,
    bilinear_form: Callable[[IntervalInput, IntervalInput], IntervalInput],
    output_data_shape: tuple[int, ...],
    dim: int,
) -> MixedIntervalPolynomial:
    """
    Computes the application of an arbitrary bilinear form to two mixed interval polynomials.
    Implements formula (2.14) from the autobound paper.
    Args:
        poly_a: The first mixed interval polynomial.
        poly_b: The second mixed interval polynomial.
        bilinear_form: A callable that takes two IntervalInput arguments and returns an IntervalInput.
        output_data_shape: The shape of the data in the resulting polynomial coefficients.
        dim: The dimension of the polynomials.
    Returns:
        A new MixedIntervalPolynomial resulting from applying the bilinear form to poly_a and poly_b
    """
    if poly_a.num_interval_coeffs == 0 and poly_b.num_interval_coeffs == 0:
        min_num_real_coeffs = max(poly_a.num_real_coeffs, poly_b.num_real_coeffs)
    elif poly_a.num_interval_coeffs == 0:
        min_num_real_coeffs = poly_b.num_real_coeffs
    elif poly_b.num_interval_coeffs == 0:
        min_num_real_coeffs = poly_a.num_real_coeffs
    else:
        min_num_real_coeffs = min(poly_a.num_real_coeffs, poly_b.num_real_coeffs)
    degree_a = dim_coeff_len_to_degree_cache[(dim, poly_a.num_coeffs)]
    degree_b = dim_coeff_len_to_degree_cache[(dim, poly_b.num_coeffs)]

    _, _, inverse_indices_tuple = bilinear_exponents_cache.static[(dim, degree_a, degree_b)]
    result_exponents = dim_degree_to_exponents_cache.static[(dim, degree_a + degree_b)][0]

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

    mixed_intv_poly_result = MixedIntervalPolynomial.create(
        real_coeffs=result_real_coeffs, interval_coeffs=result_intv_coeffs, dim=dim
    )
    return mixed_intv_poly_result


@functools.partial(jax.jit, static_argnames=("dim",))
def multiply_interval_polynomials(
    poly_a: MixedIntervalPolynomial, poly_b: MixedIntervalPolynomial, dim: int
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
        dim=dim,
    )  # type: ignore


@functools.partial(jax.jit, static_argnames=("max_degree"))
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
    dim = trust_region.shape[0]
    orig_degree = dim_coeff_len_to_degree_cache[(dim, poly.num_coeffs)]

    if max_degree == 0:
        intv = cast(IntervalRep, eval(poly, trust_region))
        lower, upper = interval_arithmetic.endpoints(intv)
        lower = jnp.asarray(lower, dtype=poly.dtype)
        upper = jnp.asarray(upper, dtype=poly.dtype)
        # ``eval`` can promote through interval ``prod`` when x64 is enabled.
        # A narrowing cast can move an endpoint inward, so widen one target-
        # dtype ULP in each direction to preserve containment.
        if intv.dtype != poly.dtype:
            lower = jnp.nextafter(lower, jnp.asarray(-jnp.inf, dtype=poly.dtype))
            upper = jnp.nextafter(upper, jnp.asarray(jnp.inf, dtype=poly.dtype))
        intv = interval_arithmetic.from_endpoints(lower, upper, like=intv)
        intv = interval_arithmetic.map_structure(lambda x: x.reshape((1, *x.shape)), intv)
        return MixedIntervalPolynomial.create(
            real_coeffs=jnp.empty((0, *intv.shape[1:]), dtype=poly.dtype),
            interval_coeffs=intv,
            dim=dim,
        )
    if orig_degree <= max_degree:
        return poly

    low_deg_indices, ind_and_exp_list = degree_reduction_cache.static[
        (dim, orig_degree, max_degree)
    ]
    low_deg_indices = jnp.array(low_deg_indices)
    new_enclosed_coeff_shape = (len(ind_and_exp_list), *poly.data_shape)

    # Pin dtype to poly's storage dtype throughout. Under x64=True with
    # fp32 input, the prior default-dtype jnp.zeros(...) calls produced
    # fp64 interval-coeff arrays, silently widening dtype mid-pipeline
    # and breaking mixed-precision dispatch downstream.
    poly_dtype = poly.dtype
    if low_deg_indices.shape[0] == poly.num_real_coeffs:
        enclosed_real_coeffs = poly.real_coeffs
        enclosed_intv_coeffs = interval_arithmetic.from_point(
            jnp.zeros(new_enclosed_coeff_shape, dtype=poly_dtype), like=poly.interval_coeffs
        )
        coeffs_to_enclose = poly.interval_coeffs
        reduction_start_index = low_deg_indices.shape[0]

    elif low_deg_indices.shape[0] < poly.num_real_coeffs:
        enclosed_real_coeffs = poly.real_coeffs[low_deg_indices]
        coeffs_to_enclose = interval_arithmetic.concatenate(
            [
                interval_arithmetic.from_point(
                    poly.real_coeffs[len(low_deg_indices) :], like=poly.interval_coeffs
                ),
                poly.interval_coeffs,
            ],
            axis=0,
        )
        enclosed_intv_coeffs = interval_arithmetic.from_point(
            jnp.zeros(new_enclosed_coeff_shape, dtype=poly_dtype), like=poly.interval_coeffs
        )
        reduction_start_index = low_deg_indices.shape[0]

    else:  # low_deg_indices.shape[0] > poly.num_real_coeffs
        enclosed_real_coeffs = poly.real_coeffs
        offset_in_intv = len(low_deg_indices) - poly.num_real_coeffs
        coeffs_to_enclose = poly.interval_coeffs[offset_in_intv:]
        enclosed_intv_coeffs = interval_arithmetic.concatenate(
            [
                poly.interval_coeffs[low_deg_indices - poly.num_real_coeffs],
                interval_arithmetic.from_point(
                    jnp.zeros(new_enclosed_coeff_shape, dtype=poly_dtype),
                    like=poly.interval_coeffs,
                ),
            ],
            axis=0,
        )
        reduction_start_index = low_deg_indices.shape[0]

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

    return MixedIntervalPolynomial.create(
        real_coeffs=enclosed_real_coeffs,
        interval_coeffs=enclosed_intv_coeffs,
        dim=dim,
    )


functools.partial(jax.jit, static_argnames=("dim_inner",))


def compose_polynomials(
    outer_poly: MixedIntervalPolynomial, inner_poly: MixedIntervalPolynomial, dim_inner: int
) -> MixedIntervalPolynomial:
    """
    Computes the composition of two mixed interval polynomials.
    Args:
        outer_poly: The outer mixed interval polynomial. Assumed to be of dimension 1, i.e., a univariate polynomial.
        inner_poly: The inner mixed interval polynomial.
        dim_inner: The dimension of the inner polynomial.
    """
    try:
        dim_coeff_len_to_degree_cache[(1, outer_poly.num_coeffs)]
    except KeyError:
        raise ValueError("The outer polynomial must be univariate.") from None
    degree_outer = dim_coeff_len_to_degree_cache[(1, outer_poly.num_coeffs)]

    ## Adjust inner polynomial to have zero constant term ()
    p0 = inner_poly[0]
    if interval_arithmetic.is_interval(p0):
        adj_interval_coeffs = interval_arithmetic.at_set(inner_poly.interval_coeffs, 0, 0.0)
        inner_poly = MixedIntervalPolynomial.create(
            real_coeffs=inner_poly.real_coeffs, interval_coeffs=adj_interval_coeffs, dim=dim_inner
        )
    else:
        adj_real_coeffs = inner_poly.real_coeffs.at[0].set(0.0)
        inner_poly = MixedIntervalPolynomial.create(
            real_coeffs=adj_real_coeffs, interval_coeffs=inner_poly.interval_coeffs, dim=dim_inner
        )

    _cp_dtype = inner_poly.dtype
    carry_poly = MixedIntervalPolynomial.create(
        real_coeffs=jnp.zeros((1, *inner_poly.data_shape), dtype=_cp_dtype),
        interval_coeffs=interval_arithmetic.from_point(
            jnp.empty((0, *inner_poly.data_shape), dtype=_cp_dtype),
            like=inner_poly.interval_coeffs,
        ),
        dim=dim_inner,
    )
    for i in range(degree_outer + 1):
        term = integer_power(inner_poly, i, dim_inner, centered=True)
        ## Because we set the constant term of inner_poly to zero, the terms with degree less than i are zero.
        term = scalar_multiply_nonzero_coeffs(
            term, outer_poly[i], non_zero_degree=i - 1, dim=dim_inner
        )
        carry_poly = add(carry_poly, term, dim_inner)

    return carry_poly
