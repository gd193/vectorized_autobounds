"""Native ray-envelope roots and scalar radius solvers."""

from functools import cache
from math import prod

import jax
import jax.numpy as jnp
import numpy as np

from jnp_bounds.polynomial_roots import RootResult
from jnp_bounds.types import MixedIntervalPolynomial

from .compose import Representation, _representation, _traced_platform
from .ffi import KernelSpec, invoke_kernel
from .stages import (
    _FLOAT_DTYPES,
    _canonical_layout,
    _coefficient_reader,
    _input,
    _kernel,
    _operand,
    _output,
    _readable,
    _stored_layout,
)

_ROOTS_HEADER = "jnp/algebra/roots.hpp"


def emit_ray_root_kernel(
    *,
    dtype: np.dtype,
    dim: int,
    degree: int,
    stored: tuple[int, int],
    representation: Representation,
    lower_open: bool,
    broadcast_direction: bool,
    broadcast_side: bool,
    broadcast_lo: bool,
    broadcast_hi: bool,
    broadcast_level: bool,
) -> KernelSpec:
    """Emit the ray solver. A broadcast input stores one shared column."""
    return _emit_ray_root_kernel(
        np.dtype(dtype),
        int(dim),
        int(degree),
        _canonical_layout(stored),
        representation,
        bool(lower_open),
        bool(broadcast_direction),
        bool(broadcast_side),
        bool(broadcast_lo),
        bool(broadcast_hi),
        bool(broadcast_level),
    )


@cache
def _emit_ray_root_kernel(
    dtype: np.dtype,
    dim: int,
    degree: int,
    stored: tuple[int, int],
    representation: Representation,
    lower_open: bool,
    broadcast_direction: bool,
    broadcast_side: bool,
    broadcast_lo: bool,
    broadcast_hi: bool,
    broadcast_level: bool,
) -> KernelSpec:
    direction_slot = 3 if stored[1] else 1
    direction_columns = "1" if broadcast_direction else "args.batch"
    direction_column = "0" if broadcast_direction else "tid"
    side, lo, hi, level = (
        f"{_input(slot, scalar)}[{'0' if shared else 'tid'}]"
        for slot, scalar, shared in zip(
            range(direction_slot + 1, direction_slot + 5),
            ("i32", "T", "T", "T"),
            (broadcast_side, broadcast_lo, broadcast_hi, broadcast_level),
            strict=True,
        )
    )
    interval_top = str(stored[1] > 0).lower()
    lower = str(lower_open).lower()
    body = f"""{_coefficient_reader("coefficients", dim, degree, stored, 0)}
    const auto p = coefficients.load(tid);
    const auto* directions = {_input(direction_slot)};
    Vec<T, {dim}> direction{{}};
    for (int axis = 0; axis < {dim}; ++axis) {{
        direction[axis] = directions[axis * {direction_columns} + {direction_column}];
    }}
    const auto result = jnp::roots::ray_envelope_roots<T, {dim}, {degree}, {interval_top}, {lower}>(
        p, direction, {side}, {lo}, {hi}, {level});
    auto* roots = {_output(0)};
    for (int i = 0; i < 3; ++i) {{
        roots[i * args.batch + tid] = result.roots[i];
    }}
    {_output(1, "i32")}[tid] = result.status;"""
    return _kernel("ray_envelope_roots", dtype, _ROOTS_HEADER, body, representation)


def _broadcast_vector(value: jax.Array, shape: tuple[int, ...]) -> jax.Array:
    """Broadcast trailing query dimensions while preserving the leading vector axis."""
    dim = value.shape[0]
    aligned = (dim,) + (1,) * (len(shape) + 1 - value.ndim) + value.shape[1:]
    return jnp.broadcast_to(value.reshape(aligned), (dim, *shape))


def _scalar_query(value: jax.Array, shape: tuple[int, ...]) -> tuple[jax.Array, bool]:
    if value.size == 1 and value.ndim <= len(shape):
        return value.reshape(1), True
    return jnp.broadcast_to(value, shape).reshape(prod(shape)), False


def ray_envelope_roots(
    poly: MixedIntervalPolynomial,
    direction: jax.Array,
    *,
    side: jax.Array,
    domain: tuple = (0.0, jnp.inf),
    lower_open: bool = True,
    level: jax.Array | float = 0.0,
) -> RootResult:
    """Restrict the polynomial to a ray and solve the selected envelope in registers."""
    direction = jnp.asarray(direction)
    if direction.ndim < 1 or direction.dtype != poly.dtype:
        raise TypeError("Direction must have a dimension axis and match coefficient dtype")
    dim = poly.dim
    if direction.shape[0] != dim:
        raise ValueError("Polynomial and direction dimensions must match")
    try:
        degree = poly.degree
    except (KeyError, ValueError):
        degree = 0
    if degree not in (1, 2, 3) or not _readable(poly, degree):
        raise NotImplementedError(
            "Native ray roots require monomial degree 1/2/3 with fixed lower coefficients"
        )
    shape = poly.data_shape
    batch = prod(shape)
    dtype = np.dtype(poly.dtype)
    broadcast_direction = prod(direction.shape[1:]) == 1
    if broadcast_direction:
        direction = direction.reshape(dim, 1)
    else:
        direction = _broadcast_vector(direction, shape).reshape(dim, batch)

    lo, hi = domain
    (side, broadcast_side), (lo, broadcast_lo), (hi, broadcast_hi), (level_arg, broadcast_level) = (
        _scalar_query(jnp.asarray(value, dtype), shape) for value in (side, lo, hi, level)
    )
    # Preserve the endpoint selector's exact comparison before encoding it as i32.
    side = jnp.where(side == 1, 1, jnp.where(side == -1, -1, 0)).astype(jnp.int32)
    if not batch:
        roots = jnp.empty((3, *shape), dtype)
        return RootResult(roots, jnp.isfinite(roots), jnp.empty(shape, jnp.int32))

    representation = _representation(poly.interval_coeffs)
    coefficients = _operand(poly, representation, batch)
    inputs = [*coefficients, direction, side, lo, hi, level_arg]
    spec = emit_ray_root_kernel(
        dtype=dtype,
        dim=dim,
        degree=degree,
        stored=_stored_layout(poly),
        representation=representation,
        lower_open=lower_open,
        broadcast_direction=broadcast_direction,
        broadcast_side=broadcast_side,
        broadcast_lo=broadcast_lo,
        broadcast_hi=broadcast_hi,
        broadcast_level=broadcast_level,
    )
    roots, status = invoke_kernel(
        spec,
        inputs,
        (jax.ShapeDtypeStruct((3, batch), dtype), jax.ShapeDtypeStruct((batch,), jnp.int32)),
        batch=batch,
        in_ranks=(2,) * (len(coefficients) + 1) + (1, 1, 1, 1),
        out_ranks=(2, 1),
        platform=_traced_platform(inputs),
    )
    roots = roots.reshape(3, *shape)
    return RootResult(roots, jnp.isfinite(roots), status.reshape(shape))


def emit_cubic_bound_kernel(*, dtype: np.dtype, steps: int) -> KernelSpec:
    return _emit_cubic_bound_kernel(np.dtype(dtype), int(steps))


@cache
def _emit_cubic_bound_kernel(dtype: np.dtype, steps: int) -> KernelSpec:
    operands = ", ".join(f"{_input(slot)}[tid]" for slot in range(4))
    body = f"    {_output(0)}[tid] = jnp::roots::cubic_bound<T, {steps}>({operands});"
    return _kernel("solve_3rd_order_bound", dtype, _ROOTS_HEADER, body)


def solve_3rd_order_bound(
    K0: jax.Array, K1: jax.Array, K2: jax.Array, K3: jax.Array, *, steps: int = 6
) -> jax.Array:
    """Solve the nonnegative cubic bound equation over broadcast inputs."""
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    coefficients = jnp.broadcast_arrays(K0, K1, K2, K3)
    dtype = jnp.result_type(*coefficients)
    if dtype not in _FLOAT_DTYPES:
        raise TypeError("Native cubic bound solving supports float32 and float64")
    shape = coefficients[0].shape
    batch = prod(shape)
    if not batch:
        return jnp.empty(shape, dtype)

    inputs = [jnp.asarray(x, dtype).reshape(batch) for x in coefficients]
    (radius,) = invoke_kernel(
        emit_cubic_bound_kernel(dtype=dtype, steps=steps),
        inputs,
        (jax.ShapeDtypeStruct((batch,), dtype),),
        batch=batch,
        in_ranks=(1, 1, 1, 1),
        out_ranks=(1,),
        platform=_traced_platform(inputs),
    )
    return radius.reshape(shape)


def emit_quadratic_distance_kernel(*, dtype: np.dtype, dim: int, steps: int) -> KernelSpec:
    return _emit_quadratic_distance_kernel(np.dtype(dtype), int(dim), int(steps))


@cache
def _emit_quadratic_distance_kernel(dtype: np.dtype, dim: int, steps: int) -> KernelSpec:
    body = f"""    const auto* gradient = {_input(1)};
    const auto* eigenvalues = {_input(2)};
    Vec<T, {dim}> v{{}}, lam{{}};
    for (int axis = 0; axis < {dim}; ++axis) {{
        const i64 column = axis * args.batch + tid;
        v[axis] = gradient[column];
        lam[axis] = eigenvalues[column];
    }}
    {_output(0)}[tid] = jnp::roots::quadratic_distance<T, {dim}, {steps}>(
        {_input(0)}[tid], v, lam, {_input(3)}[tid]);"""
    return _kernel("quadratic_distance_root", dtype, _ROOTS_HEADER, body)


def quadratic_distance_root(
    constant: jax.Array,
    projected_gradient: jax.Array,
    eigenvalues: jax.Array,
    error_radius: jax.Array,
    *,
    steps: int = 24,
) -> jax.Array:
    """Solve for the distance to the error-adjusted quadratic's zero set."""
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    v, lam = jnp.asarray(projected_gradient), jnp.asarray(eigenvalues)
    if v.ndim < 1 or lam.ndim < 1 or v.shape[0] != lam.shape[0] or not v.shape[0]:
        raise ValueError("Gradient and eigenvalues require the same nonempty dimension axis")
    dtype = np.dtype(v.dtype)
    if dtype not in _FLOAT_DTYPES or lam.dtype != dtype:
        raise TypeError("Gradient and eigenvalues must share a float32/float64 dtype")
    dim = v.shape[0]
    c, error = (jnp.asarray(x, dtype) for x in (constant, error_radius))
    shape = jnp.broadcast_shapes(v.shape[1:], lam.shape[1:], c.shape, error.shape)
    if dim not in (1, 2, 3):
        raise NotImplementedError("Native quadratic distance supports dimensions 1, 2, 3")
    batch = prod(shape)
    if not batch:
        return jnp.empty(shape, dtype)

    inputs = [
        jnp.broadcast_to(c, shape).reshape(batch),
        _broadcast_vector(v, shape).reshape(dim, batch),
        _broadcast_vector(lam, shape).reshape(dim, batch),
        jnp.broadcast_to(error, shape).reshape(batch),
    ]
    (radius,) = invoke_kernel(
        emit_quadratic_distance_kernel(dtype=dtype, dim=dim, steps=steps),
        inputs,
        (jax.ShapeDtypeStruct((batch,), dtype),),
        batch=batch,
        in_ranks=(1, 2, 2, 1),
        out_ranks=(1,),
        platform=_traced_platform(inputs),
    )
    return radius.reshape(shape)
