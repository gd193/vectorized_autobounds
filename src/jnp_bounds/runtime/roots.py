"""Native cubic bound and quadratic distance solvers."""

from functools import cache
from math import prod

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from .compose import traced_platform
from .ffi import KernelSpec, invoke_kernel
from .stages import FLOAT_DTYPES, input_ptr, output_ptr, stage_kernel

_ROOTS_HEADER = "jnp/algebra/roots.hpp"


def _broadcast_vector(value: jax.Array, shape: tuple[int, ...]) -> jax.Array:
    """Broadcast trailing query dimensions while preserving the leading vector axis."""
    dim = value.shape[0]
    aligned = (dim,) + (1,) * (len(shape) + 1 - value.ndim) + value.shape[1:]
    return jnp.broadcast_to(value.reshape(aligned), (dim, *shape))


def emit_cubic_bound_kernel(*, dtype: np.dtype, steps: int) -> KernelSpec:
    return _emit_cubic_bound_kernel(np.dtype(dtype), int(steps))


@cache
def _emit_cubic_bound_kernel(dtype: np.dtype, steps: int) -> KernelSpec:
    operands = ", ".join(f"{input_ptr(slot)}[tid]" for slot in range(4))
    body = (
        f"    {output_ptr(0, lane='lane')}[tid] = jnp::roots::cubic_bound<T, {steps}>({operands});"
    )
    return stage_kernel("solve_3rd_order_bound", dtype, _ROOTS_HEADER, body)


def solve_3rd_order_bound(
    K0: jax.Array, K1: jax.Array, K2: jax.Array, K3: jax.Array, *, steps: int = 6
) -> jax.Array:
    """Solve the nonnegative cubic bound equation over broadcast inputs."""
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    coefficients = jnp.broadcast_arrays(K0, K1, K2, K3)
    dtype = jnp.result_type(*coefficients)
    if dtype not in FLOAT_DTYPES:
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
        platform=traced_platform(inputs),
    )
    return radius.reshape(shape)


def emit_quadratic_distance_kernel(*, dtype: np.dtype, dim: int, steps: int) -> KernelSpec:
    return _emit_quadratic_distance_kernel(np.dtype(dtype), int(dim), int(steps))


@cache
def _emit_quadratic_distance_kernel(dtype: np.dtype, dim: int, steps: int) -> KernelSpec:
    body = f"""    const auto* gradient = {input_ptr(1)};
    const auto* eigenvalues = {input_ptr(2)};
    Vec<T, {dim}> v{{}}, lam{{}};
    for (int axis = 0; axis < {dim}; ++axis) {{
        const i64 column = axis * args.batch + tid;
        v[axis] = gradient[column];
        lam[axis] = eigenvalues[column];
    }}
    {output_ptr(0, lane="lane")}[tid] = jnp::roots::quadratic_distance<T, {dim}, {steps}>(
        {input_ptr(0)}[tid], v, lam, {input_ptr(3)}[tid]);"""
    return stage_kernel("quadratic_distance_root", dtype, _ROOTS_HEADER, body)


def quadratic_distance_root(
    constant: ArrayLike,
    projected_gradient: jax.Array,
    eigenvalues: jax.Array,
    error_radius: ArrayLike,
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
    if dtype not in FLOAT_DTYPES or lam.dtype != dtype:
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
        platform=traced_platform(inputs),
    )
    return radius.reshape(shape)
