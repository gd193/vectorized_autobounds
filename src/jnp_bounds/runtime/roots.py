"""Native ray-envelope roots and scalar radius solvers."""

from functools import cache
from math import prod

import jax
import jax.numpy as jnp
import numpy as np

from jnp_bounds.polynomial_roots import RootResult
from jnp_bounds.primitives.registry import Algorithm, NativeTarget, Params, select_target
from jnp_bounds.types import IntervalRep, MixedIntervalPolynomial

from .compose import (
    _SCALAR_ADDRESS_SLOTS,
    Representation,
    _components,
    _header,
    _range_addressing,
    _region_storage,
    _representation,
    _traced_platform,
)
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
    _region_reader,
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
    ray = _ray_body(
        dim, degree, direction_slot, bool(stored[1]), lower_open, direction_columns,
        direction_column, (broadcast_side, broadcast_lo, broadcast_hi, broadcast_level),
    )
    body = f"""{_coefficient_reader("coefficients", dim, degree, stored, 0)}
    const auto p = coefficients.load(tid);
{ray}"""
    return _kernel("ray_envelope_roots", dtype, _ROOTS_HEADER, body, representation)


def _ray_body(
    dim: int,
    degree: int,
    direction_slot: int,
    interval_top: bool,
    lower_open: bool,
    direction_columns: str = "args.batch",
    direction_column: str = "tid",
    shared: tuple[bool, bool, bool, bool] = (False, False, False, False),
    *,
    enclosure: str = "p",
) -> str:
    side, lo, hi, level = (
        f"{_input(slot, scalar)}[{'0' if scalar_is_shared else 'tid'}]"
        for slot, scalar, scalar_is_shared in zip(
            range(direction_slot + 1, direction_slot + 5),
            ("i32", "T", "T", "T"),
            shared,
            strict=True,
        )
    )
    return f"""    const auto* directions = {_input(direction_slot)};
    Vec<T, {dim}> direction{{}};
    for (int axis = 0; axis < {dim}; ++axis) {{
        direction[axis] = directions[axis * {direction_columns} + {direction_column}];
    }}
    const auto result = jnp::roots::ray_envelope_roots<T, {dim}, {degree},
        {str(interval_top).lower()}, {str(lower_open).lower()}>(
        {enclosure}, direction, {side}, {lo}, {hi}, {level});
    auto* roots = {_output(0, lane="lane")};
    for (int i = 0; i < 3; ++i) {{
        roots[i * args.batch + tid] = result.roots[i];
    }}
    {_output(1, "i32", lane="lane")}[tid] = result.status;"""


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

def emit_fused_compose_ray_root_kernel(
    target: NativeTarget,
    *,
    dtype: np.dtype,
    dim: int,
    degree: int,
    stored: tuple[int, int],
    representation: Representation,
    has_bias: bool,
    range_axes: int | None,
    lower_open: bool,
    address_buffer: bool = False,
) -> KernelSpec:
    """Specialize the terminal composition and ray solve on their active buffers."""
    return _emit_fused_compose_ray_root_kernel(
        target, np.dtype(dtype), int(dim), int(degree), _canonical_layout(stored),
        representation, bool(has_bias), None if range_axes is None else int(range_axes),
        bool(lower_open), bool(address_buffer),
    )


@cache
def _emit_fused_compose_ray_root_kernel(
    target: NativeTarget,
    dtype: np.dtype,
    dim: int,
    degree: int,
    stored: tuple[int, int],
    representation: Representation,
    has_bias: bool,
    range_axes: int | None,
    lower_open: bool,
    address_buffer: bool,
) -> KernelSpec:
    if range_axes is not None and range_axes < -1:
        raise ValueError("Invalid supplied range rank")
    if range_axes is not None and range_axes > _SCALAR_ADDRESS_SLOTS and not address_buffer:
        raise ValueError("Range layout exceeds the available launch scalar slots")
    if address_buffer and (range_axes is None or range_axes <= 0):
        raise ValueError("Address buffer requires a nontrivial supplied range layout")
    body = [
        _region_reader(dim),
        _coefficient_reader("coefficients", dim, degree, stored, 2),
        "    auto p = coefficients.load(tid);",
    ]
    slot = 5 if stored[1] else 3
    if has_bias:
        body.append(f"    p.fixed[0] += BiasReader<T>{{{_input(slot)}, args.scalars[1]}}.load(tid);")
        slot += 1
    if range_axes is None:
        body.append("    constexpr auto supplied = Interval<T>::unconstrained();")
    else:
        buffers = f"{_input(slot)}, {_input(slot + 1)}"
        slot += 2
        if range_axes == -1:
            body.append(f"    const DirectRangeReader<T, Codec> range{{{buffers}}};")
        else:
            if address_buffer:
                body.extend((
                    f"    const auto* address = {_input(slot, 'u32')};",
                    "    const auto word = [&](int i) { return i64((u64(address[i + 1]) << 32) | address[i]); };",
                ))
                slot += 1
                strides = (f"word({i * 4})" for i in range(range_axes))
                sizes = (f"word({i * 4 + 2})" for i in range(range_axes))
            else:
                strides = (f"i64(u64(args.scalars[{3 + i}]) >> 32)" for i in range(range_axes))
                sizes = (f"i64(u64(args.scalars[{3 + i}]) & 0xffffffffu)" for i in range(range_axes))
            indices = ", ".join("{" + ", ".join(values) + "}" for values in (strides, sizes))
            body.append(f"    const RangeReader<T, Codec, {range_axes}> range{{{buffers}, {indices}}};")
        body.append("    const auto supplied = range.load(tid);")
    body.extend((
        f"    auto composed = {target.algo_cpp}::template compose<Prim>(p, X, supplied);",
        "    // Match the coefficient codec at the logical composition boundary.",
        "    for (int row = 0; row < composed.enclosure.n_top; ++row) {",
        "        const auto stored = Codec::pack(composed.enclosure.top[row]);",
        "        composed.enclosure.top[row] = Codec::unpack(stored[0], stored[1]);",
        "    }",
    ))
    header = _header(target, dtype, representation, composition=True)
    compose_cpp = "\n".join(f"    {line}" for part in body for line in part.splitlines())
    ray_cpp = _ray_body(dim, degree, slot, True, lower_open, enclosure="enclosure")
    source = f"""#include "{_ROOTS_HEADER}"
{header}
JNP_HD JNP_FORCEINLINE void body(const LaunchArgs& args, i64 index) {{
    const auto enclosure = [&] {{
        const auto lane = args.decode_lane(index);
        const i64 tid = lane.tid;
{compose_cpp}
        return composed.enclosure;
    }}();
    const auto lane = args.decode_lane(index);
    const i64 tid = lane.tid;
{ray_cpp}
}}
JNP_DEFINE_KERNEL(body)
"""
    return KernelSpec("fused_compose_ray_roots", source)


def fused_compose_ray_roots(
    primitive: str,
    P: MixedIntervalPolynomial,
    X: IntervalRep,
    direction: jax.Array,
    *,
    side: jax.Array,
    degree: int,
    algorithm: Algorithm = "specialized",
    provider: str | None = None,
    params: Params = (),
    batched: bool = False,
    bias: jax.Array | None = None,
    supplied_range: IntervalRep | None = None,
    domain: tuple = (0.0, jnp.inf),
    lower_open: bool = True,
    level: jax.Array | float = 0.0,
) -> RootResult:
    """Compose the enclosure over X and solve its selected ray envelope in registers.

    The direction has a leading dimension axis. The supplied range describes
    the argument after any bias, as in native composition.
    """
    dtype, dim = np.dtype(P.dtype), P.dim
    target = select_target(primitive, algorithm, params, dim=dim, degree=degree, dtype=dtype,
                           provider=provider)
    if not _readable(P, degree):
        raise NotImplementedError("Fused ray roots require a supported monomial coefficient layout")
    representation = _representation(P.interval_coeffs)
    if P.interval_coeffs.dtype != dtype or X.dtype != dtype:
        raise TypeError("Coefficients and region must share a dtype")
    shape = P.data_shape
    if P.interval_coeffs.shape[1:] != shape:
        raise ValueError("Fixed and interval coefficients must have the same data shape")
    batch = prod(shape)
    features, box = _region_storage(_components(X, representation), shape, dim, batched=batched)
    coefficients = _operand(P, representation, batch)
    inputs = [*box, *coefficients]
    ranks = [2] * len(inputs)
    bias_size = 0
    if bias is not None:
        bias = jnp.asarray(bias)
        if bias.dtype != dtype:
            raise TypeError("Bias must have the coefficient dtype")
        feature_shape = shape[1:] if batched else shape
        bias = (jnp.broadcast_to(bias, feature_shape) if bias.ndim else bias).reshape(-1)
        bias_size = bias.size
        inputs.append(bias)
        ranks.append(1)

    range_axes = None
    layout = ()
    if supplied_range is not None:
        if supplied_range.dtype != dtype:
            raise TypeError("Supplied value range must have the coefficient dtype")
        a, b = _components(supplied_range, representation)
        layout = _range_addressing(supplied_range.shape, shape)
        if prod(supplied_range.shape) == batch:
            range_axes = -1
            layout = ()
        else:
            range_axes = len(layout)
        inputs.extend((a.reshape(-1), b.reshape(-1)))
        ranks.extend((1, 1))
    wide = len(layout) > _SCALAR_ADDRESS_SLOTS or any(
        value > 0xffffffff for pair in layout for value in pair
    )
    scalars = [features, bias_size, 0]
    if wide:
        words = [
            word for pair in layout for value in pair for word in (value & 0xffffffff, value >> 32)
        ]
        inputs.append(jnp.asarray(words, dtype=jnp.uint32))
        ranks.append(1)
    else:
        for stride, size in layout:
            word = (stride << 32) | size
            scalars.append(word if word < 1 << 63 else word - (1 << 64))

    direction = jnp.asarray(direction)
    if direction.ndim < 1 or direction.dtype != dtype:
        raise TypeError("Direction must have a dimension axis and match coefficient dtype")
    if direction.shape[0] != dim:
        raise ValueError("Polynomial and direction dimensions must match")
    if prod(direction.shape[1:]) == 1:
        direction = direction.reshape(dim)
    direction = _broadcast_vector(direction, shape).reshape(dim, batch)
    lo, hi = domain
    selector, lo, hi, levels = (
        jnp.broadcast_to(jnp.asarray(value, dtype), shape).reshape(batch)
        for value in (side, lo, hi, level)
    )
    selector = jnp.where(selector == 1, 1, jnp.where(selector == -1, -1, 0)).astype(jnp.int32)
    if not batch:
        roots = jnp.empty((3, *shape), dtype)
        return RootResult(roots, jnp.isfinite(roots), jnp.empty(shape, jnp.int32))

    inputs.extend((direction, selector, lo, hi, levels))
    ranks.extend((2, 1, 1, 1, 1))
    spec = emit_fused_compose_ray_root_kernel(
        target, dtype=dtype, dim=dim, degree=degree, stored=_stored_layout(P),
        representation=representation, has_bias=bias is not None, range_axes=range_axes,
        lower_open=lower_open, address_buffer=wide,
    )
    roots, status = invoke_kernel(
        spec, inputs,
        (jax.ShapeDtypeStruct((3, batch), dtype), jax.ShapeDtypeStruct((batch,), jnp.int32)),
        batch=batch, in_ranks=ranks, out_ranks=(2, 1), scalars=scalars,
        platform=_traced_platform(inputs),
    )
    roots = roots.reshape(3, *shape)
    return RootResult(roots, jnp.isfinite(roots), status.reshape(shape))


def emit_cubic_bound_kernel(*, dtype: np.dtype, steps: int) -> KernelSpec:
    return _emit_cubic_bound_kernel(np.dtype(dtype), int(steps))


@cache
def _emit_cubic_bound_kernel(dtype: np.dtype, steps: int) -> KernelSpec:
    operands = ", ".join(f"{_input(slot)}[tid]" for slot in range(4))
    body = f"    {_output(0, lane='lane')}[tid] = jnp::roots::cubic_bound<T, {steps}>({operands});"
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
    {_output(0, lane="lane")}[tid] = jnp::roots::quadratic_distance<T, {dim}, {steps}>(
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
