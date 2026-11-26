"""Register-local enclosure readers and writers over [coefficients, columns] buffers."""

from functools import cache
from math import prod
from typing import Any

import warp as wp

from jnp_bounds.primitives.composition import supports_coefficient_layout

from ...protocols import as_warp_dtype
from ..types import dtype_to_vec2_map
from .arrays import array_reader, array_writer
from .intervals import interval_codec


def coefficient_reader(
    dtype: Any,
    stored: tuple[int, int],
    target: tuple[int, int],
    batch: int,
    *,
    interval_representation: str | type = "endpoints",
    contiguous: bool = False,
    vector_features: int = 1,
) -> Any:
    """Read stored fixed and interval coefficients into the target register layout."""
    codec = interval_codec(interval_representation)
    return _coefficient_reader(
        as_warp_dtype(dtype),
        stored,
        target,
        int(batch),
        codec.representation,
        contiguous,
        vector_features if codec.compact and stored[1] else 1,
    )


@cache
def _coefficient_reader(
    dtype: Any,
    stored: tuple[int, int],
    target: tuple[int, int],
    batch: int,
    interval_representation: str | type = "endpoints",
    contiguous: bool = False,
    vector_features: int = 1,
) -> Any:
    """read(r, al, au, tid) -> (fixed, top endpoints) in the target layout.

    Stored intervals must fill the target top block exactly, or be absent:
    then missing coefficients are zero and fixed ones past the split become
    point intervals.
    """
    if not supports_coefficient_layout(stored, target):
        raise ValueError(f"Stored coefficient layout {stored} does not fit target layout {target}")
    num_real, num_intv = stored
    fixed, count = target
    codec = interval_codec(interval_representation)
    converted = codec.requires_conversion
    unpack: Any = codec.device_functions(dtype)[1] if converted else None
    interval = dtype_to_vec2_map[dtype]
    real_t = wp.types.vector(length=fixed, dtype=dtype)
    top_t = wp.types.vector(length=2 * count, dtype=dtype)
    stored_t = wp.types.vector(length=num_real, dtype=dtype)
    options = {"contiguous": contiguous}
    rr = array_reader(num_real, dtype, batch, **options)
    ra: Any = None
    rb: Any = None
    read_radius: Any = None
    radius_t: Any = None
    if num_intv:
        ra = array_reader(num_intv, dtype, batch, stride=2, **options)
        if codec.compact:
            read_radius = array_reader(num_intv, dtype, batch // vector_features, **options)
            radius_t = wp.types.vector(length=num_intv, dtype=dtype)
        else:
            rb = array_reader(num_intv, dtype, batch, stride=2, offset=1, **options)
    arr = wp.array2d(dtype=dtype)

    @wp.func
    def read(r: arr, al: arr, au: arr, tid: wp.int32):
        top = top_t()
        if wp.static(num_intv > 0):
            top = ra(al, top, tid)
            if wp.static(codec.compact):
                radii = read_radius(au, radius_t(), tid / wp.int32(wp.static(vector_features)))
                for k in range(wp.static(count)):
                    top[2 * k + 1] = radii[k]
            else:
                top = rb(au, top, tid)
            if wp.static(converted):
                for k in range(wp.static(count)):
                    value = unpack(interval(top[2 * k], top[2 * k + 1]))
                    top[2 * k] = value[0]
                    top[2 * k + 1] = value[1]
        if wp.static(num_real == fixed):
            real = rr(r, real_t(), tid)
        else:
            values = rr(r, stored_t(), tid)
            real = real_t()
            for i in range(wp.static(min(num_real, fixed))):
                real[i] = values[i]
            for k in range(wp.static(max(num_real - fixed, 0))):
                top[2 * k] = values[wp.static(fixed) + k]
                top[2 * k + 1] = values[wp.static(fixed) + k]
        return real, top

    return read


def region_reader(
    dtype: Any,
    dim: int,
    batch: int,
    *,
    interval_representation: str | type = "endpoints",
    contiguous: bool = False,
    radius_dim: int | None = None,
    radius_features: int = 1,
) -> Any:
    """Read the endpoints of one query region into registers."""
    codec = interval_codec(interval_representation)
    return _region_reader(
        as_warp_dtype(dtype),
        dim,
        int(batch),
        codec.representation,
        contiguous,
        radius_dim if codec.compact and radius_dim != dim else None,
        radius_features if codec.compact else 1,
    )


@cache
def _region_reader(
    dtype: Any,
    dim: int,
    batch: int,
    interval_representation: str | type = "endpoints",
    contiguous: bool = False,
    radius_dim: int | None = None,
    radius_features: int = 1,
) -> Any:
    """read(zl, zu, tid) -> (lo, hi) endpoint vectors of one query region."""
    codec = interval_codec(interval_representation)
    converted = codec.requires_conversion
    unpack: Any = codec.device_functions(dtype)[1] if converted else None
    interval = dtype_to_vec2_map[dtype]
    rz = array_reader(dim, dtype, batch, contiguous=contiguous)
    z_t = wp.types.vector(length=dim, dtype=dtype)
    stored_dim = dim if radius_dim is None else radius_dim
    read_radius: Any = None
    radius_t: Any = None
    if codec.compact:
        read_radius = array_reader(
            stored_dim, dtype, batch // radius_features, contiguous=contiguous
        )
        radius_t = wp.types.vector(length=stored_dim, dtype=dtype)
    arr = wp.array2d(dtype=dtype)

    @wp.func
    def read(zl: arr, zu: arr, tid: wp.int32):
        lo = rz(zl, z_t(), tid)
        hi = z_t()
        if wp.static(codec.compact):
            radius = read_radius(zu, radius_t(), tid / wp.int32(wp.static(radius_features)))
            for i in range(wp.static(dim)):
                if wp.static(stored_dim == 1):
                    hi[i] = radius[0]
                else:
                    hi[i] = radius[i]
        else:
            hi = rz(zu, z_t(), tid)
        if wp.static(converted):
            for i in range(wp.static(dim)):
                value = unpack(interval(lo[i], hi[i]))
                lo[i] = value[0]
                hi[i] = value[1]
        return lo, hi

    return read


def value_range_layout(shape, target):
    """(output stride, stored extent) for each contiguous run of varying axes."""
    if len(shape) > len(target):
        raise ValueError("Supplied range must broadcast to the polynomial data shape")
    axes = []
    stride = 1
    for size, extent in zip(reversed((1,) * (len(target) - len(shape)) + shape), reversed(target), strict=True):
        if size == extent and size > 1:
            if axes and axes[-1][0] * axes[-1][1] == stride:
                step, count = axes.pop()
                axes.append((step, count * size))
            else:
                axes.append((stride, size))
        elif size != 1 and size != extent:
            raise ValueError("Supplied range must broadcast to the polynomial data shape")
        stride *= extent
    return tuple(reversed(axes))


def value_range_reader(dtype, batch, layout, *, contiguous=False):
    return _value_range_reader(as_warp_dtype(dtype), int(batch), layout, contiguous)


@cache
def _value_range_reader(dtype, batch, layout, contiguous):
    columns = prod(size for _, size in layout)
    read_one = array_reader(1, dtype, columns, contiguous=contiguous)
    one_t = wp.types.vector(length=1, dtype=dtype)
    interval = dtype_to_vec2_map[dtype]
    arr = wp.array2d(dtype=dtype)

    @wp.func
    def read(lower: arr, upper: arr, tid: wp.int32) -> interval:
        index = tid
        if wp.static(columns != batch):
            index = tid / wp.int32(wp.static(batch))
            for axis in range(wp.static(len(layout))):
                stride, size = wp.static(layout[axis][0]), wp.static(layout[axis][1])
                index = index * size + (tid / stride) % size
        lo, hi = read_one(lower, one_t(), index), read_one(upper, one_t(), index)
        return interval(lo[0], hi[0])

    return read


def coefficient_writer(
    dtype: Any,
    layout: tuple[int, int],
    batch: int,
    *,
    interval_representation: str | type = "endpoints",
    contiguous: bool = False,
    prepared_matmul: tuple[float, float] | None = None,
) -> Any:
    """Write register-local coefficients and return radii for compact storage."""
    return _coefficient_writer(
        as_warp_dtype(dtype),
        layout,
        int(batch),
        interval_codec(interval_representation).representation,
        contiguous,
        prepared_matmul,
    )


@cache
def _coefficient_writer(
    dtype: Any,
    layout: tuple[int, int],
    batch: int,
    interval_representation: str | type = "endpoints",
    contiguous: bool = False,
    prepared_matmul: tuple[float, float] | None = None,
) -> Any:
    """write(r, al, au, real, top, tid) through the storage codec.

    prepared_matmul=(alpha, beta) stores Q=alpha*abs(midpoint)+beta*radius as
    the upper buffer: a prepared matmul operand, NOT an interval coefficient.
    """
    num_real, count = layout
    codec = interval_codec(interval_representation)
    converted = codec.requires_conversion
    pack: Any = codec.device_functions(dtype)[0] if converted else None
    interval = dtype_to_vec2_map[dtype]
    prepared = prepared_matmul is not None
    alpha, beta = prepared_matmul or (0.0, 1.0)
    wr = array_writer(num_real, dtype, batch, contiguous=contiguous)
    wa = array_writer(count, dtype, batch, stride=2, contiguous=contiguous)
    radii_t: Any = None
    wb: Any = None
    if codec.compact:
        radii_t = wp.types.vector(length=count, dtype=dtype)
    else:
        wb = array_writer(count, dtype, batch, stride=2, offset=1, contiguous=contiguous)
    real_t = wp.types.vector(length=num_real, dtype=dtype)
    top_t = wp.types.vector(length=2 * count, dtype=dtype)
    arr = wp.array2d(dtype=dtype)

    @wp.func
    def write(r: arr, al: arr, au: arr, real: real_t, top: top_t, tid: wp.int32):
        wr(r, real, tid)
        if wp.static(codec.compact):
            radii = radii_t()
        if wp.static(converted or codec.compact or prepared):
            for k in range(wp.static(count)):
                if wp.static(converted):
                    value = pack(interval(top[2 * k], top[2 * k + 1]))
                    top[2 * k] = value[0]
                    top[2 * k + 1] = value[1]
                if wp.static(codec.compact):
                    radii[k] = top[2 * k + 1]
                if wp.static(prepared):
                    top[2 * k + 1] = (
                        dtype(wp.static(alpha)) * wp.abs(top[2 * k])
                        + dtype(wp.static(beta)) * top[2 * k + 1]
                    )
        wa(al, top, tid)
        if wp.static(codec.compact):
            return radii
        else:
            wb(au, top, tid)
            # Warp requires a value at shared call sites that bind the result.
            return 0

    return write


def interval_writer(
    dtype: Any,
    batch: int,
    *,
    interval_representation: str | type = "endpoints",
    contiguous: bool = False,
) -> Any:
    """Write one register-local interval per column through the storage codec."""
    return _interval_writer(
        as_warp_dtype(dtype),
        int(batch),
        interval_codec(interval_representation).representation,
        contiguous,
    )


@cache
def _interval_writer(
    dtype: Any,
    batch: int,
    interval_representation: str | type = "endpoints",
    contiguous: bool = False,
) -> Any:
    """write(lower, upper, value, tid): one interval per column through the codec."""
    codec = interval_codec(interval_representation)
    converted = codec.requires_conversion
    pack: Any = codec.device_functions(dtype)[0] if converted else None
    interval = dtype_to_vec2_map[dtype]
    write_one = array_writer(1, dtype, batch, contiguous=contiguous)
    one_t = wp.types.vector(length=1, dtype=dtype)
    arr = wp.array2d(dtype=dtype)

    @wp.func
    def write(lower: arr, upper: arr, value: interval, tid: wp.int32):
        if wp.static(converted):
            value = pack(value)
        write_one(lower, one_t(value[0]), tid)
        if wp.static(codec.compact):
            return one_t(value[1])
        else:
            write_one(upper, one_t(value[1]), tid)
            return 0

    return write
