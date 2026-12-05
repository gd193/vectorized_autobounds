"""Register-local enclosure readers and writers over [coefficients, columns] buffers."""

from functools import cache
import math
from math import prod
from typing import Any

import warp as wp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.primitives.composition import supports_coefficient_layout

from ...protocols import as_warp_dtype
from ..types import dtype_to_vec2_map
from .arrays import _contiguous_2d_store, array_reader, array_writer
from .intervals import interval_codec


def coefficient_reader(
    dtype: Any,
    stored: tuple[int, int],
    target: tuple[int, int],
    batch: int,
    *,
    interval_representation: str | type,
    contiguous: bool = False,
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
    )


@cache
def _coefficient_reader(
    dtype: Any,
    stored: tuple[int, int],
    target: tuple[int, int],
    batch: int,
    interval_representation: str | type,
    contiguous: bool = False,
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
    if num_intv:
        ra = array_reader(num_intv, dtype, batch, stride=2, **options)
        rb = array_reader(num_intv, dtype, batch, stride=2, offset=1, **options)
    arr = wp.array2d(dtype=dtype)

    @wp.func
    def read(r: arr, al: arr, au: arr, tid: wp.int32):
        top = top_t()
        if wp.static(num_intv > 0):
            top = ra(al, top, tid)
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
    interval_representation: str | type,
    contiguous: bool = False,
) -> Any:
    """Read the endpoints of one query region into registers."""
    codec = interval_codec(interval_representation)
    return _region_reader(
        as_warp_dtype(dtype),
        dim,
        int(batch),
        codec.representation,
        contiguous,
    )


@cache
def _region_reader(
    dtype: Any,
    dim: int,
    batch: int,
    interval_representation: str | type,
    contiguous: bool = False,
) -> Any:
    """read(zl, zu, tid) -> (lo, hi) endpoint vectors of one query region."""
    codec = interval_codec(interval_representation)
    converted = codec.requires_conversion
    unpack: Any = codec.device_functions(dtype)[1] if converted else None
    interval = dtype_to_vec2_map[dtype]
    rz = array_reader(dim, dtype, batch, contiguous=contiguous)
    z_t = wp.types.vector(length=dim, dtype=dtype)
    arr = wp.array2d(dtype=dtype)

    @wp.func
    def read(zl: arr, zu: arr, tid: wp.int32):
        lo = rz(zl, z_t(), tid)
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


def value_range_reader(dtype, batch, layout, *, interval_representation, contiguous=False):
    return _value_range_reader(
        as_warp_dtype(dtype), int(batch), layout,
        interval_codec(interval_representation).representation, contiguous,
    )


@cache
def _value_range_reader(dtype, batch, layout, representation, contiguous):
    columns = prod(size for _, size in layout)
    read_one = array_reader(1, dtype, columns, contiguous=contiguous)
    one_t = wp.types.vector(length=1, dtype=dtype)
    interval = dtype_to_vec2_map[dtype]
    arr = wp.array2d(dtype=dtype)
    unpack = interval_codec(representation).unpack(dtype)

    @wp.func
    def read(lower: arr, upper: arr, tid: wp.int32) -> interval:
        index = tid
        if wp.static(columns != batch):
            index = tid / wp.int32(wp.static(batch))
            for axis in range(wp.static(len(layout))):
                stride, size = wp.static(layout[axis][0]), wp.static(layout[axis][1])
                index = index * size + (tid / stride) % size
        lo, hi = read_one(lower, one_t(), index), read_one(upper, one_t(), index)
        return unpack(interval(lo[0], hi[0]))

    return read


def prepared_output_layout(shape, axes):
    """Canonical contraction layout and size for a prepared store."""
    order, outer, n = ia.contraction_layout(shape, axes)
    if order == tuple(range(len(shape))):
        return (), outer, n
    strides = tuple(math.prod(shape[i + 1:]) for i in range(len(shape)))
    return tuple((strides[i], shape[i]) for i in order), outer, n


@cache
def _packed_coefficient_writer(dtype, layout, batch, n, addressing, pack, contiguous):
    fixed, count = layout
    real_t = wp.types.vector(length=fixed, dtype=dtype)
    top_t = wp.types.vector(length=2 * count, dtype=dtype)
    interval = dtype_to_vec2_map[dtype]
    arr = wp.array2d(dtype=dtype)
    wr = array_writer(fixed, dtype, batch, contiguous=contiguous)
    put = _contiguous_2d_store(dtype)

    @wp.func
    def write(r: arr, packed: arr, unused: arr, real: real_t, top: top_t, tid: wp.int32):
        wr(r, real, tid)
        query = tid / wp.int32(wp.static(batch))
        idx = tid % wp.int32(wp.static(batch))
        if wp.static(len(addressing) > 0):
            idx = wp.int32(0)
            for i in range(wp.static(len(addressing))):
                stride = wp.int32(wp.static(addressing[i][0]))
                size = wp.int32(wp.static(addressing[i][1]))
                idx = idx * size + (tid / stride) % size
        group = idx / wp.int32(wp.static(n))
        feature = idx % wp.int32(wp.static(n))
        column = group * wp.int32(wp.static(3 * n)) + feature
        for k in range(wp.static(count)):
            value = pack(interval(top[2*k], top[2*k + 1]))
            row = query * wp.int32(wp.static(count)) + k
            for i in range(wp.static(3)):
                offset = column + wp.int32(wp.static(i*n))
                if wp.static(contiguous):
                    pos = wp.int64(row) * wp.int64(wp.static(3*batch)) + wp.int64(offset)
                    put(packed, pos, value[i])
                else:
                    packed[row, offset] = value[i]

    return write


def coefficient_writer(
    dtype: Any,
    layout: tuple[int, int],
    batch: int,
    *,
    interval_representation: str | type,
    contiguous: bool = False,
    prepare_matmul: int = 0,
    addressing: tuple = (),
) -> Any:
    """Write register-local coefficients through the storage codec."""
    return _coefficient_writer(
        as_warp_dtype(dtype),
        layout,
        int(batch),
        interval_codec(interval_representation).representation,
        contiguous,
        prepare_matmul,
        addressing,
    )


@cache
def _coefficient_writer(
    dtype: Any,
    layout: tuple[int, int],
    batch: int,
    interval_representation: str | type,
    contiguous: bool = False,
    prepare_matmul: int = 0,
    addressing: tuple = (),
) -> Any:
    """Write coefficients using the codec's selected register packing function."""
    num_real, count = layout
    codec = interval_codec(interval_representation)
    pack = codec.coefficient_pack(dtype, prepare_matmul)
    if prepare_matmul and codec.packed_prepared:
        return _packed_coefficient_writer(dtype, layout, batch, prepare_matmul, addressing, pack, contiguous)
    interval = dtype_to_vec2_map[dtype]
    wr = array_writer(num_real, dtype, batch, contiguous=contiguous)
    wa = array_writer(count, dtype, batch, stride=2, contiguous=contiguous)
    wb = array_writer(count, dtype, batch, stride=2, offset=1, contiguous=contiguous)
    real_t = wp.types.vector(length=num_real, dtype=dtype)
    top_t = wp.types.vector(length=2 * count, dtype=dtype)
    arr = wp.array2d(dtype=dtype)

    @wp.func
    def write(r: arr, al: arr, au: arr, real: real_t, top: top_t, tid: wp.int32):
        wr(r, real, tid)
        for k in range(wp.static(count)):
            value = pack(interval(top[2 * k], top[2 * k + 1]))
            top[2 * k] = value[0]
            top[2 * k + 1] = value[1]
        wa(al, top, tid)
        wb(au, top, tid)
    return write


def interval_writer(
    dtype: Any,
    batch: int,
    *,
    interval_representation: str | type,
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
    interval_representation: str | type,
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
        write_one(upper, one_t(value[1]), tid)

    return write
