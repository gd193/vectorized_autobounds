"""Register-local enclosure readers and writers over [coefficients, columns] buffers."""

from functools import cache

import warp as wp

from ..types import dtype_to_vec2_map
from .coefficients import create_mixed_coeff_io, create_real_coeff_io
from .intervals import interval_codec


@cache
def coefficient_reader(
    dtype,
    stored: tuple[int, int],
    target: tuple[int, int],
    batch: int,
    *,
    interval_representation="endpoints",
    contiguous=False,
    volatile=False,
):
    """read(r, al, au, tid) -> (fixed, top endpoints) in the target layout.

    Stored intervals must fill the target top block exactly, or be absent:
    then missing coefficients are zero and fixed ones past the split become
    point intervals.
    """
    num_real, num_intv = stored
    fixed, count = target
    if num_intv and (num_real, num_intv) != target:
        raise ValueError("Stored intervals must occupy exactly the target top block")
    if not 0 < num_real <= fixed + count:
        raise ValueError("Stored fixed coefficients must be nonempty and fit the target layout")
    codec = interval_codec(interval_representation)
    converted = codec.requires_conversion
    _, unpack = codec.device_functions(dtype)
    interval = dtype_to_vec2_map[dtype]
    real_t = wp.types.vector(length=fixed, dtype=dtype)
    top_t = wp.types.vector(length=2 * count, dtype=dtype)
    stored_t = wp.types.vector(length=num_real, dtype=dtype)
    options = {"contiguous": contiguous, "volatile": volatile}
    rr = create_real_coeff_io(2, num_real, dtype, (batch,), **options).reader
    if num_intv:
        io = create_mixed_coeff_io(2, num_real, num_intv, dtype, (batch,), **options)
        ra, rb = io.read_intv_l, io.read_intv_u
    else:
        ra = rb = None
    arr = wp.array2d(dtype=dtype)

    @wp.func
    def read(r: arr, al: arr, au: arr, tid: wp.int32):
        top = top_t()
        if wp.static(num_intv > 0):
            top = rb(au, ra(al, top, tid), tid)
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


@cache
def region_reader(
    dtype,
    dim: int,
    batch: int,
    *,
    interval_representation="endpoints",
    contiguous=False,
    volatile=False,
):
    """read(zl, zu, tid) -> (lo, hi) endpoint vectors of one query region."""
    codec = interval_codec(interval_representation)
    converted = codec.requires_conversion
    _, unpack = codec.device_functions(dtype)
    interval = dtype_to_vec2_map[dtype]
    io = create_real_coeff_io(2, dim, dtype, (batch,), contiguous=contiguous, volatile=volatile)
    rz, z_t = io.reader, io.vec_t
    arr = wp.array2d(dtype=dtype)

    @wp.func
    def read(zl: arr, zu: arr, tid: wp.int32):
        lo, hi = rz(zl, z_t(), tid), rz(zu, z_t(), tid)
        if wp.static(converted):
            for i in range(wp.static(dim)):
                value = unpack(interval(lo[i], hi[i]))
                lo[i] = value[0]
                hi[i] = value[1]
        return lo, hi

    return read


@cache
def coefficient_writer(
    dtype,
    layout: tuple[int, int],
    batch: int,
    *,
    interval_representation="endpoints",
    contiguous=False,
    prepared_matmul: tuple[float, float] | None = None,
):
    """write(r, al, au, real, top, tid) through the storage codec.

    prepared_matmul=(alpha, beta) stores Q=alpha*abs(midpoint)+beta*radius as
    the upper buffer: a prepared matmul operand, NOT an interval coefficient.
    """
    num_real, count = layout
    codec = interval_codec(interval_representation)
    converted = codec.requires_conversion
    pack, _ = codec.device_functions(dtype)
    interval = dtype_to_vec2_map[dtype]
    alpha, beta = prepared_matmul or (0.0, 1.0)
    io = create_mixed_coeff_io(2, num_real, count, dtype, (batch,), contiguous=contiguous)
    wr, wa, wb = io.write_real, io.write_intv_l, io.write_intv_u
    real_t, top_t = io.real_t, io.intv_t
    arr = wp.array2d(dtype=dtype)

    @wp.func
    def write(r: arr, al: arr, au: arr, real: real_t, top: top_t, tid: wp.int32):
        wr(r, real, tid)
        if wp.static(converted):
            for k in range(wp.static(count)):
                value = pack(interval(top[2 * k], top[2 * k + 1]))
                top[2 * k] = value[0]
                top[2 * k + 1] = value[1]
                if wp.static(prepared_matmul is not None):
                    top[2 * k + 1] = (
                        dtype(wp.static(alpha)) * wp.abs(value[0])
                        + dtype(wp.static(beta)) * value[1]
                    )
        wa(al, top, tid)
        wb(au, top, tid)

    return write


@cache
def interval_writer(dtype, batch: int, *, interval_representation="endpoints", contiguous=False):
    """write(lower, upper, value, tid): one interval per column through the codec."""
    codec = interval_codec(interval_representation)
    converted = codec.requires_conversion
    pack, _ = codec.device_functions(dtype)
    interval = dtype_to_vec2_map[dtype]
    io = create_real_coeff_io(2, 1, dtype, (batch,), contiguous=contiguous)
    write_one, one_t = io.writer, io.vec_t
    arr = wp.array2d(dtype=dtype)

    @wp.func
    def write(lower: arr, upper: arr, value: interval, tid: wp.int32):
        if wp.static(converted):
            value = pack(value)
        write_one(lower, one_t(value[0]), tid)
        write_one(upper, one_t(value[1]), tid)

    return write
