"""Direction-specific I/O for coefficient-major buffers and local vectors."""

from functools import cache
from typing import Any

import warp as wp

from ...protocols import as_warp_dtype


@cache
def _contiguous_2d_load(dtype: type) -> Any:
    @wp.func_native("return a.data[index];")
    def load(a: wp.array2d(dtype=dtype), index: wp.int64) -> dtype: ...

    return load


@cache
def _contiguous_2d_store(dtype: type) -> Any:
    @wp.func_native("a.data[index] = value;")
    def store(a: wp.array2d(dtype=dtype), index: wp.int64, value: dtype): ...

    return store


def array_reader(
    io_len: int,
    dtype: type,
    batch: int,
    *,
    stride: int = 1,
    offset: int = 0,
    contiguous: bool = False,
) -> Any:
    """Read [coefficients, columns] into a local vector with the given stride.

    An outer FFI vmap stacks launches on the coefficient axis. Packed buffers
    use compile-time coefficient offsets from the 64-bit query base. Raw Warp
    arrays can be strided.
    """
    return _array_reader(
        int(io_len), as_warp_dtype(dtype), int(batch), int(stride), int(offset), bool(contiguous)
    )


@cache
def _array_reader(io_len, dtype, batch, stride, offset, contiguous):
    load = _contiguous_2d_load(dtype) if contiguous else None

    @wp.func
    def read(input: wp.array2d(dtype=dtype), local_buffer: Any, tid: wp.int32) -> Any:
        vmap_batch = tid / wp.int32(wp.static(batch))
        feature_idx = tid % wp.int32(wp.static(batch))
        for i in range(wp.static(io_len)):
            buffer_index = wp.static(i * stride + offset)
            if wp.static(contiguous):
                index = (
                    wp.int64(vmap_batch) * wp.int64(wp.static(io_len * batch))
                    + wp.int64(feature_idx)
                    + wp.int64(wp.static(i * batch))
                )
                local_buffer[buffer_index] = load(input, index)
            else:
                row = vmap_batch * wp.int32(wp.static(io_len)) + wp.int32(wp.static(i))
                local_buffer[buffer_index] = input[row, feature_idx]
        return local_buffer

    return read


def array_writer(
    io_len: int,
    dtype: type,
    batch: int,
    *,
    stride: int = 1,
    offset: int = 0,
    contiguous: bool = False,
) -> Any:
    """Write a possibly interleaved local vector to [coefficients, columns]."""
    return _array_writer(
        int(io_len), as_warp_dtype(dtype), int(batch), int(stride), int(offset), bool(contiguous)
    )


@cache
def _array_writer(io_len, dtype, batch, stride, offset, contiguous):
    store = _contiguous_2d_store(dtype) if contiguous else None

    @wp.func
    def write(output: wp.array2d(dtype=dtype), local_buffer: Any, tid: wp.int32) -> None:
        vmap_batch = tid / wp.int32(wp.static(batch))
        feature_idx = tid % wp.int32(wp.static(batch))
        for i in range(wp.static(io_len)):
            buffer_index = wp.static(i * stride + offset)
            if wp.static(contiguous):
                index = (
                    wp.int64(vmap_batch) * wp.int64(wp.static(io_len * batch))
                    + wp.int64(feature_idx)
                    + wp.int64(wp.static(i * batch))
                )
                store(output, index, local_buffer[buffer_index])
            else:
                row = vmap_batch * wp.int32(wp.static(io_len)) + wp.int32(wp.static(i))
                output[row, feature_idx] = local_buffer[buffer_index]

    return write
