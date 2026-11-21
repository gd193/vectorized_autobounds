"""Direction-specific I/O for coefficient-major buffers and local vectors."""

from functools import cache
from typing import Any

import warp as wp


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


@cache
def _volatile_2d_load(dtype: type, contiguous: bool) -> Any:
    """Order retry loads across stores and prevent reuse of fast-path loads."""
    ctype, ptx, reg = ("float", "f32", "f") if dtype == wp.float32 else ("double", "f64", "d")
    address = (
        "a.data + index"
        if contiguous
        else f"({ctype}*)((char*)a.data + (long long)row * a.strides[0]"
        " + (long long)col * a.strides[1])"
    )
    snippet = f"""
        {ctype}* p = {address};
        #ifdef __CUDA_ARCH__
        {ctype} v;
        asm volatile("ld.global.{ptx} %0, [%1];" : "={reg}"(v) : "l"(p) : "memory");
        return v;
        #else
        return *(volatile {ctype}*)p;
        #endif
        """
    if contiguous:

        @wp.func_native(snippet)
        def load_packed(a: wp.array2d(dtype=dtype), index: wp.int64) -> dtype: ...

        return load_packed

    @wp.func_native(snippet)
    def load_strided(a: wp.array2d(dtype=dtype), row: wp.int32, col: wp.int32) -> dtype: ...

    return load_strided


@cache
def array_reader(
    io_len: int,
    dtype: type,
    batch: int,
    *,
    stride: int = 1,
    offset: int = 0,
    contiguous: bool = False,
    volatile: bool = False,
) -> Any:
    """Read [coefficients, columns] into a local vector with the given stride.

    An outer FFI vmap stacks launches on the coefficient axis. Packed buffers
    use compile-time coefficient offsets from the 64-bit query base. Raw Warp
    arrays can be strided. Volatile loads re-read inputs on a checked retry.
    """
    if volatile and dtype not in (wp.float32, wp.float64):
        raise ValueError("Volatile coefficient reads require float buffers")
    load: Any = None
    if volatile:
        load = _volatile_2d_load(dtype, contiguous)
    elif contiguous:
        load = _contiguous_2d_load(dtype)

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
                if wp.static(volatile):
                    local_buffer[buffer_index] = load(input, row, feature_idx)
                else:
                    local_buffer[buffer_index] = input[row, feature_idx]
        return local_buffer

    return read


@cache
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
