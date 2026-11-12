from collections.abc import Callable
from functools import cache
from typing import Any

import warp as wp

from jnp_bounds.warp_kernels.common.types import wp_dtype


@cache
def _contiguous_2d_io(dtype):
    """Unchecked scalar I/O for the contiguous buffers required by JAX FFI.

    Compile-time coefficient strides let CUDA use base+constant addressing
    instead of retaining one 64-bit address per coefficient through the math.
    Factor the 64-bit query base separately from the constant coefficient offset.
    """

    @wp.func_native("return a.data[index];")
    def load(a: wp.array2d(dtype=dtype), index: wp.int64) -> dtype: ...

    @wp.func_native("a.data[index] = value;")
    def store(a: wp.array2d(dtype=dtype), index: wp.int64, value: dtype): ...

    return load, store


@cache
def _volatile_2d_load(dtype):
    """Ordered re-read of a 2D element, for inputs needed again on a rare path.

    The compiler may neither reuse an earlier load of the same element nor move
    this across stores, so no input has to stay live in registers for the path.
    """
    ctype, ptx, reg = ("float", "f32", "f") if dtype == wp.float32 else ("double", "f64", "d")

    @wp.func_native(
        f"""
        {ctype}* p = ({ctype}*)((char*)a.data + (long long)row * a.strides[0]
                                + (long long)col * a.strides[1]);
        #ifdef __CUDA_ARCH__
        {ctype} v;
        asm volatile("ld.global.{ptx} %0, [%1];" : "={reg}"(v) : "l"(p) : "memory");
        return v;
        #else
        return *(volatile {ctype}*)p;
        #endif
        """
    )
    def load(a: wp.array2d(dtype=dtype), row: wp.int32, col: wp.int32) -> dtype: ...

    return load


class ArrayAccessor:
    """I/O between coefficient-major 2D arrays and thread-local vectors.

    The JAX adapter flattens query/feature axes: [C,B,H] becomes [C,B*H].
    An outer FFI vmap stacks launches along the coefficient axis, so each
    thread decomposes its ID into a launch index and a flattened column.
    Storage and register buffers share one dtype.
    """

    def __init__(
        self,
        io_len: int,
        dtype: wp_dtype,
        batch: int,
        *,
        contiguous: bool = False,
        volatile: bool = False,
    ):
        if volatile and dtype not in (wp.float32, wp.float64):
            raise ValueError("Volatile coefficient reads require float buffers")
        self.contiguous = contiguous
        self.volatile = volatile
        self.io_len = io_len
        self.dtype = dtype
        self.batch = batch

    def reader(self, buffer_stride: int, buffer_offset: int) -> Callable:
        LENGTH = self.io_len
        FEATURES = self.batch
        CONTIGUOUS = self.contiguous
        VOLATILE = self.volatile
        load, _ = _contiguous_2d_io(self.dtype)
        reload = _volatile_2d_load(self.dtype) if VOLATILE else None

        @wp.func
        def read_fn(input: wp.array2d(dtype=self.dtype), local_buffer: Any, tid: wp.int32) -> Any:
            vmap_batch = tid / wp.int32(wp.static(FEATURES))
            feature_idx = tid % wp.int32(wp.static(FEATURES))
            row_offset = vmap_batch * wp.int32(wp.static(LENGTH))
            for i in range(wp.static(LENGTH)):
                coeff_idx = wp.int32(wp.static(i))
                buffer_index = wp.static(i * buffer_stride + buffer_offset)
                if wp.static(VOLATILE):
                    local_buffer[buffer_index] = reload(input, row_offset + coeff_idx, feature_idx)
                elif wp.static(CONTIGUOUS):
                    index = (
                        wp.int64(vmap_batch) * wp.int64(wp.static(LENGTH * FEATURES))
                        + wp.int64(feature_idx)
                        + wp.int64(wp.static(i * FEATURES))
                    )
                    local_buffer[buffer_index] = load(input, index)
                else:
                    local_buffer[buffer_index] = input[row_offset + coeff_idx, feature_idx]
            return local_buffer

        return read_fn

    def writer(self, buffer_stride: int, buffer_offset: int) -> Callable:
        LENGTH = self.io_len
        FEATURES = self.batch
        CONTIGUOUS = self.contiguous
        _, store = _contiguous_2d_io(self.dtype)

        @wp.func
        def write_fn(
            output: wp.array2d(dtype=self.dtype), local_buffer: Any, tid: wp.int32
        ) -> None:
            vmap_batch = tid / wp.int32(wp.static(FEATURES))
            feature_idx = tid % wp.int32(wp.static(FEATURES))
            row_offset = vmap_batch * wp.int32(wp.static(LENGTH))
            for i in range(wp.static(LENGTH)):
                coeff_idx = wp.int32(wp.static(i))
                buffer_index = wp.static(i * buffer_stride + buffer_offset)
                if wp.static(CONTIGUOUS):
                    index = (
                        wp.int64(vmap_batch) * wp.int64(wp.static(LENGTH * FEATURES))
                        + wp.int64(feature_idx)
                        + wp.int64(wp.static(i * FEATURES))
                    )
                    store(output, index, local_buffer[buffer_index])
                else:
                    output[row_offset + coeff_idx, feature_idx] = local_buffer[buffer_index]

        return write_fn
