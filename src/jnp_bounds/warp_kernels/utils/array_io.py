from collections.abc import Callable
from functools import cache
from typing import Any

import warp as wp

from jnp_bounds.warp_kernels.utils.types import *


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


class Array1dReaderWriter:
    """Old reader/writer for specialized 1D cases."""

    def __init__(
        self, io_len: int, buffer_shape: tuple[int], dtype: wp_dtype, print_debug: bool = False
    ):
        self.io_len = io_len
        self.buffer_shape = buffer_shape
        self.dtype = dtype
        self.print_debug = print_debug

    def strided_input_reader(
        self, input_stride: int, input_start_index: int, buffer_stride: int, buffer_offset: int
    ) -> Callable:
        LENGTH = self.io_len
        DEBUG = self.print_debug

        @wp.func
        def read_fn(input: wp.array1d(dtype=self.dtype), local_buffer: Any, tid: wp.int32) -> Any:
            for i_ker in range(wp.static(LENGTH)):
                input_index = wp.static((i_ker + input_start_index) * input_stride) + tid
                buffer_index = wp.static((i_ker * buffer_stride) + buffer_offset)
                local_buffer[buffer_index] = input[input_index]
                if wp.static(DEBUG):
                    wp.printf(
                        "Array1dRead: tid %d, ker %d -> idx %d, val %f -> buff %d\n",
                        tid,
                        i_ker,
                        input_index,
                        float(input[input_index]),
                        buffer_index,
                    )
            return local_buffer

        return read_fn

    def strided_output_writer(
        self, output_stride: int, buffer_stride: int, buffer_offset: int
    ) -> Callable:
        LENGTH = self.io_len
        DEBUG = self.print_debug

        @wp.func
        def write_fn(
            output: wp.array1d(dtype=self.dtype), local_buffer: Any, tid: wp.int32
        ) -> None:
            for i in range(wp.static(LENGTH)):
                buf_index = wp.static(i * buffer_stride + buffer_offset)
                out_index = wp.static(i * output_stride) + tid
                output[out_index] = local_buffer[buf_index]
                if wp.static(DEBUG):
                    wp.printf(
                        "Array1dWrite: tid %d, i %d -> buff %d, val %f -> out %d\n",
                        tid,
                        i,
                        buf_index,
                        float(local_buffer[buf_index]),
                        out_index,
                    )

        return write_fn


class ArrayAccessor:
    """
    Standardized IO for multidimensional Warp arrays using a flat thread ID.
    Supports NDIM=1 (coeffs), NDIM=2 (batch1 + coeffs), NDIM=3 (batch2 + batch1 + coeffs).

    Launch dimensionality is always assumed to be 1D (total batch size).
    Index decomposition for 3D is handled internally using batch_shape.

    Storage / compute precision split (mixed-precision support):
        ``dtype`` is the *storage* dtype — the element type of the JAX FFI
        array. ``compute_dtype`` (default = ``dtype``) is the *register*
        dtype used inside the kernel body. Reader/writer functions emit
        a one-instruction cast (`cvt`) at the storage⟷compute boundary
        when these differ. When they're equal the cast is an identity
        no-op.
    """

    def __init__(
        self,
        ndim: int,
        io_len: int,
        local_buffer_shape: tuple[int, ...],
        dtype: wp_dtype,
        batch_shape: tuple[int, ...] = (),
        print_debug: bool = False,
        compute_dtype: wp_dtype = None,
        contiguous: bool = False,
        volatile: bool = False,
    ):
        if contiguous and ndim != 2:
            raise ValueError("Contiguous coefficient I/O requires ndim=2")
        if volatile and (ndim != 2 or dtype not in (wp.float32, wp.float64)):
            raise ValueError("Volatile coefficient reads require ndim=2 float buffers")
        self.contiguous = contiguous
        self.volatile = volatile
        self.io_len = io_len
        self.dtype = dtype  # storage dtype
        self.compute_dtype = compute_dtype if compute_dtype is not None else dtype
        self.ndim = ndim
        self.local_buffer_shape = local_buffer_shape
        self.batch_shape = batch_shape
        self.print_debug = print_debug

    def reader(
        self, input_stride: int, input_start_index: int, buffer_stride: int, buffer_offset: int
    ) -> Callable:
        LENGTH = self.io_len
        NDIM = self.ndim
        DEBUG = self.print_debug
        B2 = self.batch_shape[1] if len(self.batch_shape) > 1 else 1
        # For NDIM==2 we also need to know the "features" dim (batch_shape[0])
        # so we can decompose `tid` into (vmap_batch, feature). The JAX FFI's
        # ``vmap_method='broadcast_all'`` collapses a vmapped batch axis into
        # the leading array dim, so under vmap the input array has shape
        # ``(vmap_batch * LENGTH, features)`` and the launch ranges over
        # ``vmap_batch * features`` threads. Without this adjustment the
        # 2D reader would only touch the first-batch's rows; verified
        # bug across deg=1/2 compose kernels where every batch element
        # past the first received garbage.
        FEATURES = self.batch_shape[0] if len(self.batch_shape) >= 1 else 1
        is_int = self.dtype in [
            wp.int8,
            wp.uint8,
            wp.int16,
            wp.uint16,
            wp.int32,
            wp.uint32,
            wp.int64,
            wp.uint64,
        ]
        # Storage→compute cast on read. When self.compute_dtype == self.dtype
        # this is an identity cast that the compiler removes.
        COMPUTE_DTYPE = self.compute_dtype

        if NDIM == 1:

            @wp.func
            def read_fn(
                input: wp.array1d(dtype=self.dtype), local_buffer: Any, tid: wp.int32
            ) -> Any:
                for i in range(wp.static(LENGTH)):
                    coeff_idx = wp.int32(wp.static(i + input_start_index))
                    buffer_index = wp.static(i * buffer_stride + buffer_offset)
                    local_buffer[buffer_index] = COMPUTE_DTYPE(input[coeff_idx])
                    if wp.static(DEBUG):
                        if wp.static(is_int):
                            wp.printf(
                                "Read1D: tid %d, coeff %d -> buff %d, val %d\n",
                                tid,
                                coeff_idx,
                                buffer_index,
                                int(local_buffer[buffer_index]),
                            )
                        else:
                            wp.printf(
                                "Read1D: tid %d, coeff %d -> buff %d, val %f\n",
                                tid,
                                coeff_idx,
                                buffer_index,
                                float(local_buffer[buffer_index]),
                            )
                return local_buffer

            return read_fn

        elif NDIM == 2:
            CONTIGUOUS = self.contiguous
            VOLATILE = self.volatile
            load, _ = _contiguous_2d_io(self.dtype)
            reload = _volatile_2d_load(self.dtype) if VOLATILE else None

            @wp.func
            def read_fn(
                input: wp.array2d(dtype=self.dtype), local_buffer: Any, tid: wp.int32
            ) -> Any:
                # tid = vmap_batch * FEATURES + feature_idx under JAX vmap;
                # without vmap, vmap_batch == 0 and tid == feature_idx.
                vmap_batch = tid / wp.int32(wp.static(FEATURES))
                feature_idx = tid % wp.int32(wp.static(FEATURES))
                row_offset = vmap_batch * wp.int32(wp.static(LENGTH))
                for i in range(wp.static(LENGTH)):
                    coeff_idx = wp.int32(wp.static(i * input_stride + input_start_index))
                    buffer_index = wp.static(i * buffer_stride + buffer_offset)
                    if wp.static(VOLATILE):
                        local_buffer[buffer_index] = COMPUTE_DTYPE(
                            reload(input, row_offset + coeff_idx, feature_idx)
                        )
                    elif wp.static(CONTIGUOUS):
                        index = (
                            wp.int64(vmap_batch) * wp.int64(wp.static(LENGTH * FEATURES))
                            + wp.int64(feature_idx)
                            + wp.int64(wp.static((i * input_stride + input_start_index) * FEATURES))
                        )
                        local_buffer[buffer_index] = COMPUTE_DTYPE(load(input, index))
                    else:
                        local_buffer[buffer_index] = COMPUTE_DTYPE(
                            input[row_offset + coeff_idx, feature_idx]
                        )
                    if wp.static(DEBUG):
                        if wp.static(is_int):
                            wp.printf(
                                "Read2D: tid %d, coeff %d -> buff %d, val %d\n",
                                tid,
                                coeff_idx,
                                buffer_index,
                                int(local_buffer[buffer_index]),
                            )
                        else:
                            wp.printf(
                                "Read2D: tid %d, coeff %d -> buff %d, val %f\n",
                                tid,
                                coeff_idx,
                                buffer_index,
                                float(local_buffer[buffer_index]),
                            )
                return local_buffer

            return read_fn

        elif NDIM == 3:

            @wp.func
            def read_fn(
                input: wp.array3d(dtype=self.dtype), local_buffer: Any, tid: wp.int32
            ) -> Any:
                ti = tid // wp.int32(wp.static(B2))
                tj = tid % wp.int32(wp.static(B2))
                for i in range(wp.static(LENGTH)):
                    coeff_idx = wp.int32(wp.static(i + input_start_index))
                    buffer_index = wp.static(i * buffer_stride + buffer_offset)
                    local_buffer[buffer_index] = COMPUTE_DTYPE(input[coeff_idx, ti, tj])
                    if wp.static(DEBUG):
                        if wp.static(is_int):
                            wp.printf(
                                "Read3D: tid %d (%d,%d), coeff %d -> buff %d, val %d\n",
                                tid,
                                ti,
                                tj,
                                coeff_idx,
                                buffer_index,
                                int(local_buffer[buffer_index]),
                            )
                        else:
                            wp.printf(
                                "Read3D: tid %d (%d,%d), coeff %d -> buff %d, val %f\n",
                                tid,
                                ti,
                                tj,
                                coeff_idx,
                                buffer_index,
                                float(local_buffer[buffer_index]),
                            )
                return local_buffer

            return read_fn
        else:
            raise ValueError(f"Unsupported NDIM: {NDIM}")

    def writer(
        self, output_stride: int, output_start_index: int, buffer_stride: int, buffer_offset: int
    ) -> Callable:
        LENGTH = self.io_len
        NDIM = self.ndim
        DEBUG = self.print_debug
        B2 = self.batch_shape[1] if len(self.batch_shape) > 1 else 1
        FEATURES = self.batch_shape[0] if len(self.batch_shape) >= 1 else 1
        is_int = self.dtype in [
            wp.int8,
            wp.uint8,
            wp.int16,
            wp.uint16,
            wp.int32,
            wp.uint32,
            wp.int64,
            wp.uint64,
        ]
        # Compute→storage cast on write (identity when storage == compute).
        STORAGE_DTYPE = self.dtype

        if NDIM == 1:

            @wp.func
            def write_fn(
                output: wp.array1d(dtype=self.dtype), local_buffer: Any, tid: wp.int32
            ) -> None:
                for i in range(wp.static(LENGTH)):
                    coeff_idx = wp.int32(wp.static(i + output_start_index))
                    buffer_index = wp.static(i * buffer_stride + buffer_offset)
                    output[coeff_idx] = STORAGE_DTYPE(local_buffer[buffer_index])
                    if wp.static(DEBUG):
                        if wp.static(is_int):
                            wp.printf(
                                "Write1D: tid %d, coeff %d <- buff %d, val %d\n",
                                tid,
                                coeff_idx,
                                buffer_index,
                                int(local_buffer[buffer_index]),
                            )
                        else:
                            wp.printf(
                                "Write1D: tid %d, coeff %d <- buff %d, val %f\n",
                                tid,
                                coeff_idx,
                                buffer_index,
                                float(local_buffer[buffer_index]),
                            )

            return write_fn

        elif NDIM == 2:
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
                    coeff_idx = wp.int32(wp.static(i * output_stride + output_start_index))
                    buffer_index = wp.static(i * buffer_stride + buffer_offset)
                    if wp.static(CONTIGUOUS):
                        index = (
                            wp.int64(vmap_batch) * wp.int64(wp.static(LENGTH * FEATURES))
                            + wp.int64(feature_idx)
                            + wp.int64(
                                wp.static((i * output_stride + output_start_index) * FEATURES)
                            )
                        )
                        store(output, index, STORAGE_DTYPE(local_buffer[buffer_index]))
                    else:
                        output[row_offset + coeff_idx, feature_idx] = STORAGE_DTYPE(
                            local_buffer[buffer_index]
                        )
                    if wp.static(DEBUG):
                        if wp.static(is_int):
                            wp.printf(
                                "Write2D: tid %d, coeff %d <- buff %d, val %d\n",
                                tid,
                                coeff_idx,
                                buffer_index,
                                int(local_buffer[buffer_index]),
                            )
                        else:
                            wp.printf(
                                "Write2D: tid %d, coeff %d <- buff %d, val %f\n",
                                tid,
                                coeff_idx,
                                buffer_index,
                                float(local_buffer[buffer_index]),
                            )

            return write_fn

        elif NDIM == 3:

            @wp.func
            def write_fn(
                output: wp.array3d(dtype=self.dtype), local_buffer: Any, tid: wp.int32
            ) -> None:
                ti = tid // wp.int32(wp.static(B2))
                tj = tid % wp.int32(wp.static(B2))
                for i in range(wp.static(LENGTH)):
                    coeff_idx = wp.int32(wp.static(i + output_start_index))
                    buffer_index = wp.static(i * buffer_stride + buffer_offset)
                    output[coeff_idx, ti, tj] = STORAGE_DTYPE(local_buffer[buffer_index])
                    if wp.static(DEBUG):
                        if wp.static(is_int):
                            wp.printf(
                                "Write3D: tid %d (%d,%d), coeff %d <- buff %d, val %d\n",
                                tid,
                                ti,
                                tj,
                                coeff_idx,
                                buffer_index,
                                int(local_buffer[buffer_index]),
                            )
                        else:
                            wp.printf(
                                "Write3D: tid %d (%d,%d), coeff %d <- buff %d, val %f\n",
                                tid,
                                ti,
                                tj,
                                coeff_idx,
                                buffer_index,
                                float(local_buffer[buffer_index]),
                            )

            return write_fn
        else:
            raise ValueError(f"Unsupported NDIM: {NDIM}")
