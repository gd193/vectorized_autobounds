import warp as wp
from jnp_bounds.warp_kernels.utils.types import *
from typing import Callable, Any, TypeAlias, Tuple


class Array1dReaderWriter:
    def __init__(self, io_len: int, buffer_shape: tuple[int], dtype: wp_dtype, print_debug: bool = False):
        self.io_len = io_len
        self.buffer_shape = buffer_shape
        self.dtype = dtype
        self.print_debug = print_debug
        if self.print_debug:
            print(f"Initialized Array1dReaderWriter with io_len {io_len}, buffer_shape {buffer_shape}, dtype {dtype}, print_debug {print_debug}")


    def strided_input_reader(self, input_stride: int, input_start_index: int, buffer_stride: int, buffer_offset: int) -> Callable:
        """
        Creates a Warp function that reads data from a strided input array into a local buffer.
        Args:
            input_stride (int): The stride to use when reading from the input array.
            input_start_index (int): The starting index in the input array.
            buffer_stride (int): The stride to use when writing to the local buffer.
            buffer_offset (int): The offset to apply when writing to the local buffer.
        Returns:
            Callable: A Warp function that performs the strided read operation.
        """
        LENGTH = self.io_len
        DEBUG = self.print_debug

        @wp.func
        def read_fn(input: wp.array1d(dtype=self.dtype),
                    local_buffer: wp.fixedarray(dtype=self.dtype, shape=self.buffer_shape),
                    tid: wp.int32) -> wp.fixedarray(dtype=self.dtype, shape=self.buffer_shape): # pyright: ignore[reportInvalidTypeForm]
            for i_ker in range(0, wp.static(LENGTH)):
                input_index = wp.static((i_ker + input_start_index) * input_stride) + tid
                buffer_index = wp.static((i_ker * buffer_stride) + buffer_offset)
                local_buffer[buffer_index] = input[input_index]
                if wp.static(DEBUG):
                    wp.printf("Copying index (%d, %d), input_val %f to buffer index %d, bufffer value %f\n", wp.static(i_ker), tid, input[input_index], buffer_index, local_buffer[buffer_index])
            return local_buffer
        return read_fn


    def strided_output_writer(self, output_stride: int, buffer_stride: int, buffer_offset: int) -> Callable:
        """
        Creates a Warp function that writes data from a local buffer to a strided output array.
        Args:
            output_stride (int): The stride to use when writing to the output array.
            buffer_stride (int): The stride to use when reading from the local buffer.
            buffer_offset (int): The offset to apply when reading from the local buffer.
        Returns:
            Callable: A Warp function that performs the strided write operation.
        """
        LENGTH = self.io_len
        DEBUG = self.print_debug

        @wp.func
        def write_fn(output: wp.array1d(dtype=self.dtype),
                     local_buffer: wp.fixedarray(dtype=self.dtype, shape=self.buffer_shape),
                     tid: wp.int32) -> None:
            for i in range(wp.static(LENGTH)):
                output[wp.static(i * output_stride) + tid] = local_buffer[wp.static(i * buffer_stride + buffer_offset)]
                if wp.static(DEBUG):
                    wp.printf("Writing index (%d, %d), output_val %f from buffer index %d\n", wp.static(i), tid, local_buffer[wp.static(i * buffer_stride) + buffer_offset], wp.static(i * buffer_stride + buffer_offset))
        return write_fn


    def output_writer(self) -> Callable:
        """
        Creates a Warp function that writes a single local variable to an output array.
        Returns:
            Callable: A Warp function that performs the write operation.
        """
        DEBUG = self.print_debug
        
        @wp.func
        def write_fn(output: wp.array1d(dtype=self.dtype), local_variable: self.dtype, tid: wp.int32) -> None:
            output[tid] = local_variable
            if wp.static(DEBUG):
                wp.printf("Writing output index %d, output_val %f\n", tid, local_variable)
        return write_fn
    

class ArrayAccessor:
    def __init__(self, ndim: int, io_len: int, local_buffer_shape: Tuple[int, ...], dtype: wp_dtype, print_debug: bool = False):
        self.io_len = io_len
        self.dtype = dtype
        self.ndim = ndim
        self.local_buffer_shape = local_buffer_shape
        self.print_debug = print_debug
        if self.print_debug:
            print(f"Initialized ArrayAccessor with ndim {ndim}, io_len {io_len}, local_buffer_shape {local_buffer_shape}, dtype {dtype}, print_debug {print_debug}")

    def reader(self, input_stride: int, input_start_index: int, buffer_stride: int, buffer_offset: int) -> Callable:
        """
        Creates a Warp function that reads data from a strided input array into a local buffer.
        """
        DEBUG = self.print_debug
        LENGTH = self.io_len
        NDIM = self.ndim

        if NDIM == 1:
            @wp.func
            def read_fn(input: wp.array1d(dtype=self.dtype),
                        local_buffer: wp.fixedarray(dtype=self.dtype, shape=self.local_buffer_shape),
                        tid: wp.int32) -> wp.fixedarray(dtype=self.dtype, shape=self.local_buffer_shape): # pyright: ignore[reportInvalidTypeForm]
                for i_ker in range(0, wp.static(LENGTH)):
                    input_index = wp.static((i_ker + input_start_index) * input_stride) + tid
                    buffer_index = wp.static((i_ker * buffer_stride) + buffer_offset)
                    local_buffer[buffer_index] = input[input_index]
                    if wp.static(DEBUG):
                        wp.printf("Copying index (%d, %d), input_val %f to buffer index %d, bufffer value %f\n", wp.static(i_ker), tid, input[input_index], buffer_index, local_buffer[buffer_index])
                return local_buffer
            return read_fn
        elif NDIM == 2:
            @wp.func
            def read_fn(input: wp.array2d(dtype=self.dtype),
                        local_buffer: wp.fixedarray(dtype=self.dtype, shape=self.local_buffer_shape),
                        tid: wp.int32) -> wp.fixedarray(dtype=self.dtype, shape=self.local_buffer_shape): # pyright: ignore[reportInvalidTypeForm]
                for i_ker in range(0, wp.static(LENGTH)):
                    input_index = wp.static((i_ker + input_start_index) * input_stride)
                    buffer_index = wp.static((i_ker * buffer_stride) + buffer_offset)
                    local_buffer[buffer_index] = input[input_index, tid]
                    if wp.static(DEBUG):
                        wp.printf("Copying index (%d, %d), input_val %f to buffer index %d, bufffer value %f\n", wp.static(i_ker), tid, input[input_index, tid], buffer_index, local_buffer[buffer_index])
                return local_buffer
            return read_fn
        else:
            raise ValueError(f"Unsupported number of dimensions: {NDIM}. Supported dimensions are 1 and 2.")
            

    def writer(self, output_stride: int, output_start_index: int, buffer_stride: int, buffer_offset: int) -> Callable:
        """
        Creates a Warp function that writes data from a local buffer to a strided output array.
        """
        DEBUG = self.print_debug
        LENGTH = self.io_len
        NDIM = self.ndim

        if NDIM == 1:
            @wp.func
            def write_fn(output: wp.array1d(dtype=self.dtype),
                            local_buffer: wp.fixedarray(dtype=self.dtype, shape=self.local_buffer_shape),
                            tid: wp.int32) -> None:
                for i in range(wp.static(LENGTH)):
                    output_index = wp.static((i + output_start_index) * output_stride) + tid
                    buffer_index = wp.static(i * buffer_stride + buffer_offset)
                    output[output_index] = local_buffer[buffer_index]
                    if wp.static(DEBUG):
                        wp.printf("Writing index (%d, %d), output_val %f from buffer index %d\n", wp.static(i), tid, local_buffer[buffer_index], buffer_index)
            return write_fn
        elif NDIM == 2:
            @wp.func
            def write_fn(output: wp.array2d(dtype=self.dtype),
                            local_buffer: wp.fixedarray(dtype=self.dtype, shape=self.local_buffer_shape),
                            tid: wp.int32) -> None:
                for i in range(wp.static(LENGTH)):
                    output_index = wp.static((i + output_start_index) * output_stride)
                    buffer_index = wp.static(i * buffer_stride + buffer_offset)
                    output[output_index, tid] = local_buffer[buffer_index]
                    if wp.static(DEBUG):
                        wp.printf("Writing index (%d, %d), output_val %f from buffer index %d\n", wp.static(i), tid, local_buffer[buffer_index], buffer_index)
            return write_fn
        else:
            raise ValueError(f"Unsupported number of dimensions: {NDIM}. Supported dimensions are 1 and 2.")