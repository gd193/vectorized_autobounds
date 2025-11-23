from typing import Any, Callable

import warp as wp
from warp.jax_experimental.ffi import jax_kernel

import jax
import jax.numpy as jnp


dtype_to_vec2_map = {
    wp.int8: wp.vec2b,
    wp.uint8: wp.vec2ub,
    wp.int16: wp.vec2s,
    wp.uint16: wp.vec2us,
    wp.int32: wp.vec2i,
    wp.uint32: wp.vec2ui,
    wp.int64: wp.vec2l,
    wp.uint64: wp.vec2ul,
    wp.float16: wp.vec2h,
    wp.float32: wp.vec2f,
    wp.float64: wp.vec2d,
}


dtype_to_vec3_map = {
    wp.int8: wp.vec3b,
    wp.uint8: wp.vec3ub,
    wp.int16: wp.vec3s,
    wp.uint16: wp.vec3us,
    wp.int32: wp.vec3i,
    wp.uint32: wp.vec3ui,
    wp.int64: wp.vec3l,
    wp.uint64: wp.vec3ul,
    wp.float16: wp.vec3h,
    wp.float32: wp.vec3f,
    wp.float64: wp.vec3d,
}



def get_stride(data_shape: tuple[int]):
    stride = 1
    for dim in data_shape:
        stride *= dim
    return stride

class Array1dReaderWriter:
    def __init__(self, buffer_shape: tuple[int], dtype: Any, print_debug: bool = False):
        self.buffer_shape = buffer_shape
        self.dtype = dtype
        self.print_debug = print_debug
        self.length = buffer_shape[0]


    def strided_input_reader(self, input_stride: int, buffer_stride: int, buffer_offset: int) -> Callable:
        @wp.func
        def read_fn(input: wp.array1d(dtype=self.dtype), local_buffer: wp.fixedarray(dtype=self.dtype, shape=self.buffer_shape), tid: wp.int32) -> None:
            for i in range(self.length):
                local_buffer[wp.static(i * buffer_stride + buffer_offset)] = input[wp.static(i * input_stride) + tid]
                if wp.static(self.print_debug):
                    wp.printf("Copying index (%d, %d), input_val %f to buffer index %d\n", wp.static(i), tid, input[wp.static(i*input_stride) + tid], wp.static(i * buffer_stride + buffer_offset))
        return read_fn


    def strided_output_writer(self, output_stride: int, buffer_stride: int, buffer_offset: int) -> Callable:
        @wp.func
        def write_fn(output: wp.array1d(dtype=self.dtype), local_buffer: wp.fixedarray(dtype=self.dtype, shape=self.buffer_shape), tid: wp.int32) -> None:
            for i in range(self.length):
                output[wp.static(i * output_stride) + tid] = local_buffer[wp.static(i * buffer_stride+ buffer_offset)]
                if wp.static(self.print_debug):
                    wp.printf("Writing index (%d, %d), output_val %f from buffer index %d\n", wp.static(i), tid, local_buffer[wp.static(i * buffer_stride) + buffer_offset], wp.static(i * buffer_stride + buffer_offset))
        return write_fn


    def output_writer(self) -> Callable:
        @wp.func
        def write_fn(output: wp.array1d(dtype=self.dtype), local_variable: self.dtype, tid: wp.int32) -> None:
            output[tid] = local_variable
            if wp.static(self.print_debug):
                wp.printf("Writing output index %d, output_val %f\n", tid, local_variable)
        return write_fn