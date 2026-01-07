from typing import Any, Callable
import warp as wp
from jnp_bounds.warp_kernels.utils.types import *

class IntervalArithmetic:

    def __init__(self, dtype=wp_dtype):
        self.Interval = dtype_to_vec2_map[dtype]
        self.dtype = dtype
        self._generate_functions()

    def _generate_functions(self):
        @wp.func
        def add(a: self.dtype, b: self.dtype) -> self.dtype:
            return a + b
        @wp.func
        def add(a: self.dtype, b: self.Interval) -> self.Interval:
            return self.Interval(a + b[0], a + b[1])
        @wp.func
        def add(a: self.Interval, b: self.dtype) -> self.Interval:
            return add(b, a)
        @wp.func
        def add(a: self.Interval, b: self.Interval) -> self.Interval:
            return self.Interval(a[0] + b[0], a[1] + b[1])
        self.add = add

        @wp.func
        def multiply(a: self.dtype, b: self.dtype) -> self.dtype:
            return a * b
        @wp.func
        def multiply(a: self.dtype, b: self.Interval) -> self.Interval:
            p1 = a * b[0]
            p2 = a * b[1]
            return self.Interval(wp.min(p1, p2), wp.max(p1, p2))
        @wp.func
        def multiply(a: self.Interval, b: self.dtype) -> self.Interval:
            return multiply(b, a)
        @wp.func
        def multiply(a: self.Interval, b: self.Interval) -> self.Interval:
            p1 = a[0] * b[0]
            p2 = a[0] * b[1]
            p3 = a[1] * b[0]
            p4 = a[1] * b[1]
            return self.Interval(wp.min(wp.min(p1, p2), wp.min(p3, p4)), wp.max(wp.max(p1, p2), wp.max(p3, p4)))
        self.multiply = multiply

        @wp.func
        def pow_fn(base: self.dtype, exponent: wp.int32) -> self.dtype:
                return wp.pow(base, self.dtype(exponent))
        @wp.func
        def pow_fn(base: self.Interval, exponent: wp.int32) -> self.Interval:
            if exponent == wp.int32(0):
                return self.Interval(self.dtype(1), self.dtype(1))
            elif exponent == wp.int32(1):
                return base
            elif wp.mod(exponent, wp.int32(2)) == wp.int32(0):
                pow_lower = wp.pow(base[0], self.dtype(exponent))
                pow_upper = wp.pow(base[1], self.dtype(exponent))
                min_val = wp.where(base[0] < self.dtype(0) and base[1] > self.dtype(0), self.dtype(0), wp.min(pow_lower, pow_upper))
                max_val = wp.max(pow_lower, pow_upper)
                return self.Interval(min_val, max_val)
            else:
                contains_zero = wp.where((base[0] < self.dtype(0)) and (base[1] > self.dtype(0)), self.dtype(1), self.dtype(0))
                pow_lower = wp.pow(base[0], self.dtype(exponent))
                pow_upper = wp.pow(base[1], self.dtype(exponent))
                min_val = wp.min(wp.min(pow_lower, pow_upper), (self.dtype(1) - contains_zero) * pow_lower)
                max_val = wp.max(pow_lower, pow_upper)
                return self.Interval(min_val, max_val)
        self.pow = pow_fn