import warp as wp
from jnp_bounds.warp_kernels.utils.types import dtype_to_vec2_map
from typing import Any, Tuple

class IntervalArithmetic:
    """
    Standardized Interval Arithmetic for Warp Kernels.
    Provides register-optimized operations for scalar and interval types.
    """
    def __init__(self, dtype: Any):
        self.dtype = dtype
        self.Interval = dtype_to_vec2_map[dtype]
        self._generate_functions()

    def _generate_functions(self):
        dtype = self.dtype
        Interval = self.Interval

        # --- Addition ---
        @wp.func
        def add_ss(a: dtype, b: dtype) -> dtype:
            return a + b
        
        @wp.func
        def add_si(a: dtype, b: Interval) -> Interval:
            return Interval(a + b[0], a + b[1])
        
        @wp.func
        def add_is(a: Interval, b: dtype) -> Interval:
            return Interval(a[0] + b, a[1] + b)
        
        @wp.func
        def add_ii(a: Interval, b: Interval) -> Interval:
            return Interval(a[0] + b[0], a[1] + b[1])
        
        self.add = add_ss
        self.add_si = add_si
        self.add_is = add_is
        self.add_ii = add_ii

        # --- Subtraction ---
        @wp.func
        def sub_ss(a: dtype, b: dtype) -> dtype:
            return a - b
        
        @wp.func
        def sub_si(a: dtype, b: Interval) -> Interval:
            return Interval(a - b[1], a - b[0])
        
        @wp.func
        def sub_is(a: Interval, b: dtype) -> Interval:
            return Interval(a[0] - b, a[1] - b)
        
        @wp.func
        def sub_ii(a: Interval, b: Interval) -> Interval:
            return Interval(a[0] - b[1], a[1] - b[0])
        
        self.sub = sub_ss
        self.sub_si = sub_si
        self.sub_is = sub_is
        self.sub_ii = sub_ii

        # --- Multiplication ---
        @wp.func
        def mul_ss(a: dtype, b: dtype) -> dtype:
            return a * b
        
        @wp.func
        def mul_si(s: dtype, a: Interval) -> Interval:
            v1, v2 = a[0] * s, a[1] * s
            return Interval(wp.min(v1, v2), wp.max(v1, v2))
        
        @wp.func
        def mul_is(a: Interval, s: dtype) -> Interval:
            v1, v2 = a[0] * s, a[1] * s
            return Interval(wp.min(v1, v2), wp.max(v1, v2))
        
        @wp.func
        def mul_ii(a: Interval, b: Interval) -> Interval:
            v1, v2, v3, v4 = a[0]*b[0], a[0]*b[1], a[1]*b[0], a[1]*b[1]
            return Interval(wp.min(wp.min(v1, v2), wp.min(v3, v4)), wp.max(wp.max(v1, v2), wp.max(v3, v4)))
        
        self.mul = mul_ss
        self.mul_si = mul_si
        self.mul_is = mul_is
        self.mul_ii = mul_ii

        # --- Square ---
        @wp.func
        def square_s(a: dtype) -> dtype:
            return a * a

        @wp.func
        def square_i(a: Interval) -> Interval:
            sq_l, sq_u = a[0]*a[0], a[1]*a[1]
            is_crossing = (a[0] < dtype(0)) and (a[1] > dtype(0))
            return Interval(wp.where(is_crossing, dtype(0), wp.min(sq_l, sq_u)), wp.max(sq_l, sq_u))
        
        self.square = square_s
        self.square_i = square_i

        # --- Power (Discrete exponents) ---
        @wp.func
        def pow_s(base: dtype, exp: wp.int32) -> dtype:
            return wp.pow(base, dtype(exp))

        @wp.func
        def pow_i(base: Interval, exp: wp.int32) -> Interval:
            if exp == wp.int32(0):
                return Interval(dtype(1), dtype(1))
            elif exp == wp.int32(1):
                return base
            elif exp == wp.int32(2):
                return square_i(base)
            
            # General case for even/odd
            if wp.mod(exp, wp.int32(2)) == wp.int32(0):
                p_l, p_u = wp.pow(base[0], dtype(exp)), wp.pow(base[1], dtype(exp))
                is_crossing = (base[0] < dtype(0)) and (base[1] > dtype(0))
                return Interval(wp.where(is_crossing, dtype(0), wp.min(p_l, p_u)), wp.max(p_l, p_u))
            else:
                p_l, p_u = wp.pow(base[0], dtype(exp)), wp.pow(base[1], dtype(exp))
                return Interval(wp.min(p_l, p_u), wp.max(p_l, p_u))
                
        self.pow = pow_s
        self.pow_i = pow_i