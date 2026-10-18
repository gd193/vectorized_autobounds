"""Device copies of the XLA GPU arithmetic behind native JAX fixed coefficients.

JAX providers store native forward/JVP values. Warp reproduces them only if it
issues the same instructions as XLA's GPU code generator, read from its PTX:

* no contraction of a*b + c*d into an FMA (NVRTC contracts by default);
* float32 division as div.full.f32 (``__fdividef``), not IEEE div.rn;
* float32 tanh as XLA's rational approximation (Eigen's fast tanh): clamp to
  +/- 7.99881172, return x for |x| < 4e-4, an odd degree-13 numerator over an
  even degree-6 denominator in fma.rn, then div.full.f32;
* exp, float64 tanh and float64 division match Warp's builtins bit for bit.

These are XLA implementation details, not documented contracts. The shared
fixed-coefficient test compares Warp with native JAX and reports any drift.
The host branches use the same formulas without claiming bitwise agreement.
"""

from functools import cache

import warp as wp


@cache
def native_jax(dtype: type) -> tuple:
    """(mul, add, div, tanh) device functions matching XLA GPU rounding."""
    if dtype not in (wp.float32, wp.float64):
        raise ValueError("Native JAX arithmetic requires float32/float64")
    if dtype == wp.float32:

        @wp.func_native("""
            #ifdef __CUDA_ARCH__
            return __fmul_rn(a, b);
            #else
            return a * b;
            #endif
            """)
        def mul(a: wp.float32, b: wp.float32) -> wp.float32: ...

        @wp.func_native("""
            #ifdef __CUDA_ARCH__
            return __fadd_rn(a, b);
            #else
            return a + b;
            #endif
            """)
        def add(a: wp.float32, b: wp.float32) -> wp.float32: ...

        @wp.func_native("""
            #ifdef __CUDA_ARCH__
            return __fdividef(a, b);
            #else
            return a / b;
            #endif
            """)
        def div(a: wp.float32, b: wp.float32) -> wp.float32: ...

        @wp.func_native("""
            #ifdef __CUDA_ARCH__
            #define NJ_FMA(a, b, c) __fmaf_rn(a, b, c)
            #define NJ_MUL(a, b) __fmul_rn(a, b)
            #define NJ_DIV(a, b) __fdividef(a, b)
            #else
            #define NJ_FMA(a, b, c) fmaf(a, b, c)
            #define NJ_MUL(a, b) ((a) * (b))
            #define NJ_DIV(a, b) ((a) / (b))
            #endif
            const float bound = __int_as_float(0x40FFF644);
            float v = x >= bound ? bound : x;
            v = v <= -bound ? -bound : v;
            float x2 = NJ_MUL(v, v);
            float p = NJ_FMA(x2, __int_as_float(0xA59F25C0), __int_as_float(0x2A61337E));
            p = NJ_FMA(x2, p, __int_as_float(0xAEBD37FF));
            p = NJ_FMA(x2, p, __int_as_float(0x335C0041));
            p = NJ_FMA(x2, p, __int_as_float(0x3779434A));
            p = NJ_FMA(x2, p, __int_as_float(0x3A270DED));
            p = NJ_FMA(x2, p, __int_as_float(0x3BA059DC));
            float num = NJ_MUL(v, p);
            float q = NJ_FMA(x2, __int_as_float(0x35A0D3D8), __int_as_float(0x38F895D6));
            q = NJ_FMA(x2, q, __int_as_float(0x3B14AA05));
            q = NJ_FMA(x2, q, __int_as_float(0x3BA059DD));
            float r = NJ_DIV(num, q);
            #undef NJ_FMA
            #undef NJ_MUL
            #undef NJ_DIV
            return fabsf(x) < __int_as_float(0x39D1B717) ? v : r;
            """)
        def tanh(x: wp.float32) -> wp.float32: ...

        return mul, add, div, tanh

    @wp.func_native("""
        #ifdef __CUDA_ARCH__
        return __dmul_rn(a, b);
        #else
        return a * b;
        #endif
        """)
    def mul64(a: wp.float64, b: wp.float64) -> wp.float64: ...

    @wp.func_native("""
        #ifdef __CUDA_ARCH__
        return __dadd_rn(a, b);
        #else
        return a + b;
        #endif
        """)
    def add64(a: wp.float64, b: wp.float64) -> wp.float64: ...

    @wp.func
    def div64(a: wp.float64, b: wp.float64) -> wp.float64:
        return a / b

    @wp.func
    def tanh64(x: wp.float64) -> wp.float64:
        return wp.tanh(x)

    return mul64, add64, div64, tanh64
