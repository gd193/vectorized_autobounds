"""Device copies of the XLA GPU arithmetic behind native JAX fixed coefficients.

JAX providers store native forward/JVP values. Warp reproduces them only if it
issues the same instructions as XLA's GPU code generator, read from its PTX:

* no contraction of a*b + c*d into an FMA (NVRTC contracts by default);
* float32 division as div.full.f32 (``__fdividef``), not IEEE div.rn;
* float32 tanh as XLA's rational approximation (Eigen's fast tanh): clamp to
  +/- 7.99881172, return x for |x| < 4e-4, an odd degree-13 numerator over an
  even degree-6 denominator in fma.rn, then div.full.f32;
* exp, float64 tanh and float64 division match Warp's builtins bit for bit;
* float32 sqrt as sqrt.approx.f32; float32 cbrt as XLA's own expansion
  (lg2.approx/ex2.approx.ftz seed, one Newton-like fma correction); rsqrt,
  pow and float64 sqrt/cbrt as CUDA's libdevice functions.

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


_CBRT32 = """
    #ifdef __CUDA_ARCH__
    float s = fabsf(x), l, r;
    asm("lg2.approx.f32 %0, %1;" : "=f"(l) : "f"(s));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(__fmul_rn(l, __int_as_float(0xBF2AAAAB))));
    float y = __fmul_rn(s, r);
    float e = __fmaf_rn(y, __fmul_rn(r, -y), 1.0f);
    float v = __fmaf_rn(y, __fmul_rn(e, __int_as_float(0x3EAAAAAB)), y);
    v = x < 0.0f ? -v : v;
    float d = __fadd_rn(x, x);
    return d == x ? d : v;
    #else
    return cbrtf(x);
    #endif
    """


@cache
def native_roots(dtype: type) -> tuple:
    """(sqrt, rsqrt, cbrt, pow) device functions matching XLA GPU rounding.

    XLA's float32 cbrt approximates x**(-2/3) with lg2/ex2.approx, takes
    y = |x|*r and corrects y + y*(1 - y*r*y)/3 in fma, restoring the sign and
    returning x + x for zeros and infinities.
    """
    if dtype not in (wp.float32, wp.float64):
        raise ValueError("Native JAX arithmetic requires float32/float64")
    if dtype == wp.float32:

        @wp.func_native("""
            #ifdef __CUDA_ARCH__
            float r;
            asm("sqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
            return r;
            #else
            return sqrtf(x);
            #endif
            """)
        def sqrt(x: wp.float32) -> wp.float32: ...

        @wp.func_native("""
            #ifdef __CUDA_ARCH__
            return rsqrtf(x);
            #else
            return 1.0f / sqrtf(x);
            #endif
            """)
        def rsqrt(x: wp.float32) -> wp.float32: ...

        @wp.func_native(_CBRT32)
        def cbrt(x: wp.float32) -> wp.float32: ...

        @wp.func_native("return powf(x, y);")
        def power(x: wp.float32, y: wp.float32) -> wp.float32: ...

        return sqrt, rsqrt, cbrt, power

    @wp.func_native("return sqrt(x);")
    def sqrt64(x: wp.float64) -> wp.float64: ...

    @wp.func_native("""
        #ifdef __CUDA_ARCH__
        return rsqrt(x);
        #else
        return 1.0 / sqrt(x);
        #endif
        """)
    def rsqrt64(x: wp.float64) -> wp.float64: ...

    @wp.func_native("return cbrt(x);")
    def cbrt64(x: wp.float64) -> wp.float64: ...

    @wp.func_native("return pow(x, y);")
    def power64(x: wp.float64, y: wp.float64) -> wp.float64: ...

    return sqrt64, rsqrt64, cbrt64, power64
