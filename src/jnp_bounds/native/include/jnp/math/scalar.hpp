#pragma once

#include "jnp/core/config.hpp"
#include "jnp/core/traits.hpp"
#include "jnp/core/types.hpp"

namespace jnp::math {

#if defined(__CUDA_ARCH__)
#define JNP_SCALAR_MATH_FN(name) ::name
#else
#define JNP_SCALAR_MATH_FN(name) __builtin_##name
#endif

#define JNP_DEFINE_SCALAR_UNARY(name)                                                              \
    template <Scalar T> JNP_HD JNP_FORCEINLINE T name(T x) {                                       \
        if constexpr (same_as<T, float>) {                                                         \
            return JNP_SCALAR_MATH_FN(name##f)(x);                                                 \
        } else {                                                                                   \
            return JNP_SCALAR_MATH_FN(name)(x);                                                    \
        }                                                                                          \
    }

#define JNP_DEFINE_SCALAR_BINARY(name)                                                             \
    template <Scalar T> JNP_HD JNP_FORCEINLINE T name(T x, T y) {                                  \
        if constexpr (same_as<T, float>) {                                                         \
            return JNP_SCALAR_MATH_FN(name##f)(x, y);                                              \
        } else {                                                                                   \
            return JNP_SCALAR_MATH_FN(name)(x, y);                                                 \
        }                                                                                          \
    }

JNP_DEFINE_SCALAR_UNARY(fabs)
JNP_DEFINE_SCALAR_BINARY(fmin)
JNP_DEFINE_SCALAR_BINARY(fmax)
JNP_DEFINE_SCALAR_BINARY(copysign)
JNP_DEFINE_SCALAR_UNARY(sqrt)
JNP_DEFINE_SCALAR_UNARY(exp)
JNP_DEFINE_SCALAR_UNARY(exp2)
JNP_DEFINE_SCALAR_UNARY(expm1)
JNP_DEFINE_SCALAR_UNARY(log)
JNP_DEFINE_SCALAR_UNARY(log1p)
JNP_DEFINE_SCALAR_UNARY(sin)
JNP_DEFINE_SCALAR_UNARY(cos)
JNP_DEFINE_SCALAR_UNARY(atan)
JNP_DEFINE_SCALAR_BINARY(atan2)
JNP_DEFINE_SCALAR_UNARY(tanh)
JNP_DEFINE_SCALAR_UNARY(cbrt)
JNP_DEFINE_SCALAR_UNARY(round)
JNP_DEFINE_SCALAR_UNARY(floor)
JNP_DEFINE_SCALAR_UNARY(erf)
JNP_DEFINE_SCALAR_UNARY(erfc)

template <Scalar T> JNP_HD JNP_FORCEINLINE T clamp(T x, T lo, T hi) {
    return math::fmin(math::fmax(x, lo), hi);
}

template <Scalar T> JNP_HD JNP_FORCEINLINE T sign(T x) {
    return x < T(0) ? T(-1) : (x > T(0) ? T(1) : T(0));
}

template <Scalar T> JNP_HD JNP_FORCEINLINE T fma(T a, T b, T c) {
    if constexpr (same_as<T, float>) {
        return JNP_SCALAR_MATH_FN(fmaf)(a, b, c);
    } else {
        return JNP_SCALAR_MATH_FN(fma)(a, b, c);
    }
}

template <Scalar T> JNP_HD JNP_FORCEINLINE bool isnan(T x) { return x != x; }

template <Scalar T> JNP_HD JNP_FORCEINLINE bool isinf(T x) { return math::fabs(x) == pos_inf<T>(); }

template <Scalar T> JNP_HD JNP_FORCEINLINE bool isfinite(T x) {
    return math::fabs(x) < pos_inf<T>();
}

template <Scalar T> JNP_HD JNP_FORCEINLINE bool signbit(T x) {
    if constexpr (same_as<T, float>) {
        return (bit_cast<u32>(x) >> 31u) != 0;
    } else {
        return (bit_cast<u64>(x) >> 63u) != 0;
    }
}

template <Scalar T> JNP_HD JNP_FORCEINLINE T fast_div(T a, T b) {
#if defined(__CUDA_ARCH__)
    if constexpr (same_as<T, float>) {
        return __fdividef(a, b);
    }
#endif
    return a / b;
}

// For finite normal denominators with a normal reciprocal. Each
// residual correction squares the relative error of the hardware seed.
template <Scalar T> JNP_HD JNP_FORCEINLINE T fast_reciprocal(T x) {
#if defined(__CUDA_ARCH__)
    if constexpr (same_as<T, double>) {
        double r;
        asm("rcp.approx.ftz.f64 %0, %1;" : "=d"(r) : "d"(x));
        r = fma(r, fma(-x, r, 1.0), r);
        return fma(r, fma(-x, r, 1.0), r);
    }
#endif
    return fast_div(T(1), x);
}

template <bool Upper, Scalar T> JNP_HD JNP_FORCEINLINE T nextafter_outward(T x) {
    const T target = Upper ? pos_inf<T>() : -pos_inf<T>();
    if constexpr (same_as<T, float>) {
        return JNP_SCALAR_MATH_FN(nextafterf)(x, target);
    } else {
        return JNP_SCALAR_MATH_FN(nextafter)(x, target);
    }
}

template <Scalar T> JNP_HD JNP_FORCEINLINE T frexp(T x, int &exponent) {
    if constexpr (same_as<T, float>) {
        return JNP_SCALAR_MATH_FN(frexpf)(x, &exponent);
    } else {
        return JNP_SCALAR_MATH_FN(frexp)(x, &exponent);
    }
}

template <Scalar T> JNP_HD JNP_FORCEINLINE T ldexp(T x, int exponent) {
    if constexpr (same_as<T, float>) {
        return JNP_SCALAR_MATH_FN(ldexpf)(x, exponent);
    } else {
        return JNP_SCALAR_MATH_FN(ldexp)(x, exponent);
    }
}

#undef JNP_DEFINE_SCALAR_BINARY
#undef JNP_DEFINE_SCALAR_UNARY
#undef JNP_SCALAR_MATH_FN

template <Scalar T> JNP_HD JNP_FORCEINLINE T upper_fma(T a, T b, T c) {
#if defined(__CUDA_ARCH__)
    if constexpr (same_as<T, float>) {
        return __fmaf_ru(a, b, c);
    } else {
        return __fma_ru(a, b, c);
    }
#else
    return nextafter_outward<true>(math::fma(a, b, c));
#endif
}

// Coefficients are stored in ascending powers of x.
template <bool ExplicitFma = false, int First = 0, int SkipLast = 0, Scalar T, int N>
JNP_HD JNP_FORCEINLINE T horner(T x, const T (&coeffs)[N]) {
    static_assert(First >= 0 && SkipLast >= 0 && First + SkipLast < N);
    T value = coeffs[N - 1 - SkipLast];
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int i = N - 2 - SkipLast; i >= First; --i) {
        if constexpr (ExplicitFma) {
            value = math::fma(x, value, coeffs[i]);
        } else {
            value = value * x + coeffs[i];
        }
    }
    return value;
}

} // namespace jnp::math
