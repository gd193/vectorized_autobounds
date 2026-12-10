#pragma once

#include "jnp/core/config.hpp"
#include "jnp/core/traits.hpp"
#include "jnp/math/scalar.hpp"

namespace jnp::math {

// The GPU paths mirror the XLA instructions used for native fixed coefficients.
template <Scalar T> struct NativeJax {
    JNP_HD JNP_FORCEINLINE static T mul(T a, T b) {
#if defined(__CUDA_ARCH__)
        if constexpr (same_as<T, float>) {
            return __fmul_rn(a, b);
        } else {
            return __dmul_rn(a, b);
        }
#else
        return a * b;
#endif
    }

    JNP_HD JNP_FORCEINLINE static T add(T a, T b) {
#if defined(__CUDA_ARCH__)
        if constexpr (same_as<T, float>) {
            return __fadd_rn(a, b);
        } else {
            return __dadd_rn(a, b);
        }
#else
        return a + b;
#endif
    }

    JNP_HD JNP_FORCEINLINE static T div(T a, T b) { return fast_div(a, b); }

    JNP_HD JNP_FORCEINLINE static T tanh(T x) {
        if constexpr (same_as<T, float>) {
            const float bound = bit_cast<float>(u32{0x40FFF644u});
            float v = x >= bound ? bound : x;
            v = v <= -bound ? -bound : v;
            const float x2 = mul(v, v);
            float p =
                fma_rn(x2, bit_cast<float>(u32{0xA59F25C0u}), bit_cast<float>(u32{0x2A61337Eu}));
            p = fma_rn(x2, p, bit_cast<float>(u32{0xAEBD37FFu}));
            p = fma_rn(x2, p, bit_cast<float>(u32{0x335C0041u}));
            p = fma_rn(x2, p, bit_cast<float>(u32{0x3779434Au}));
            p = fma_rn(x2, p, bit_cast<float>(u32{0x3A270DEDu}));
            p = fma_rn(x2, p, bit_cast<float>(u32{0x3BA059DCu}));
            const float numerator = mul(v, p);
            float q =
                fma_rn(x2, bit_cast<float>(u32{0x35A0D3D8u}), bit_cast<float>(u32{0x38F895D6u}));
            q = fma_rn(x2, q, bit_cast<float>(u32{0x3B14AA05u}));
            q = fma_rn(x2, q, bit_cast<float>(u32{0x3BA059DDu}));
            const float result = div(numerator, q);
            return math::fabs(x) < bit_cast<float>(u32{0x39D1B717u}) ? v : result;
        } else {
            return math::tanh(x);
        }
    }

    JNP_HD JNP_FORCEINLINE static T sqrt(T x) {
#if defined(__CUDA_ARCH__)
        if constexpr (same_as<T, float>) {
            float result;
            asm("sqrt.approx.f32 %0, %1;" : "=f"(result) : "f"(x));
            return result;
        }
#endif
        return math::sqrt(x);
    }

    JNP_HD JNP_FORCEINLINE static T rsqrt(T x) {
#if defined(__CUDA_ARCH__)
        if constexpr (same_as<T, float>) {
            return ::rsqrtf(x);
        } else {
            return ::rsqrt(x);
        }
#else
        return T(1) / math::sqrt(x);
#endif
    }

    JNP_HD JNP_FORCEINLINE static T cbrt(T x) {
#if defined(__CUDA_ARCH__)
        if constexpr (same_as<T, float>) {
            const float s = math::fabs(x);
            float logarithm;
            asm("lg2.approx.f32 %0, %1;" : "=f"(logarithm) : "f"(s));
            const float exponent = mul(logarithm, bit_cast<float>(u32{0xBF2AAAABu}));
            float seed;
            asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(seed) : "f"(exponent));
            const float y = mul(s, seed);
            const float error = fma_rn(y, mul(seed, -y), 1.0f);
            float value = fma_rn(y, mul(error, bit_cast<float>(u32{0x3EAAAAABu})), y);
            value = x < 0.0f ? -value : value;
            const float doubled = add(x, x);
            return doubled == x ? doubled : value;
        }
#endif
        return math::cbrt(x);
    }

    JNP_HD JNP_FORCEINLINE static T pow(T x, T y) {
#if defined(__CUDA_ARCH__)
        if constexpr (same_as<T, float>) {
            return ::powf(x, y);
        } else {
            return ::pow(x, y);
        }
#else
        if constexpr (same_as<T, float>) {
            return __builtin_powf(x, y);
        } else {
            return __builtin_pow(x, y);
        }
#endif
    }

  private:
    JNP_HD JNP_FORCEINLINE static float fma_rn(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
        return __fmaf_rn(a, b, c);
#else
        return math::fma(a, b, c);
#endif
    }
};

} // namespace jnp::math
