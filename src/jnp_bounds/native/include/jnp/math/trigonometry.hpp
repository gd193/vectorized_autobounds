#pragma once

#include "jnp/math/scalar.hpp"

namespace jnp::math {

template <bool SmallAngle = false> JNP_HD JNP_FORCEINLINE Vec<float, 2> sincos_f32(float x) {
#ifdef __CUDA_ARCH__
    float r;
    int quadrant;
    if (SmallAngle || math::fabs(x) < 105615.0f) {
        // Cody-Waite reduction with the three split pi/2 terms used by libdevice.
        quadrant = __float2int_rn(x * 0x1.45f306p-1f);
        float q = static_cast<float>(quadrant);
        r = math::fma(q, -0x1.921fb4p+0f, x);
        r = math::fma(q, -0x1.4442d0p-24f, r);
        r = math::fma(q, -0x1.84698ap-48f, r);
    } else if (math::isfinite(x)) {
        // Payne-Hanek: multiply the significand by the first 192 bits of 2/pi.
        // Keep only the three adjacent limbs needed at this exponent.
        u32 bits = bit_cast<u32>(x);
        u32 mantissa = (bits << 8) | 0x80000000u;
        int exponent = static_cast<int>((bits >> 23) & 255) - 128;
        int index = 4 - (exponent >> 5);
        constexpr u32 two_over_pi[] = {0x3c439041u, 0xdb629599u, 0xf534ddc0u, 0xfc2757d1u,
                                      0x4e441529u, 0xa2f9836eu, 0u};
        u64 carry = 0;
        u32 a = 0, b = 0, c = 0;
#pragma unroll
        for (int i = 0; i < 7; ++i) {
            u64 product = u64(mantissa) * two_over_pi[i] + carry;
            if (i == index)
                a = u32(product);
            if (i == index + 1)
                b = u32(product);
            if (i == index + 2)
                c = u32(product);
            carry = product >> 32;
        }
        u32 hi = __funnelshift_l(b, c, exponent & 31);
        u32 lo = __funnelshift_l(a, b, exponent & 31);
        u32 round_up = (hi >> 29) & 1;
        quadrant = static_cast<int>((hi >> 30) + round_up);
        u64 fraction = ((u64(hi) << 32) | lo) << 2;
        if (round_up)
            fraction = ~fraction;

        // Native reduction rounds the fractional turn to 53 bits, multiplies
        // by the native pi/2 constant at 53 bits and then rounds to float.
        // Retain both ties-to-even decisions using integer significands.
        r = 0.0f;
        if (fraction) {
            int leading = __clzll(fraction);
            u64 normalized = fraction << leading;
            u64 significand = normalized >> 11;
            u32 tail = u32(normalized) & 2047;
            significand += tail > 1024 || (tail == 1024 && (significand & 1));
            const u64 pi_over_two = 0x1921fb54442d19ull;
            u64 high = __umul64hi(significand, pi_over_two);
            u64 low = significand * pi_over_two;
            int shift = high >= (1ull << 41) ? 53 : 52;
            u64 rounded = (high << (64 - shift)) | (low >> shift);
            u64 half = 1ull << (shift - 1);
            u64 remainder = low & (2 * half - 1);
            rounded += remainder > half || (remainder == half && (rounded & 1));
            r = __ull2float_rn(rounded) * __int_as_float((shift + 22 - leading) << 23);
        }
        if (bits >> 31)
            quadrant = -quadrant;
        if ((bits >> 31) != round_up)
            r = -r;
    } else {
        r = x * 0.0f;
        quadrant = 0;
    }

    // Libdevice sinf/cosf minimax polynomials on the reduced quadrant.
    float z = r * r;
    float s = math::fma(-0x1.9a82a6p-13f, z, 0x1.110bc8p-7f);
    s = math::fma(s, z, -0x1.555550p-3f);
    s = math::fma(s, __fmaf_rn(z, r, 0.0f), r);
    float c = math::fma(0x1.975800p-16f, z, -0x1.6c0fdap-10f);
    c = math::fma(c, z, 0x1.555576p-5f);
    c = math::fma(c, z, -0x1.fffffep-2f);
    c = math::fma(c, z, 1.0f);
    float sine = quadrant & 1 ? c : s;
    float cosine = quadrant & 1 ? s : c;
    return {{quadrant & 2 ? -sine : sine, (quadrant + 1) & 2 ? -cosine : cosine}};
#else
    return {{__builtin_sinf(x), __builtin_cosf(x)}};
#endif
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Vec<T, 2> sincos(T x) {
    if constexpr (same_as<T, float>) {
        return sincos_f32(x);
    } else {
        return {{math::sin(x), math::cos(x)}};
    }
}

template <Scalar T> JNP_HD JNP_FORCEINLINE T cos_small(T x) {
    if constexpr (same_as<T, float>) {
        return sincos_f32<true>(x)[1];
    } else {
        return math::cos(x);
    }
}

template <Scalar T> JNP_HD JNP_FORCEINLINE T sin_small(T x) {
    if constexpr (same_as<T, float>) {
        return sincos_f32<true>(x)[0];
    } else {
        return math::sin(x);
    }
}

} // namespace jnp::math
