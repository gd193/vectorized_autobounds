#pragma once

#include "jnp/math/scalar.hpp"

namespace jnp::math {

// Bit-exact power-of-two scaling including subnormal inputs and outputs.
template <Scalar T> struct Binary {
    using UInt = conditional_t<same_as<T, float>, u32, u64>;
    static constexpr int mantissa_bits = same_as<T, float> ? 23 : 52;
    static constexpr int bias = same_as<T, float> ? 127 : 1023;
    static constexpr int special_exponent = 2 * bias + 1;
    static constexpr UInt hidden_bit = UInt(1) << mantissa_bits;
    static constexpr UInt mantissa_mask = hidden_bit - 1;
    static constexpr UInt exponent_mask = UInt(special_exponent) << mantissa_bits;
    static constexpr UInt sign_mask = ~(exponent_mask | mantissa_mask);

    struct Decomposed {
        UInt sign;
        UInt significand;
        int exponent;
    };

    JNP_HD JNP_FORCEINLINE static Decomposed decompose(UInt bits) {
        const UInt sign = bits & sign_mask;
        const int exponent = static_cast<int>((bits & exponent_mask) >> mantissa_bits);
        const UInt fraction = bits & mantissa_mask;
        if (exponent != 0) {
            return {sign, hidden_bit | fraction, exponent};
        }
        // Normalize a nonzero subnormal using its integer significand.
#if defined(__CUDA_ARCH__)
        const int leading = same_as<T, float> ? __clz(static_cast<u32>(fraction))
                                              : __clzll(static_cast<unsigned long long>(fraction));
#else
        const int leading = same_as<T, float>
                                ? __builtin_clz(static_cast<unsigned int>(fraction))
                                : __builtin_clzll(static_cast<unsigned long long>(fraction));
#endif
        const int shift = leading - (static_cast<int>(sizeof(UInt) * 8) - mantissa_bits - 1);
        return {sign, fraction << shift, 1 - shift};
    }
};

template <Scalar T> JNP_HD JNP_FORCEINLINE T frexp_fraction(T x) {
    using B = Binary<T>;
    using UInt = typename B::UInt;
    const auto bits = bit_cast<UInt>(x);
    const UInt magnitude = bits & ~B::sign_mask;
    if (magnitude == 0 || magnitude >= B::exponent_mask) {
        return x;
    }
    const auto parts = B::decompose(bits);
    return bit_cast<T>(parts.sign | (UInt(B::bias - 1) << B::mantissa_bits) |
                       (parts.significand & B::mantissa_mask));
}

template <Scalar T> JNP_HD JNP_FORCEINLINE int frexp_exponent(T x) {
    using B = Binary<T>;
    const auto bits = bit_cast<typename B::UInt>(x);
    const auto magnitude = bits & ~B::sign_mask;
    if (magnitude == 0 || magnitude >= B::exponent_mask) {
        return 0;
    }
    return B::decompose(bits).exponent - (B::bias - 1);
}

template <Scalar T> JNP_HD JNP_FORCEINLINE T ldexp_scale(T x, int shift) {
    using B = Binary<T>;
    using UInt = typename B::UInt;
    const auto bits = bit_cast<UInt>(x);
    const UInt magnitude = bits & ~B::sign_mask;
    if (magnitude == 0 || magnitude >= B::exponent_mask) {
        return x;
    }
    const auto parts = B::decompose(bits);
    const i64 exponent = static_cast<i64>(parts.exponent) + shift;
    if (exponent >= B::special_exponent) {
        return bit_cast<T>(parts.sign | B::exponent_mask);
    }
    if (exponent > 0) {
        return bit_cast<T>(parts.sign | (UInt(exponent) << B::mantissa_bits) |
                           (parts.significand & B::mantissa_mask));
    }
    if (exponent < -B::mantissa_bits) {
        return bit_cast<T>(parts.sign);
    }

    // Round at the subnormal boundary, including a carry into the smallest normal.
    const int right = static_cast<int>(1 - exponent);
    UInt result = parts.significand >> right;
    const UInt half = UInt(1) << (right - 1);
    const UInt remainder = parts.significand & (UInt(2) * half - 1);
    result += remainder > half || (remainder == half && (result & UInt(1)) != 0);
    return bit_cast<T>(parts.sign | result);
}

} // namespace jnp::math
