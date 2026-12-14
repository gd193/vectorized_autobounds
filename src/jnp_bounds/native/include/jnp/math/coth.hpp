#pragma once

#include "jnp/math/scalar.hpp"

namespace jnp::math {

// (coth(d/2)/2 - 1/d)/d in x = d*d, with coefficients B_2k/(2k)!.
template <bool ExplicitFma = false, Scalar T> JNP_HD JNP_FORCEINLINE T exp_coth_series(T x) {
    if constexpr (same_as<T, float>) {
        constexpr T table[] = {
            0x1.5555560000000p-4f,   -0x1.6c16c20000000p-10f, 0x1.1566ac0000000p-15f,
            -0x1.bbd77a0000000p-21f, 0x1.66a8f20000000p-26f,  -0x1.22805e0000000p-31f,
            0x1.d6db2c0000000p-37f,  -0x1.7da4e20000000p-42f, 0x1.3558720000000p-47f,
            -0x1.f57d960000000p-53f,
        };
        // Swish sharp with bias and range uses 62/63 registers on SM86/SM90 here,
        // versus 64/64 with horner<true> (FP32 composition PTX audit).
        if constexpr (ExplicitFma) {
            constexpr int last = sizeof(table) / sizeof(T) - 1;
            T value = table[last];
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
            for (int i = last - 1; i >= 0; --i) {
                value = math::fma(x, value, table[i]);
            }
            return value;
        }
        return math::horner(x, table);
    } else {
        constexpr T table[] = {
            0x1.5555555555555p-4,   -0x1.6c16c16c16c17p-10, 0x1.1566abc011567p-15,
            -0x1.bbd779334ef0bp-21, 0x1.66a8f2bf70ebep-26,  -0x1.22805d644267fp-31,
            0x1.d6db2c4e09162p-37,  -0x1.7da4e1f79955cp-42, 0x1.355871d652e9ep-47,
            -0x1.f57d968caacf1p-53, 0x1.967e1f09c376fp-58,  -0x1.497d9033a2b5cp-63,
            0x1.0b132d7c6ad06p-68,  -0x1.b0f72d59f1c16p-74, 0x1.5ef2da4cca26dp-79,
            -0x1.1c77df96de38bp-84, 0x1.cd299de521b62p-90,  -0x1.75cde656574a7p-95,
            0x1.2efe8db3b4adfp-100,
        };
        return math::horner<ExplicitFma>(x, table);
    }
}

} // namespace jnp::math
