#pragma once

#include "jnp/core/config.hpp"
#include "jnp/core/traits.hpp"

namespace jnp {

template <Scalar T> JNP_HD JNP_FORCEINLINE constexpr T pos_inf() {
    if constexpr (same_as<T, float>) {
        return bit_cast<T>(u32{0x7f800000u});
    } else {
        return bit_cast<T>(u64{0x7ff0000000000000ull});
    }
}

template <Scalar T> JNP_HD JNP_FORCEINLINE constexpr T quiet_nan() {
    if constexpr (same_as<T, float>) {
        return bit_cast<T>(u32{0x7fc00000u});
    } else {
        return bit_cast<T>(u64{0x7ff8000000000000ull});
    }
}

template <Scalar T> JNP_HD JNP_FORCEINLINE constexpr T machine_eps() {
    if constexpr (same_as<T, float>) {
        return 0x1p-23f;
    } else {
        return 0x1p-52;
    }
}

template <Scalar T> JNP_HD JNP_FORCEINLINE constexpr T tiny_normal() {
    if constexpr (same_as<T, float>) {
        return 0x1p-126f;
    } else {
        return 0x1p-1022;
    }
}

template <Scalar T> JNP_HD JNP_FORCEINLINE constexpr T guard_tiny() {
    return T(8) * tiny_normal<T>();
}

template <Scalar T> JNP_HD JNP_FORCEINLINE constexpr T max_finite() {
    if constexpr (same_as<T, float>) {
        return 0x1.fffffep+127f;
    } else {
        return 0x1.fffffffffffffp+1023;
    }
}

template <class T, int N> struct Vec {
    static constexpr int size = N;
    T data[N > 0 ? N : 1]{};

    JNP_HD JNP_FORCEINLINE constexpr T &operator[](int i) { return data[i]; }
    JNP_HD JNP_FORCEINLINE constexpr const T &operator[](int i) const { return data[i]; }
};

template <Scalar T> struct Interval {
    T lo, hi;

    JNP_HD JNP_FORCEINLINE static constexpr Interval point(T x) { return {x, x}; }

    JNP_HD JNP_FORCEINLINE static constexpr Interval unconstrained() {
        return {-pos_inf<T>(), pos_inf<T>()};
    }

    JNP_HD JNP_FORCEINLINE static constexpr Interval nan() {
        return {quiet_nan<T>(), quiet_nan<T>()};
    }

    JNP_HD JNP_FORCEINLINE constexpr bool is_unconstrained() const {
        return lo == -pos_inf<T>() && hi == pos_inf<T>();
    }
};

template <Scalar T> struct Hull {
    T lo, hi;

    JNP_HD JNP_FORCEINLINE static constexpr Hull empty() { return {pos_inf<T>(), -pos_inf<T>()}; }

    JNP_HD JNP_FORCEINLINE void add(T v) {
#if defined(__CUDA_ARCH__)
        if constexpr (same_as<T, float>) {
            lo = ::fminf(lo, v);
            hi = ::fmaxf(hi, v);
        } else {
            lo = ::fmin(lo, v);
            hi = ::fmax(hi, v);
        }
#else
        if constexpr (same_as<T, float>) {
            lo = __builtin_fminf(lo, v);
            hi = __builtin_fmaxf(hi, v);
        } else {
            lo = __builtin_fmin(lo, v);
            hi = __builtin_fmax(hi, v);
        }
#endif
    }

    JNP_HD JNP_FORCEINLINE constexpr Interval<T> interval() const { return {lo, hi}; }
};

template <Scalar T, int Deg> struct Jet {
    Vec<T, Deg> coeffs{};
};

} // namespace jnp
