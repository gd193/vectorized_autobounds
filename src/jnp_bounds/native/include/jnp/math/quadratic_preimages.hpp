#pragma once

#include "jnp/math/scalar.hpp"

namespace jnp::math {

template <Scalar T> JNP_HD JNP_FORCEINLINE T quadratic_discriminant(T g, T a, T d) {
    return math::fma(T(4) * a, d, g * g);
}

// Solve a*z*z + g*z = delta, returning the near and far roots, in that order.
template <class Policy = void, Scalar T>
JNP_HD JNP_FORCEINLINE Vec<T, 2> quadratic_preimages(T g, T a, T delta) {
    const T inf = pos_inf<T>();
    if (a == T(0)) {
        return {{g == T(0) ? inf : math::fast_div(delta, g), inf}};
    }
    if (delta == T(0)) {
        return {{T(0), math::fast_div(-g, a)}};
    }
    const T discriminant = quadratic_discriminant(g, a, delta);
    if (discriminant < T(0)) {
        return {{inf, inf}};
    }
    // Compute the far root from like-signed terms and recover the near root by Vieta.
    T radical;
    if constexpr (same_as<Policy, void>) {
        radical = math::sqrt(discriminant);
    } else {
        radical = Policy::root_sqrt(discriminant);
    }
    const T q = T(0.5) * (g + math::copysign(radical, g));
    return {{math::fast_div(delta, q), math::fast_div(-q, a)}};
}

// Clipping a monotone branch has a known intersection. At a tangent the
// rounded discriminant can be negative, so select the vertex in that case.
JNP_HD JNP_FORCEINLINE float quadratic_preimage_on_branch(float s, float a, float d,
                                                          bool positive) {
    if (a == 0) {
        return math::fast_div(d, s);
    }
    float v = math::sqrt(math::fmax(0.f, quadratic_discriminant(s, a, d)));
    if (!positive) {
        v = -v;
    }
    return (s >= 0) == positive && s + v != 0 ? math::fast_div(2 * d, s + v)
                                              : math::fast_div(v - s, 2 * a);
}

} // namespace jnp::math
