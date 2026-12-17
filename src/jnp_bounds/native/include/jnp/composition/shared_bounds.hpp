#pragma once

#include "jnp/math/scalar.hpp"

namespace jnp::comp::shared {

// In coordinates scaled by the box extents, q = x^T A x +/- |x|^T S |x|.
// The mixed entry of either symmetric matrix is half the monomial coefficient.
template <Scalar T> struct Entry {
    T mid, radius;

    JNP_HD JNP_FORCEINLINE T residual_cost(T shift) const {
        return math::fmax(math::fabs(mid - shift), radius);
    }
};

template <Scalar T> struct Input {
    T gx, gy;
    Entry<T> xx, xy, yy;

    JNP_HD JNP_FORCEINLINE T residual_cost(T alpha) const {
        return xx.residual_cost(alpha * (gx * gx)) + yy.residual_cost(alpha * (gy * gy)) +
               2 * xy.residual_cost(alpha * (gx * gy));
    }
};

// Nonnegative deviations from the center slope on one arm of the path.
template <Scalar T> struct Rates {
    T upper, lower;
};

template <Scalar T> struct Bounds {
    T alpha; // reference displacement s + alpha*s^2
    Interval<T> curve;
    Rates<T> left, right;
};

} // namespace jnp::comp::shared
