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

// Mixed rows are xy in 2D and xy, xz, yz in 3D. Each axis is
// incident to the same two edge indices as the endpoints of its row.
struct Pair {
    int i, j;
};
JNP_HD JNP_FORCEINLINE constexpr Pair pair(int k) { return {k == 2 ? 1 : 0, k == 0 ? 1 : 2}; }
template <Scalar T, int Dim> struct Input {
    static_assert(Dim == 2 || Dim == 3);
    static constexpr int pairs = Dim * (Dim - 1) / 2;
    Vec<T, Dim> g;
    Vec<Entry<T>, Dim> diag;
    Vec<Entry<T>, pairs> mixed;

    JNP_HD JNP_FORCEINLINE T extent() const {
        T sum = math::fabs(g[0]);
        for (int i = 1; i < Dim; ++i)
            sum += math::fabs(g[i]);
        return sum;
    }

    JNP_HD JNP_FORCEINLINE T residual_cost(T alpha) const {
        T sum = diag[0].residual_cost(alpha * (g[0] * g[0]));
        for (int i = 1; i < Dim; ++i)
            sum += diag[i].residual_cost(alpha * (g[i] * g[i]));
        for (int k = 0; k < pairs; ++k) {
            const auto [i, j] = pair(k);
            sum += 2 * mixed[k].residual_cost(alpha * (g[i] * g[j]));
        }
        return sum;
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
