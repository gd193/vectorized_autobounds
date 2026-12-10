#pragma once

#include "jnp/core/types.hpp"
#include "jnp/core/monomial.hpp"

namespace jnp {

template <Scalar T, int Dim, int Deg> struct Enclosure {
    using ScalarType = T;
    using Basis = MonomialBasis<Dim, Deg>;
    static constexpr int dim = Dim;
    static constexpr int deg = Deg;
    static constexpr int n_fixed = Basis::n_fixed;
    static constexpr int n_top = Basis::n_top;
    Vec<T, n_fixed> fixed{};
    Vec<Interval<T>, n_top> top{};
};

template <Scalar T, int Dim> struct Box {
    Vec<Interval<T>, Dim> axes{};

    JNP_HD JNP_FORCEINLINE constexpr Interval<T> &operator[](int d) { return axes[d]; }
    JNP_HD JNP_FORCEINLINE constexpr const Interval<T> &operator[](int d) const { return axes[d]; }
};

template <Scalar T, int Dim, int Deg> struct Prepared {
    Vec<T, MonomialBasis<Dim, Deg>::n_fixed> r{};
    Vec<Interval<T>, MonomialBasis<Dim, Deg>::n_top> a{};
    Box<T, Dim> X{};
    Interval<T> offset{};
    Interval<T> V{};
    Interval<T> U{};
    Interval<T> restriction{};
};

template <Scalar T, int Dim, int Deg> struct ComposeResult {
    Enclosure<T, Dim, Deg> enclosure{};
    Interval<T> range{};
};

} // namespace jnp
