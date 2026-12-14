#pragma once

#include "jnp/core/types.hpp"
#include "jnp/core/monomial.hpp"

namespace jnp {

enum class Form { Affine, Taylor };

template <Scalar T, int Dim, int Deg, Form F = Form::Taylor> struct Enclosure {
    using ScalarType = T;
    using Basis = MonomialBasis<Dim, Deg>;
    static constexpr int dim = Dim;
    static constexpr int deg = Deg;
    static constexpr int n_fixed = Basis::n_fixed;
    static constexpr int n_top = Basis::n_top;
    Vec<T, n_fixed> fixed{};
    Vec<Interval<T>, n_top> top{};
};

// Exact affine data has no interval rows. Deg is the requested output order.
// Expand only at a consumer that needs the full working basis (e.g. a product).
template <Scalar T, int Dim, int Deg> struct Enclosure<T, Dim, Deg, Form::Affine> {
    static_assert(Deg >= 1);
    static constexpr int n_fixed = Dim + 1;
    Vec<T, n_fixed> fixed{};

    JNP_HD JNP_FORCEINLINE constexpr operator Enclosure<T, Dim, Deg>() const {
        Enclosure<T, Dim, Deg> result{};
        result.fixed[0] = fixed[0];
        for (int i = 0; i < Dim; ++i) {
            if constexpr (Deg == 1) {
                result.top[i] = Interval<T>::point(fixed[i + 1]);
            } else {
                result.fixed[i + 1] = fixed[i + 1];
            }
        }
        return result;
    }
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
