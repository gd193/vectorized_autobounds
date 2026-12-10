#pragma once

#include "jnp/core/enclosure.hpp"
#include "jnp/math/interval.hpp"

namespace jnp::algebra {

template <Scalar T, int Dim, auto Exps>
JNP_HD JNP_FORCEINLINE Interval<T> monomial_box(const Box<T, Dim> &X) {
    auto result = Interval<T>::point(T(1));
    const auto multiply_axis = [&]<usize Axis>() {
        if constexpr (Exps[Axis] != 0) {
            result = interval::mul(result, interval::int_pow<Exps[Axis]>(X[Axis]));
        }
    };
    [&]<usize... Axes>(index_sequence<Axes...>) {
        (multiply_axis.template operator()<Axes>(), ...);
    }(make_index_sequence<Dim>{});
    return result;
}

namespace detail {

template <int Dim> JNP_HD consteval Vec<int, Dim> exponent_vector(const int (&powers)[Dim]) {
    Vec<int, Dim> result{};
    for (int axis = 0; axis < Dim; ++axis) {
        result[axis] = powers[axis];
    }
    return result;
}

template <usize Index, Scalar T, int Fixed, int Top>
JNP_HD JNP_FORCEINLINE Interval<T> coefficient(const Vec<T, Fixed> &real,
                                               const Vec<Interval<T>, Top> &top) {
    if constexpr (Index < Fixed) {
        return Interval<T>::point(real[Index]);
    } else {
        return top[Index - Fixed];
    }
}

} // namespace detail

template <Scalar T, int Dim, int Deg>
JNP_HD JNP_FORCEINLINE Interval<T> box_range(const Enclosure<T, Dim, Deg> &P,
                                             const Box<T, Dim> &X) {
    using Basis = MonomialBasis<Dim, Deg>;
    Interval<T> value{};
    const auto accumulate = [&]<usize I>() {
        constexpr auto powers = detail::exponent_vector(Basis::exponents.e[I]);
        const auto term =
            interval::mul(detail::coefficient<I>(P.fixed, P.top), monomial_box<T, Dim, powers>(X));
        value = interval::add(value, term);
    };
    [&]<usize... I>(index_sequence<I...>) {
        (accumulate.template operator()<I>(), ...);
    }(make_index_sequence<Basis::n_total>{});
    return value;
}

template <int DstDeg, Scalar T, int Dim, int SrcDeg, int SrcFixed>
JNP_HD JNP_FORCEINLINE Enclosure<T, Dim, DstDeg>
reduce(const Vec<T, SrcFixed> &real,
       const Vec<Interval<T>, MonomialBasis<Dim, SrcDeg>::n_total - SrcFixed> &top,
       const Box<T, Dim> &X) {
    using Plan = ReductionPlan<Dim, SrcDeg, DstDeg>;
    static_assert(DstDeg >= 1 && Plan::dst_fixed <= SrcFixed && SrcFixed < Plan::src_total);
    Enclosure<T, Dim, DstDeg> result{};
    [&]<usize... I>(index_sequence<I...>) {
        ((result.fixed[I] = real[I]), ...);
    }(make_index_sequence<Plan::dst_fixed>{});

    const auto accumulate = [&]<usize I>() {
        constexpr auto row = Plan::plan.rows[I];
        constexpr auto powers = detail::exponent_vector(row.residual);
        const auto term = interval::mul(detail::coefficient<row.source_idx>(real, top),
                                        monomial_box<T, Dim, powers>(X));
        result.top[row.target_top] = interval::add(result.top[row.target_top], term);
    };
    [&]<usize... I>(index_sequence<I...>) {
        (accumulate.template operator()<I>(), ...);
    }(make_index_sequence<Plan::n_rows>{});
    return result;
}

} // namespace jnp::algebra
