#pragma once

#include "jnp/algebra/degree_reduction.hpp"

namespace jnp::comp {

namespace detail {

template <int Dim, int Axis> JNP_HD consteval int gradient_row() {
    static constexpr QuadraticLayout<Dim> layout{};
    for (int i = 0; i < Dim; ++i) {
        if (layout.linear_axis[i] == Axis) {
            return 1 + i;
        }
    }
    return -1;
}

template <Scalar T, int Fixed, int Dim>
JNP_HD JNP_FORCEINLINE Interval<T> linear_offset(const Vec<T, Fixed> &r, const Box<T, Dim> &X) {
    Interval<T> offset{};
    if constexpr (Fixed > 1) {
        [&]<usize... Axes>(index_sequence<Axes...>) {
            ((offset = interval::add(offset,
                                     interval::mul_point(X[Axes], r[gradient_row<Dim, Axes>()]))),
             ...);
        }(make_index_sequence<Dim>{});
    }
    return offset;
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> quadratic_value(T c, T g, T a, T z) {
    using I = Interval<T>;
    using namespace interval::normal;
    if (a != T(0) && !normal_product(z, z)) {
        return I::nan();
    }
    const auto value = add(I::point(c), add(mul_points(g, z), mul_point(square(I::point(z)), a)));
    return is_normal(value) ? value : I::nan();
}

template <bool Minimum, Scalar T>
JNP_HD JNP_FORCEINLINE T quadratic_extremum(T c, T g, T a, Interval<T> z) {
    using I = Interval<T>;
    using namespace interval::normal;
    const auto left = quadratic_value(c, g, a, z.lo);
    const auto right = quadratic_value(c, g, a, z.hi);
    if (!is_normal(left) || !is_normal(right)) {
        return quiet_nan<T>();
    }
    T bound = Minimum ? math::fmin(left.lo, right.lo) : math::fmax(left.hi, right.hi);
    if (Minimum ? a > T(0) : a < T(0)) {
        const auto twice_a = mul_points(T(2), a);
        const auto dl = add(I::point(g), mul_point(twice_a, z.lo));
        const auto du = add(I::point(g), mul_point(twice_a, z.hi));
        if (!is_normal(dl) || !is_normal(du)) {
            return quiet_nan<T>();
        }
        const bool possible = (dl.lo <= T(0) && du.hi >= T(0)) || (dl.hi >= T(0) && du.lo <= T(0));
        if (possible) {
            const auto ratio = divide(square(I::point(g)), mul_points(T(4), a));
            const auto vertex = add(I::point(c), interval::neg(ratio));
            if (!is_normal(vertex)) {
                return quiet_nan<T>();
            }
            bound = Minimum ? math::fmin(bound, vertex.lo) : math::fmax(bound, vertex.hi);
        }
    }
    return bound;
}

} // namespace detail

template <Scalar T, int Dim>
JNP_HD JNP_FORCEINLINE Interval<T>
quadratic_range(const Vec<T, MonomialBasis<Dim, 2>::n_fixed> &r,
                const Vec<Interval<T>, MonomialBasis<Dim, 2>::n_top> &a, const Box<T, Dim> &X) {
    using I = Interval<T>;
    if constexpr (Dim == 1) {
        const I result{detail::quadratic_extremum<true>(r[0], r[1], a[0].lo, X[0]),
                       detail::quadratic_extremum<false>(r[0], r[1], a[0].hi, X[0])};
        if (interval::normal::is_normal(result)) {
            return result;
        }
        // Independent monomial hulls cover cases where vertex arithmetic overflows.
        return interval::add(I::point(r[0]),
                             interval::add(interval::mul_point(X[0], r[1]),
                                           interval::mul(a[0], interval::square(X[0]))));
    } else {
        static constexpr QuadraticLayout<Dim> layout{};
        I quadratic{};
        const auto accumulate = [&]<usize K>() {
            constexpr int i = layout.pair_a[K];
            constexpr int j = layout.pair_b[K];
            I term;
            if constexpr (i == j) {
                term = interval::mul_nonneg(a[K], interval::square(X[i]));
            } else {
                term = interval::mul(a[K], interval::mul(X[i], X[j]));
            }
            quadratic = interval::add(quadratic, term);
        };
        [&]<usize... K>(index_sequence<K...>) {
            (accumulate.template operator()<K>(), ...);
        }(make_index_sequence<MonomialBasis<Dim, 2>::n_top>{});
        return interval::add(interval::add(I::point(r[0]), detail::linear_offset(r, X)), quadratic);
    }
}

template <Scalar T, int Dim, int Deg, Form F>
JNP_HD JNP_FORCEINLINE Interval<T> enclosure_range(const Enclosure<T, Dim, Deg, F> &enc,
                                                   const Box<T, Dim> &X) {
    if constexpr (F == Form::Affine) {
        return interval::add(Interval<T>::point(enc.fixed[0]), detail::linear_offset(enc.fixed, X));
    } else if constexpr (Deg == 2) {
        return quadratic_range(enc.fixed, enc.top, X);
    } else if constexpr (Dim == 1 && Deg == 3) {
        const auto z = X[0];
        const auto quadratic = interval::mul_point(interval::square(z), enc.fixed[2]);
        const auto cubic = interval::mul(enc.top[0], interval::cube(z));
        return interval::add(
            Interval<T>::point(enc.fixed[0]),
            interval::add(detail::linear_offset(enc.fixed, X), interval::add(quadratic, cubic)));
    } else {
        return algebra::box_range(enc, X);
    }
}

} // namespace jnp::comp
