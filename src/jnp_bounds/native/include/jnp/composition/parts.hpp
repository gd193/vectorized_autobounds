#pragma once

#include "jnp/composition/concepts.hpp"
#include "jnp/composition/ranges.hpp"
#include "jnp/math/native_jax.hpp"
#include "jnp/math/scalar_rules.hpp"

namespace jnp::comp {

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> include_center(T c, Interval<T> dom) {
    return interval::hull(Interval<T>::point(c), dom);
}

template <Scalar T, int Dim, int Deg, Form F>
JNP_HD JNP_FORCEINLINE Prepared<T, Dim, Deg> prepare_parts(const Enclosure<T, Dim, Deg, F> &P,
                                                           const Box<T, Dim> &X, Interval<T> Y) {
    static_assert(Deg >= 1);
    const Enclosure<T, Dim, Deg> &coeffs = P;
    const auto offset = detail::linear_offset(coeffs.fixed, X);
    const auto linear = interval::add(Interval<T>::point(coeffs.fixed[0]), offset);
    const auto natural = [&] {
        if constexpr (F == Form::Affine && Deg >= 2) {
            return linear;
        } else {
            return enclosure_range(coeffs, X);
        }
    }();
    auto admitted = natural;
    auto restriction = Interval<T>::unconstrained();
    if (!Y.is_unconstrained()) {
        admitted = interval::intersect(natural, Y);
        restriction = {admitted.lo <= natural.lo ? -pos_inf<T>() : admitted.lo,
                       admitted.hi >= natural.hi ? pos_inf<T>() : admitted.hi};
    }
    return {coeffs.fixed, coeffs.top, X, offset, linear, admitted, restriction};
}

template <Scalar T, int Dim, int Deg>
JNP_HD JNP_FORCEINLINE Vec<T, MonomialBasis<Dim, Deg>::n_fixed>
assemble_fixed(const Vec<T, MonomialBasis<Dim, Deg>::n_fixed> &r, const Jet<T, Deg> &jet) {
    static_assert(Deg >= 1 && Deg <= 3);
    using Native = math::NativeJax<T>;
    Vec<T, MonomialBasis<Dim, Deg>::n_fixed> result{};
    result[0] = jet.coeffs[0];
    if constexpr (Deg > 1) {
        [&]<usize... I>(index_sequence<I...>) {
            ((result[1 + I] = Native::mul(jet.coeffs[1], r[1 + I])), ...);
        }(make_index_sequence<Dim>{});
    }
    if constexpr (Deg > 2) {
        static constexpr QuadraticLayout<Dim> layout{};
        const auto assemble_quadratic = [&]<usize K>() {
            constexpr int i = layout.pair_a[K];
            constexpr int j = layout.pair_b[K];
            constexpr int row = MonomialBasis<Dim, 2>::n_fixed + K;
            T curve = Native::mul(Native::mul(jet.coeffs[2], r[detail::gradient_row<Dim, i>()]),
                                  r[detail::gradient_row<Dim, j>()]);
            if constexpr (i != j) {
                curve = Native::mul(curve, T(2));
            }
            result[row] = Native::add(Native::mul(jet.coeffs[1], r[row]), curve);
        };
        [&]<usize... K>(index_sequence<K...>) {
            (assemble_quadratic.template operator()<K>(), ...);
        }(make_index_sequence<MonomialBasis<Dim, 2>::n_top>{});
    }
    return result;
}

namespace detail {

template <Scalar T> JNP_HD JNP_FORCEINLINE T inverse_extent_scale(T scale) {
    using UInt = conditional_t<same_as<T, float>, u32, u64>;
    constexpr int mantissa_bits = same_as<T, float> ? 23 : 52;
    constexpr int inverse_bias = same_as<T, float> ? 253 : 2045;
    const auto exponent = bit_cast<UInt>(scale) >> mantissa_bits;
    if (exponent == 0 || exponent >= inverse_bias) {
        return T(0);
    }
    return bit_cast<T>(UInt(inverse_bias - exponent) << mantissa_bits);
}

} // namespace detail

template <Scalar T> JNP_HD JNP_FORCEINLINE T axis_extent(Interval<T> axis) {
    return math::fmax(math::fabs(axis.lo), math::fabs(axis.hi));
}

template <Scalar T, int Dim, int Deg>
JNP_HD JNP_FORCEINLINE Vec<T, MonomialBasis<Dim, Deg>::n_top> extents(const Box<T, Dim> &X) {
    static_assert(Deg == 2 || (Dim == 1 && Deg == 3));
    Vec<T, Dim> extent{};
    T scale = T(0);
    const auto measure_axis = [&]<usize I>() {
        extent[I] = axis_extent(X[I]);
        scale = math::fmax(scale, extent[I]);
    };
    [&]<usize... I>(index_sequence<I...>) {
        (measure_axis.template operator()<I>(), ...);
    }(make_index_sequence<Dim>{});

    if (scale == T(0)) {
        scale = T(1);
    }
    const T factor = detail::inverse_extent_scale(scale);
    [&]<usize... I>(index_sequence<I...>) {
        ((extent[I] = factor != T(0) ? extent[I] * factor : extent[I] / scale), ...);
    }(make_index_sequence<Dim>{});

    static constexpr QuadraticLayout<Dim> layout{};
    Vec<T, MonomialBasis<Dim, Deg>::n_top> weights{};
    const auto weight = [&]<usize K>() {
        weights[K] = extent[layout.pair_a[K]] * extent[layout.pair_b[K]];
        if constexpr (Deg == 3) {
            weights[K] *= extent[0];
        }
    };
    [&]<usize... K>(index_sequence<K...>) {
        (weight.template operator()<K>(), ...);
    }(make_index_sequence<MonomialBasis<Dim, Deg>::n_top>{});
    return weights;
}

template <Scalar T, int Dim, int Deg>
JNP_HD JNP_FORCEINLINE Vec<Interval<T>, MonomialBasis<Dim, Deg>::n_top>
select_narrower(const Vec<Interval<T>, MonomialBasis<Dim, Deg>::n_top> &a,
                const Vec<Interval<T>, MonomialBasis<Dim, Deg>::n_top> &b,
                const Vec<T, MonomialBasis<Dim, Deg>::n_top> &weights) {
    static_assert(Deg == 2 || (Dim == 1 && Deg == 3));
    using Native = math::NativeJax<T>;
    T a_score = T(0);
    T b_score = T(0);
    [&]<usize... K>(index_sequence<K...>) {
        ((a_score = Native::add(a_score, Native::mul(a[K].hi - a[K].lo, weights[K])),
          b_score = Native::add(b_score, Native::mul(b[K].hi - b[K].lo, weights[K]))),
         ...);
    }(make_index_sequence<MonomialBasis<Dim, Deg>::n_top>{});
    if (math::isfinite(a_score) && math::isfinite(b_score)) {
        return b_score < a_score ? b : a;
    }

    bool a_finite = true;
    bool b_finite = true;
    [&]<usize... K>(index_sequence<K...>) {
        ((a_finite = a_finite && math::isfinite(a[K].lo) && math::isfinite(a[K].hi),
          b_finite = b_finite && math::isfinite(b[K].lo) && math::isfinite(b[K].hi)),
         ...);
    }(make_index_sequence<MonomialBasis<Dim, Deg>::n_top>{});
    return b_finite && (!a_finite || b_score < a_score) ? b : a;
}

template <class Prim, Scalar T, int Dim, int Deg>
JNP_HD JNP_FORCEINLINE Interval<T> output_range(const Enclosure<T, Dim, Deg> &out,
                                                const Box<T, Dim> &X, Interval<T> admitted) {
    if constexpr (concepts::HasImage<Prim>) {
        return Prim::image(admitted);
    } else {
        return enclosure_range(out, X);
    }
}

// For q=c+s*z the admitted arguments fill U, and the quadratic quotient
// is s² times the standalone remainder. Keep the native jet at c even if
// the supplied range or the primitive domain makes the top invalid.
template <class Prim, Scalar T>
JNP_HD JNP_FORCEINLINE ComposeResult<T, 1, 2> affine_quadratic(const Prepared<T, 1, 2> &p) {
    const T c = p.r[0], s = p.r[1];
    const auto jet = Prim::template native_jet<2>(c);
    const auto [l, r] = p.X[0];
    const auto [lo, hi] = p.U;
    Interval<T> top = Interval<T>::nan();
    if (l <= T(0) && T(0) <= r && lo <= c && c <= hi && (lo < hi || s == T(0) || l == r)) {
        const auto curve = rules::scalar_top<Prim>(c, p.U, jet);
        top = interval::mul_point(interval::mul_point(curve, s), s);
    }
    const Enclosure<T, 1, 2> out{assemble_fixed<T, 1>(p.r, jet), {{top}}};
    return {out, output_range<Prim>(out, p.X, p.U)};
}

} // namespace jnp::comp
