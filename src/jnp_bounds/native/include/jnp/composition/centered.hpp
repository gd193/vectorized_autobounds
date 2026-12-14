#pragma once

#include "jnp/composition/path.hpp"
#include "jnp/math/scalar_rules.hpp"

namespace jnp::comp {

template <Scalar T> struct CenteredTerms {
    Interval<T> quad;
    Interval<T> inherited;
};

template <Scalar T, int Dim>
JNP_HD JNP_FORCEINLINE bool
monotone_fixed_valid(const Prepared<T, Dim, 2> &p, T slope,
                     const Vec<T, MonomialBasis<Dim, 2>::n_fixed> &out_fixed) {
    using I = Interval<T>;
    using interval::normal::is_normal;
    bool good = is_normal(I::point(slope)) && slope > T(0) && is_normal(I::point(p.r[0])) &&
                is_normal(I::point(out_fixed[0]));
    const auto check = [&]<usize Axis>() {
        constexpr int row = detail::gradient_row<Dim, Axis>();
        good = good && is_normal(I::point(p.r[row])) && is_normal(I::point(out_fixed[row])) &&
               interval::normal::normal_product(slope, p.r[row]);
    };
    [&]<usize... Axes>(index_sequence<Axes...>) {
        (check.template operator()<Axes>(), ...);
    }(make_index_sequence<Dim>{});
    return good;
}

template <class Hooks, Scalar T, int Dim>
JNP_HD JNP_FORCEINLINE Vec<Interval<T>, MonomialBasis<Dim, 2>::n_top>
centered_transfer(const Prepared<T, Dim, 2> &p, Interval<T> curve, T native_slope,
                  const Vec<T, MonomialBasis<Dim, 2>::n_fixed> &out_fixed) {
    static constexpr QuadraticLayout<Dim> layout{};
    const auto secant = Hooks::ratios(p.r[0], p.U, curve);
    const auto factor = Hooks::add(secant, Hooks::mul(curve, Hooks::offset(p)));
    const bool good = Hooks::valid(p, native_slope, out_fixed, curve);
    Vec<Interval<T>, MonomialBasis<Dim, 2>::n_top> result{};
    const auto coefficient = [&]<usize K>() {
        constexpr int i = layout.pair_a[K];
        constexpr int j = layout.pair_b[K];
        const T gi = p.r[detail::gradient_row<Dim, i>()];
        const T gj = p.r[detail::gradient_row<Dim, j>()];
        auto packed = Hooks::mul_points(gi, gj);
        if constexpr (i != j) {
            packed = Hooks::mul_point(packed, T(2));
        }
        const auto terms =
            Hooks::active_terms(p, gi, gj, Hooks::mul(curve, packed), p.a[K], factor, secant);
        const auto value = Hooks::add(terms.quad, terms.inherited);
        result[K] = good ? value : Interval<T>::nan();
    };
    [&]<usize... K>(index_sequence<K...>) {
        (coefficient.template operator()<K>(), ...);
    }(make_index_sequence<MonomialBasis<Dim, 2>::n_top>{});
    return result;
}

namespace detail {

template <class Prim, Scalar T, int Dim>
JNP_HD JNP_FORCEINLINE Enclosure<T, Dim, 2>
centered_enclosure(const Prepared<T, Dim, 2> &p, Interval<T> curve, const Jet<T, 2> &jet) {
    const auto fixed = assemble_fixed<T, Dim>(p.r, jet);
    return {fixed, Prim::template centered_top<Dim>(p, curve, jet.coeffs[1], fixed)};
}

} // namespace detail

} // namespace jnp::comp

namespace jnp::algo {

struct Centered {
    template <class Prim, Scalar T, int Dim, Form F>
        requires concepts::CenteredPrimitive<Prim, Dim> && same_as<T, typename Prim::Scalar>
    JNP_HD JNP_FORCEINLINE static ComposeResult<T, Dim, 2>
    compose(const Enclosure<T, Dim, 2, F> &P, const Box<T, Dim> &X, Interval<T> Y) {
        const auto p = comp::prepare_parts(P, X, Y);
        const auto curve = Prim::template top_coeff<2>(p.r[0], comp::include_center(p.r[0], p.U));
        const auto jet = Prim::template native_jet<2>(p.r[0]);
        const auto out = comp::detail::centered_enclosure<Prim>(p, curve, jet);
        return {out, comp::output_range<Prim>(out, X, p.U)};
    }
};

struct LogPath {
    template <class Prim, Scalar T, int Dim, Form F>
        requires concepts::MonotonePathPrimitive<Prim> && concepts::CenteredPrimitive<Prim, Dim> &&
                 same_as<T, typename Prim::Scalar>
    JNP_HD JNP_FORCEINLINE static ComposeResult<T, Dim, 2>
    compose(const Enclosure<T, Dim, 2, F> &P, const Box<T, Dim> &X, Interval<T> Y) {
        const auto p = comp::prepare_parts(P, X, Y);
        const auto curve_v = Prim::template top_coeff<2>(p.r[0], comp::include_center(p.r[0], p.V));
        const auto curve_u = Prim::template top_coeff<2>(p.r[0], comp::include_center(p.r[0], p.U));
        const auto jet = Prim::template native_jet<2>(p.r[0]);
        const auto base =
            comp::detail::path_coefficients<F, interval::normal::mul_point<T>,
                                            interval::normal::mul<T>, interval::normal::add<T>>(
                p, curve_v, [](const auto &parts) {
                    const auto left = Prim::template ratio<1>(parts.V.lo, parts.U.lo);
                    const auto right = Prim::template ratio<1>(parts.V.hi, parts.U.hi);
                    return rules::endpoint_rule(left, right, Prim::secant_is_increasing);
                });
        Enclosure<T, Dim, 2> out{comp::assemble_fixed<T, Dim>(p.r, jet), base};
        comp::detail::monotone_finish<Prim, F>(p, jet.coeffs[1], out);
        const auto centered =
            Prim::template centered_top<Dim>(p, curve_u, jet.coeffs[1], out.fixed);
        out.top = comp::select_narrower<T, Dim, 2>(out.top, centered, comp::extents<T, Dim, 2>(X));
        return {out, comp::output_range<Prim>(out, X, p.U)};
    }
};

struct Reciprocal {
    template <class Prim, Scalar T, int Dim, Form F>
        requires concepts::ReciprocalPrimitive<Prim, Dim> && same_as<T, typename Prim::Scalar>
    JNP_HD JNP_FORCEINLINE static ComposeResult<T, Dim, 2>
    compose(const Enclosure<T, Dim, 2, F> &P, const Box<T, Dim> &X, Interval<T> Y) {
        using I = Interval<T>;
        namespace normal = interval::normal;
        const auto p = comp::prepare_parts(P, X, Y);
        const T c = p.r[0];
        const auto jet = Prim::template native_jet<2>(c);
        Enclosure<T, Dim, 2> out{comp::assemble_fixed<T, Dim>(p.r, jet), {}};
        const bool same_sign = (c > T(0) && p.U.lo > T(0)) || (c < T(0) && p.U.hi < T(0));
        const bool good =
            Prim::template reciprocal_valid<Dim>(p, jet.coeffs[1], out.fixed) && same_sign;
        if (good) {
            const auto inv_c = normal::reciprocal(I::point(c));
            const auto inv_u = normal::reciprocal(p.U);
            bool zero_gradient = true;
            [&]<usize... Axes>(index_sequence<Axes...>) {
                ((zero_gradient =
                      zero_gradient && p.r[comp::detail::gradient_row<Dim, Axes>()] == T(0)),
                 ...);
            }(make_index_sequence<Dim>{});
            const auto linear_minus_c = zero_gradient ? I{} : normal::add(p.offset, I::point(-c));
            const auto scale = zero_gradient ? interval::neg(normal::mul(inv_c, inv_u))
                                             : normal::mul(normal::square(inv_c), inv_u);

            static constexpr QuadraticLayout<Dim> layout{};
            const auto coefficient = [&]<usize K>() {
                I value;
                if (zero_gradient) {
                    value = normal::mul(p.a[K], scale);
                } else {
                    constexpr int i = layout.pair_a[K];
                    constexpr int j = layout.pair_b[K];
                    auto packed = normal::mul_points(p.r[comp::detail::gradient_row<Dim, i>()],
                                                     p.r[comp::detail::gradient_row<Dim, j>()]);
                    if constexpr (i != j) {
                        packed = normal::mul_point(packed, T(2));
                    }
                    value = normal::mul(normal::add(packed, normal::mul(linear_minus_c, p.a[K])),
                                        scale);
                }
                out.top[K] = normal::is_normal(value) ? value : I::nan();
            };
            [&]<usize... K>(index_sequence<K...>) {
                (coefficient.template operator()<K>(), ...);
            }(make_index_sequence<MonomialBasis<Dim, 2>::n_top>{});
        } else {
            [&]<usize... K>(index_sequence<K...>) {
                ((out.top[K] = I::nan()), ...);
            }(make_index_sequence<MonomialBasis<Dim, 2>::n_top>{});
        }
        return {out, comp::output_range<Prim>(out, X, p.U)};
    }
};

struct PositivePower {
    template <class Prim, Scalar T, int Dim, Form F>
        requires concepts::PositivePowerPrimitive<Prim, Dim> && same_as<T, typename Prim::Scalar>
    JNP_HD JNP_FORCEINLINE static ComposeResult<T, Dim, 2>
    compose(const Enclosure<T, Dim, 2, F> &P, const Box<T, Dim> &X, Interval<T> Y) {
        const auto p = comp::prepare_parts(P, X, Y);
        const auto curve = Prim::template top_coeff<2>(p.r[0], comp::include_center(p.r[0], p.U));
        const auto jet = Prim::template native_jet<2>(p.r[0]);
        auto out = comp::detail::centered_enclosure<Prim>(p, curve, jet);
        // The centered coefficients can be nonfinite even when the provider admits the transfer.
        if (Prim::template centered_valid<Dim>(p, jet.coeffs[1], out.fixed, curve)) {
            const auto extent = comp::extents<T, Dim, 2>(X);
            out.top = comp::select_narrower<T, Dim, 2>(
                out.top, Prim::template inverse_map_candidate<Dim>(p), extent);
            out.top = comp::select_narrower<T, Dim, 2>(
                out.top, Prim::template endpoint_curvature_candidate<Dim>(p), extent);
        }
        return {out, comp::output_range<Prim>(out, X, p.U)};
    }
};

} // namespace jnp::algo
