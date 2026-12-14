#pragma once

#include "jnp/composition/parts.hpp"

namespace jnp::comp::detail {

template <Form F, auto Point, auto Product, auto Add, Scalar T, int Dim, class Slope>
JNP_HD JNP_FORCEINLINE Vec<Interval<T>, MonomialBasis<Dim, 2>::n_top>
path_coefficients(const Prepared<T, Dim, 2> &p, Interval<T> curve, Slope slope) {
    Interval<T> secant{};
    if constexpr (F == Form::Taylor) {
        secant = slope(p);
    }
    static constexpr QuadraticLayout<Dim> layout{};
    Vec<Interval<T>, MonomialBasis<Dim, 2>::n_top> result{};
    Interval<T> first{};
    const auto coefficient = [&]<usize K>() {
        constexpr int i = layout.pair_a[K];
        constexpr int j = layout.pair_b[K];
        if constexpr (K == 0 || i != layout.pair_a[K - 1]) {
            first = Point(curve, p.r[gradient_row<Dim, i>()]);
        }
        auto term = Point(first, p.r[gradient_row<Dim, j>()]);
        if constexpr (i != j) {
            term = Point(term, T(2));
        }
        if constexpr (F == Form::Taylor) {
            term = Add(term, Product(p.a[K], secant));
        }
        result[K] = term;
    };
    [&]<usize... K>(index_sequence<K...>) {
        (coefficient.template operator()<K>(), ...);
    }(make_index_sequence<MonomialBasis<Dim, 2>::n_top>{});
    return result;
}

template <class Prim, Form F, Scalar T, int Dim>
JNP_HD JNP_FORCEINLINE void monotone_finish(const Prepared<T, Dim, 2> &p, T slope,
                                            Enclosure<T, Dim, 2> &out) {
    using I = Interval<T>;
    using interval::normal::is_normal;
    const auto admitted = include_center(p.r[0], p.U);
    bool good = is_normal(I::point(slope)) && slope > T(0) && is_normal(I::point(p.r[0])) &&
                is_normal(I::point(out.fixed[0])) && is_normal(admitted) &&
                admitted.lo <= admitted.hi && Prim::path_domain_valid(p.V, admitted);
    bool zero_gradient = true;
    const auto check_axis = [&]<usize Axis>() {
        constexpr int row = gradient_row<Dim, Axis>();
        const T gradient = p.r[row];
        const auto z = p.X[Axis];
        zero_gradient = zero_gradient && gradient == T(0);
        good = good && is_normal(I::point(gradient)) && is_normal(I::point(out.fixed[row])) &&
               interval::normal::normal_product(slope, gradient) && is_normal(z) && z.lo <= T(0) &&
               z.hi >= T(0);
    };
    [&]<usize... Axes>(index_sequence<Axes...>) {
        (check_axis.template operator()<Axes>(), ...);
    }(make_index_sequence<Dim>{});

    [&]<usize... K>(index_sequence<K...>) {
        ((good = good && is_normal(p.a[K]) && p.a[K].lo <= p.a[K].hi), ...);
    }(make_index_sequence<MonomialBasis<Dim, 2>::n_top>{});

    if (!good) {
        [&]<usize... K>(index_sequence<K...>) {
            ((out.top[K] = I::nan()), ...);
        }(make_index_sequence<MonomialBasis<Dim, 2>::n_top>{});
    } else if constexpr (F == Form::Taylor) {
        if (zero_gradient) {
            const auto center_slope = Prim::template top_coeff<1>(p.r[0], admitted);
            [&]<usize... K>(index_sequence<K...>) {
                ((out.top[K] = interval::normal::mul(center_slope, p.a[K])), ...);
            }(make_index_sequence<MonomialBasis<Dim, 2>::n_top>{});
        }
    }
}

} // namespace jnp::comp::detail

namespace jnp::algo {

struct Path {
    template <class Prim, Scalar T, int Dim, Form F>
        requires concepts::PathPrimitive<Prim> && same_as<T, typename Prim::Scalar>
    JNP_HD JNP_FORCEINLINE static ComposeResult<T, Dim, 2>
    compose(const Enclosure<T, Dim, 2, F> &P, const Box<T, Dim> &X, Interval<T> Y) {
        const auto p = comp::prepare_parts(P, X, Y);
        if constexpr (F == Form::Affine && Dim == 1) {
            return comp::affine_quadratic<Prim>(p);
        } else {
            const auto curvature = [&] {
                return Prim::template top_coeff<2>(p.r[0], comp::include_center(p.r[0], p.V));
            };
            const auto top = [&](Interval<T> q) {
                return comp::detail::path_coefficients<F, interval::mul_point<T>, interval::mul<T>,
                                                       interval::add<T>>(
                    p, q, [](const auto &parts) { return Prim::path_slope(parts.V, parts.U); });
            };
            // Keep the fixed rows out of the Taylor secant's live set. For the
            // shorter affine path, finish them before evaluating curvature.
            Enclosure<T, Dim, 2> out{};
            if constexpr (F == Form::Affine) {
                out.fixed = comp::assemble_fixed<T, Dim>(p.r, Prim::template native_jet<2>(p.r[0]));
                out.top = top(curvature());
            } else {
                const auto q = curvature();
                const auto jet = Prim::template native_jet<2>(p.r[0]);
                out.top = top(q);
                out.fixed = comp::assemble_fixed<T, Dim>(p.r, jet);
            }
            return {out, comp::output_range<Prim>(out, X, p.U)};
        }
    }
};

struct MonotonePath {
    template <class Prim, Scalar T, int Dim, Form F>
        requires concepts::MonotonePathPrimitive<Prim> && same_as<T, typename Prim::Scalar>
    JNP_HD JNP_FORCEINLINE static ComposeResult<T, Dim, 2>
    compose(const Enclosure<T, Dim, 2, F> &P, const Box<T, Dim> &X, Interval<T> Y) {
        const auto p = comp::prepare_parts(P, X, Y);
        const auto curve = Prim::template top_coeff<2>(p.r[0], comp::include_center(p.r[0], p.V));
        const auto jet = Prim::template native_jet<2>(p.r[0]);
        const auto top =
            comp::detail::path_coefficients<F, interval::normal::mul_point<T>,
                                            interval::normal::mul<T>, interval::normal::add<T>>(
                p, curve, [](const auto &parts) {
                    const auto left = Prim::template ratio<1>(parts.V.lo, parts.U.lo);
                    const auto right = Prim::template ratio<1>(parts.V.hi, parts.U.hi);
                    constexpr bool increasing = Prim::secant_is_increasing;
                    return Interval<T>{increasing ? left.lo : right.lo,
                                       increasing ? right.hi : left.hi};
                });
        Enclosure<T, Dim, 2> out{comp::assemble_fixed<T, Dim>(p.r, jet), top};
        comp::detail::monotone_finish<Prim, F>(p, jet.coeffs[1], out);
        return {out, comp::output_range<Prim>(out, X, p.U)};
    }
};

struct PathConvex {
    template <class Prim, Scalar T, int Dim, Form F>
        requires(Dim == 2 || Dim == 3) && concepts::ConvexPathPrimitive<Prim, Dim> &&
                same_as<T, typename Prim::Scalar>
    JNP_HD JNP_FORCEINLINE static ComposeResult<T, Dim, 2>
    compose(const Enclosure<T, Dim, 2, F> &P, const Box<T, Dim> &X, Interval<T> Y) {
        const auto p = comp::prepare_parts(P, X, Y);
        const auto elemental =
            Prim::template top_coeff<2>(p.r[0], comp::include_center(p.r[0], p.V));
        const auto curve = Prim::path_convex_curve(elemental);
        const auto jet = Prim::template native_jet<2>(p.r[0]);
        auto top = comp::detail::path_coefficients<F, interval::mul_point<T>,
                                                   interval::mul_nonneg<T>, interval::add<T>>(
            p, curve, [](const auto &parts) { return Prim::path_slope(parts.V, parts.U); });
        // With no inherited quadratic the zero anchor can only widen the result.
        if constexpr (F == Form::Taylor) {
            const auto candidate = Prim::template convex_candidate<Dim>(p.a, top, jet.coeffs[1]);
            top = comp::select_narrower<T, Dim, 2>(top, candidate, comp::extents<T, Dim, 2>(X));
        }
        const Enclosure<T, Dim, 2> out{comp::assemble_fixed<T, Dim>(p.r, jet), top};
        return {out, comp::output_range<Prim>(out, X, p.U)};
    }
};

struct Cubic {
    template <class Prim, Scalar T, Form F>
        requires concepts::Primitive<Prim, 3> && same_as<T, typename Prim::Scalar>
    JNP_HD JNP_FORCEINLINE static ComposeResult<T, 1, 3>
    compose(const Enclosure<T, 1, 3, F> &P, const Box<T, 1> &X, Interval<T> Y) {
        using I = Interval<T>;
        const auto p = comp::prepare_parts(P, X, Y);
        const auto curve = Prim::template top_coeff<3>(p.r[0], comp::include_center(p.r[0], p.U));
        const auto jet = Prim::template native_jet<3>(p.r[0]);
        const auto z = X[0];
        const auto a = p.a[0];
        const T g = p.r[1];
        const auto w = interval::add(I::point(p.r[2]), interval::mul(a, z));
        const auto v = interval::add(I::point(g), interval::mul(z, w));
        const auto cross =
            interval::add(interval::mul_point(w, T(2) * g), interval::mul(z, interval::square(w)));
        const auto top = interval::add(interval::add(interval::mul_point(a, jet.coeffs[1]),
                                                     interval::mul_point(cross, jet.coeffs[2])),
                                       interval::mul(curve, interval::cube(v)));
        const Enclosure<T, 1, 3> out{comp::assemble_fixed<T, 1>(p.r, jet), {{top}}};
        return {out, comp::output_range<Prim>(out, X, p.U)};
    }
};

} // namespace jnp::algo
