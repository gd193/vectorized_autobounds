#pragma once

#include "jnp/composition/parts.hpp"
#include "jnp/math/root_finding.hpp"

namespace jnp::comp::sharp {

template <Scalar T> JNP_HD JNP_FORCEINLINE Vec<T, 2> preimages(T g, T a, T delta) {
    const T inf = pos_inf<T>();
    if (a == T(0)) {
        return {{g == T(0) ? inf : math::fast_div(delta, g), inf}};
    }
    if (delta == T(0)) {
        return {{T(0), math::fast_div(-g, a)}};
    }
    const T discriminant = math::fma(T(4) * a, delta, g * g);
    if (discriminant < T(0)) {
        return {{inf, inf}};
    }
    // Compute the far root from like-signed terms and recover the near root by Vieta.
    const T q = T(0.5) * (g + math::copysign(math::sqrt(discriminant), g));
    return {{math::fast_div(delta, q), math::fast_div(-q, a)}};
}

template <Scalar T> struct SharpResult {
    T lo;
    T hi;
};

template <Scalar T> struct DefaultSharpPolicy {
    static constexpr T argument_scale = T(1);
    static constexpr T image_scale = T(1);
    static constexpr int bands = 1;
    static constexpr bool increasing = true;

    JNP_HD JNP_FORCEINLINE static T cap_upper(T, T, T upper) { return upper; }
};

namespace detail {

template <class Policy, class T>
concept DomainRestricted = requires(T x) { Policy::check_domain(x, x, x); };

template <Scalar T> struct Band {
    T lo;
    T hi;
    bool rises;
};

template <class Policy, int Index, Scalar T>
JNP_HD JNP_FORCEINLINE Band<T> band_limits(T c, T yl, T yu) {
    if constexpr (requires { Policy::partition(c, yl, yu, Index); }) {
        const auto [lo, hi, rises] = Policy::partition(c, yl, yu, Index);
        return {lo, hi, rises};
    } else {
        static_assert(Policy::bands == 1, "Multiple sharp bands require a partition");
        return {yl, yu, Policy::increasing};
    }
}

template <class Policy, Scalar T>
JNP_HD JNP_FORCEINLINE T coefficient(const typename Policy::State &state, T g, T a, T h, T t,
                                     T delta, T y) {
    if constexpr (requires {
                      { Policy::evaluate(state, g, a, h, t, delta, y) } -> same_as<T>;
                  }) {
        return Policy::evaluate(state, g, a, h, t, delta, y);
    } else {
        return math::fma(Policy::ratio(state, delta, y) * h, h, Policy::linear(state, a));
    }
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Vec<T, 4> clip_cuts(T g, T a, T c, T yl, T yu) {
    const auto lower = preimages(g, a, yl - c);
    const auto upper = preimages(g, a, yu - c);
    return {{lower[0], lower[1], upper[0], upper[1]}};
}

template <class Policy, Scalar T>
JNP_HD JNP_FORCEINLINE SharpResult<T> candidate_hull(T c, T g, T al, T au, T lo, T hi, T yl, T yu,
                                                     bool clip, bool rises) {
    const T inf = pos_inf<T>();
    const Vec<T, 4> unset{{inf, inf, inf, inf}};
    const auto lower_cuts = clip ? clip_cuts(g, al, c, yl, yu) : unset;
    const auto upper_cuts = clip ? clip_cuts(g, au, c, yl, yu) : unset;
    const T amin = rises ? al : au;
    const T amax = rises ? au : al;
    const auto low_cuts = rises ? lower_cuts : upper_cuts;
    const auto high_cuts = rises ? upper_cuts : lower_cuts;
    SharpResult<T> result{inf, -inf};
    typename Policy::State state{};
    Policy::stationary(c, g, amin, amax, lo, hi, yl, yu, clip, low_cuts, high_cuts, result.lo,
                       result.hi, state);

    // Stream center limits, box endpoints, clip cuts and stationary points of clipped branches.
    const auto visit = [&]<usize Index>() {
        constexpr usize slot = Index / 2;
        constexpr bool upper_argument = Index % 2 != 0;
        constexpr bool cut = slot >= 3 && slot < 7;
        constexpr bool low_level = slot < 5;
        if constexpr (slot >= 3) {
            if (!clip) {
                return;
            }
        }

        T a = upper_argument ? au : al;
        T t = T(0);
        T level = upper_argument ? yu : yl;
        bool constant = slot == 7;
        bool active = !constant || g != T(0);
        if constexpr (slot == 0) {
            // At a domain boundary keep the one-sided test even without a level cut.
            active = (!DomainRestricted<Policy, T> && !clip) ||
                     math::center_limit(g, a, al, au, lo, hi, yl, yu, c);
        } else if constexpr (slot < 3) {
            t = slot == 1 ? lo : hi;
            active = t != T(0);
            if (clip) {
                const T dl = yl - c;
                const T du = yu - c;
                const T ql = math::disp(g, al, t);
                const T qu = math::disp(g, au, t);
                active = active && ql <= du && qu >= dl;
                constant = upper_argument ? qu > du : ql < dl;
            }
        } else if constexpr (cut) {
            constexpr int index = (low_level ? 0 : 2) + (slot % 2 == 0 ? 1 : 0);
            const auto &cuts = upper_argument ? upper_cuts : lower_cuts;
            t = cuts[index];
            level = low_level ? yl : yu;
            active = t != T(0);
        }

        if (!(active && lo <= t && t <= hi)) {
            return;
        }
        T h = math::fma(a, t, g);
        T delta = t * h;
        T y = math::fma(t, h, c);
        if (constant || cut) {
            delta = level - c;
            y = level;
        }
        if constexpr (slot == 7) {
            // Critical offset of the coefficient on a constant clipped level.
            const T ratio = Policy::ratio(state, delta, y);
            const T slope = Policy::linear(state, T(1));
            t = math::fast_div((T(2) * delta) * math::fma(delta, ratio, slope), slope * g);
            if (!math::check_constant_level(g, al, au, lo, hi, delta, t)) {
                return;
            }
        }
        if (constant || cut) {
            const T inverse = math::fast_div(T(1), t);
            h = delta * inverse;
            if (constant) {
                a = (math::fma(-t, g, delta) * inverse) * inverse;
            }
        }
        const T bound = coefficient<Policy>(state, g, a, h, t, delta, y);
        const bool upper_bound = upper_argument == rises;
        // An opposite-branch cut contributes to both sides of the hull.
        if (upper_bound || (cut && low_level != rises)) {
            result.hi = math::fmax(result.hi, bound);
        }
        if (!upper_bound || (cut && low_level == rises)) {
            result.lo = math::fmin(result.lo, bound);
        }
    };
    [&]<usize... I>(index_sequence<I...>) {
        (visit.template operator()<I>(), ...);
    }(make_index_sequence<16>{});
    return result;
}

} // namespace detail

template <class Policy, Scalar T>
JNP_HD JNP_FORCEINLINE Interval<T> transfer(const Prepared<T, 1, 2> &p) {
    const auto [lo, hi] = p.X[0];
    const auto [al, au] = p.a[0];
    const auto [yl, yu] = p.U;
    const T c = p.r[0];
    // q(0) = c for every a. Only an effective restriction can exclude c.
    // Avoid depending on the natural range when neither the policy nor
    // the caller needs it (e.g. exp with no clipping or image output).
    constexpr bool full_line = !detail::DomainRestricted<Policy, T> && Policy::bands == 1;
    const auto limits = full_line ? p.restriction : p.U;
    if (!(al <= au && lo <= T(0) && T(0) <= hi && limits.lo <= c && c <= limits.hi)) {
        return Interval<T>::nan();
    }
    const bool clip = !p.restriction.is_unconstrained();
    constexpr T scale = Policy::argument_scale;
    const T center = c * scale;
    const T g = p.r[1] * scale;
    const T lower = yl * scale;
    const T upper = yu * scale;
    const T a_lower = al * scale;
    const T a_upper = au * scale;
    if constexpr (detail::DomainRestricted<Policy, T>) {
        if (!Policy::check_domain(center, lower, upper)) {
            return Interval<T>::nan();
        }
    }

    SharpResult<T> result{pos_inf<T>(), -pos_inf<T>()};
    const auto accumulate = [&]<usize Index>() {
        const auto [bl, bu, rises] = detail::band_limits<Policy, Index>(center, lower, upper);
        // A single band covers the entire admitted interval. Only a
        // partition can create empty bands or additional level cuts.
        if (full_line || bl <= bu) {
            const bool restricted = clip || (!full_line && (bl > lower || bu < upper));
            const auto band = detail::candidate_hull<Policy>(center, g, a_lower, a_upper, lo, hi,
                                                             bl, bu, restricted, rises);
            result.lo = math::fmin(result.lo, band.lo);
            result.hi = math::fmax(result.hi, band.hi);
        }
    };
    [&]<usize... I>(index_sequence<I...>) {
        (accumulate.template operator()<I>(), ...);
    }(make_index_sequence<Policy::bands>{});
    constexpr T gain = Policy::image_scale;
    return {gain * result.lo, gain * Policy::cap_upper(g, a_upper, result.hi)};
}

} // namespace jnp::comp::sharp

namespace jnp::algo {

struct SharpScalar {
    template <class Prim, Scalar T, Form F>
        requires concepts::SharpScalarPrimitive<Prim> && same_as<T, typename Prim::Scalar>
    JNP_HD JNP_FORCEINLINE static ComposeResult<T, 1, 2>
    compose(const Enclosure<T, 1, 2, F> &P, const Box<T, 1> &X, Interval<T> Y) {
        const auto p = comp::prepare_parts(P, X, Y);
        constexpr bool derivative_image =
            requires { requires Prim::template uses_derivative_image<2>; };
        if constexpr (F == Form::Affine && !derivative_image) {
            return comp::affine_quadratic<Prim>(p);
        } else {
            const auto jet = Prim::template native_jet<2>(p.r[0]);
            const Enclosure<T, 1, 2> out{comp::assemble_fixed<T, 1>(p.r, jet),
                                         {{Prim::sharp_quadratic(p)}}};
            return {out, comp::output_range<Prim>(out, X, p.U)};
        }
    }
};

} // namespace jnp::algo
