#pragma once

#include "jnp/primitives/tanh.hpp"

namespace jnp::prim {
namespace detail {

template <Scalar T> struct SigmoidSharpPolicy : TanhSharpPolicy<T> {
    static constexpr T argument_scale = T(0.5);
    static constexpr T image_scale = T(0.5);
};

} // namespace detail

template <Scalar T> struct Sigmoid {
    using Scalar = T;

    template <int Deg> JNP_HD JNP_FORCEINLINE static Jet<T, Deg> native_jet(T c) {
        using Native = math::NativeJax<T>;
        Jet<T, Deg> result{};
        const T e = math::exp(-math::fabs(c));
        const T s = Native::div(c >= T(0) ? T(1) : e, Native::add(e, T(1)));
        result.coeffs[0] = s;
        if constexpr (Deg >= 2) {
            const T q = Native::add(T(1), -s);
            const T slope = Native::mul(s, q);
            result.coeffs[1] = slope;
            if constexpr (Deg >= 3) {
                result.coeffs[2] =
                    Native::mul(Native::add(Native::mul(slope, q), Native::mul(s, -slope)), T(0.5));
            }
        }
        return result;
    }

    template <int Deg> JNP_HD JNP_FORCEINLINE static Interval<T> ratio(T c, T x) {
        constexpr T scale = T(1) / T(1u << (static_cast<u32>(Deg) + 1u));
        const auto r = Tanh<T>::template ratio<Deg>(c * T(0.5), x * T(0.5));
        return {r.lo * scale - tiny_normal<T>(), r.hi * scale + tiny_normal<T>()};
    }

    JNP_HD JNP_FORCEINLINE static Interval<T> scalar_quadratic(T c, Interval<T> dom,
                                                               const Jet<T, 2> &jet) {
        const Jet<T, 2> scaled{{{T(2) * jet.coeffs[0] - T(1), T(4) * jet.coeffs[1]}}};
        const auto bounds =
            Tanh<T>::scalar_quadratic(c / T(2), {dom.lo / T(2), dom.hi / T(2)}, scaled);
        return {bounds.lo / T(8), bounds.hi / T(8)};
    }

    template <int Deg> JNP_HD JNP_FORCEINLINE static Interval<T> top_coeff(T c, Interval<T> dom) {
        constexpr T scale = T(1) / T(1u << (static_cast<u32>(Deg) + 1u));
        const auto r =
            Tanh<T>::template top_coeff<Deg>(c * T(0.5), {dom.lo * T(0.5), dom.hi * T(0.5)});
        return {r.lo * scale - tiny_normal<T>(), r.hi * scale + tiny_normal<T>()};
    }

    JNP_HD JNP_FORCEINLINE static Interval<T> image(Interval<T> dom) {
        return rules::endpoint_image([](T x) { return native_jet<1>(x).coeffs[0]; }, dom);
    }

    JNP_HD JNP_FORCEINLINE static Interval<T> path_slope(Interval<T> v, Interval<T> u) {
        const auto dom = interval::hull(v, u);
        if (!(dom.lo <= dom.hi)) {
            return Interval<T>::nan();
        }
        const auto ratio_fn = [](T c, T x) { return ratio<1>(c, x); };
        constexpr T neighbor = same_as<T, float> ? T(0x1p-149f) : T(0x1p-1074);
        constexpr T pad = T(8) * machine_eps<T>();
        static constexpr rules::TurningPoint<T> turns[] = {
            {-neighbor, neighbor, T(0.25) - pad, T(0.25) + pad},
        };
        return rules::derivative_range(dom.lo, dom.hi, ratio_fn, turns, T(0), T(0.25));
    }

    static constexpr bool sharp_affine_remainder = true;

    JNP_HD JNP_FORCEINLINE static Interval<T> sharp_quadratic(const Prepared<T, 1, 2> &p) {
        return comp::sharp::transfer<detail::SigmoidSharpPolicy<T>>(p);
    }
};

} // namespace jnp::prim
