#pragma once

#include "jnp/composition/sharp.hpp"
#include "jnp/math/root_finding.hpp"

namespace jnp::prim {
namespace detail {

// The exponential tail uses 1/k!. The even coth tail uses B_2k/(2k)!.
template <int Deg, Scalar T, int N>
JNP_HD JNP_FORCEINLINE T exp_horner(T x, const T (&reciprocal_factorials)[N]) {
    // The full table covers all three degree offsets, so each uses N-2 terms.
    constexpr int first = Deg - 1;
    constexpr int last = first + N - 3;
    T value = reciprocal_factorials[last];
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int i = last - 1; i >= first; --i) {
        value = value * x + reciprocal_factorials[i];
    }
    return value;
}

template <int Deg, Scalar T> JNP_HD JNP_FORCEINLINE T exp_series(T x) {
    static_assert(Deg >= 1 && Deg <= 3);
    if constexpr (same_as<T, float>) {
        constexpr T table[] = {
            0x1.0000000000000p+0f, 0x1.0000000000000p-1f, 0x1.5555560000000p-3f,
            0x1.5555560000000p-5f, 0x1.1111120000000p-7f, 0x1.6c16c20000000p-10f,
            0x1.a01a020000000p-13f, 0x1.a01a020000000p-16f, 0x1.71de3a0000000p-19f,
            0x1.27e4fc0000000p-22f, 0x1.ae64560000000p-26f, 0x1.1eed8e0000000p-29f,
            0x1.6124620000000p-33f, 0x1.93974a0000000p-37f, 0x1.ae7f3e0000000p-41f,
        };
        return exp_horner<Deg>(x, table);
    } else {
        constexpr T table[] = {
            0x1.0000000000000p+0, 0x1.0000000000000p-1, 0x1.5555555555555p-3,
            0x1.5555555555555p-5, 0x1.1111111111111p-7, 0x1.6c16c16c16c17p-10,
            0x1.a01a01a01a01ap-13, 0x1.a01a01a01a01ap-16, 0x1.71de3a556c734p-19,
            0x1.27e4fb7789f5cp-22, 0x1.ae64567f544e4p-26, 0x1.1eed8eff8d898p-29,
            0x1.6124613a86d09p-33, 0x1.93974a8c07c9dp-37, 0x1.ae7f3e733b81fp-41,
            0x1.ae7f3e733b81fp-45, 0x1.952c77030ad4ap-49, 0x1.6827863b97d97p-53,
            0x1.2f49b46814157p-57, 0x1.e542ba4020225p-62, 0x1.71b8ef6dcf572p-66,
            0x1.0ce396db7f853p-70,
        };
        return exp_horner<Deg>(x, table);
    }
}

template <Scalar T> JNP_HD JNP_FORCEINLINE T exp_coth_series(T x) {
    if constexpr (same_as<T, float>) {
        constexpr T table[] = {
            0x1.5555560000000p-4f, -0x1.6c16c20000000p-10f, 0x1.1566ac0000000p-15f,
            -0x1.bbd77a0000000p-21f, 0x1.66a8f20000000p-26f, -0x1.22805e0000000p-31f,
            0x1.d6db2c0000000p-37f, -0x1.7da4e20000000p-42f, 0x1.3558720000000p-47f,
            -0x1.f57d960000000p-53f,
        };
        return math::horner(x, table);
    } else {
        constexpr T table[] = {
            0x1.5555555555555p-4, -0x1.6c16c16c16c17p-10, 0x1.1566abc011567p-15,
            -0x1.bbd779334ef0bp-21, 0x1.66a8f2bf70ebep-26, -0x1.22805d644267fp-31,
            0x1.d6db2c4e09162p-37, -0x1.7da4e1f79955cp-42, 0x1.355871d652e9ep-47,
            -0x1.f57d968caacf1p-53, 0x1.967e1f09c376fp-58, -0x1.497d9033a2b5cp-63,
            0x1.0b132d7c6ad06p-68, -0x1.b0f72d59f1c16p-74, 0x1.5ef2da4cca26dp-79,
            -0x1.1c77df96de38bp-84, 0x1.cd299de521b62p-90, -0x1.75cde656574a7p-95,
            0x1.2efe8db3b4adfp-100,
        };
        return math::horner(x, table);
    }
}

template <Scalar T> struct ExpSharpPolicy : comp::sharp::DefaultSharpPolicy<T> {
    using State = T;

    JNP_HD JNP_FORCEINLINE static T linear(const State &c, T a) { return math::exp(c) * a; }

    JNP_HD JNP_FORCEINLINE static T ratio(const State &c, T d, T y) {
        T b;
        T anchor = c;
        if (math::fabs(d) <= T(1)) {
            b = exp_series<2>(d);
        } else {
            const T decay = math::exp(-math::fabs(d));
            const T weight = d > T(0) ? decay : T(1);
            const T inverse = math::fast_div(T(1), d);
            const T secant = (T(1) - decay) * math::fabs(inverse);
            b = (secant - weight) * inverse;
            anchor = math::fmax(c, y);
        }
        const T scale = math::exp(T(0.5) * anchor);
        return (scale * b) * scale;
    }

    struct Residual {
        T g, a;

        JNP_HD JNP_FORCEINLINE T operator()(T t) const {
            const T h = math::fma(a, t, g);
            const T d = t * h;
            if (math::fabs(d) <= T(2)) {
                // Cancel the removable zero using C(d) = ((d/2)coth(d/2)-1)/d².
                return math::fma(T(2) * h, h * exp_coth_series(d * d), a);
            }
            const T at_y = math::fma(t, math::fma(a, t, h), T(-2));
            const T at_c = math::fma(t, g, T(2));
            const T decay = math::exp(-math::fabs(d));
            return d > T(0) ? math::fma(at_c, decay, at_y) : -math::fma(at_y, decay, at_c);
        }
    };

    JNP_HD JNP_FORCEINLINE static void stationary(T c, T g, T al, T au, T lo, T hi, T yl, T yu,
                                                  bool clip, const Vec<T, 4> &,
                                                  const Vec<T, 4> &upper_cuts, T &lower,
                                                  T &upper, State &state) {
        state = c;
        lower = pos_inf<T>();
        upper = -pos_inf<T>();
        if (al != T(0) && g != T(0)) {
            const T minimum = math::fast_div(-g, al);
            if (lo <= minimum && minimum <= hi) {
                lower = linear(c, al);
            }
        }
        // The possible maximum for a concave quadratic is on its increasing arm.
        if (au >= T(0) || g == T(0)) {
            return;
        }
        T l = g > T(0) ? lo : -hi;
        T u = g > T(0) ? hi : -lo;
        const T slope = math::fabs(g);
        u = math::fmin(u, math::fast_div(T(-0.5) * slope, au));
        if (clip) {
            const T reflect = math::copysign(T(1), g);
            if (l * math::fma(au, l, slope) < yl - c) {
                l = reflect * upper_cuts[0];
            }
            if (u * math::fma(au, u, slope) > yu - c) {
                u = reflect * upper_cuts[2];
            }
        }
        if (!(l < u)) {
            return;
        }
        const Residual residual{slope, au};
        const T fl = residual(l);
        const T fu = residual(u);
        if (!(fl >= T(0) && fu <= T(0))) {
            return;
        }
        if (fl == T(0)) {
            u = l;
        } else if (fu == T(0)) {
            l = u;
        } else {
            const auto bracket = math::bisect<same_as<T, float> ? 15 : 30>(residual, l, u, true);
            l = bracket.lo;
            u = bracket.hi;
        }
        const T t = T(0.5) * l + T(0.5) * u;
        T h = math::fma(au, t, slope);
        const T d = t * h;
        if (math::fabs(d) <= T(4)) {
            // Two doublings of E2 keep the series evaluation at |d/4| <= 1.
            T x = T(0.25) * d;
            T b = exp_series<2>(x);
            for (int i = 0; i < 2; ++i) {
                const T e1 = math::fma(x, b, T(1));
                b = math::fma(T(0.25) * e1, e1, T(0.5) * b);
                x *= T(2);
            }
            const T square = math::upper_fma(h, h, T(0));
            upper = math::upper_fma(math::exp(c), math::upper_fma(square, b, au), T(0));
        } else {
            const T decay = math::exp(-math::fabs(d));
            const T weight = d > T(0) ? decay : T(1);
            const T gt = slope * t;
            const T change = math::copysign(T(1) - decay, d);
            const T remainder = math::fma(-weight, gt, change) - weight * math::fma(slope, t, -gt);
            const T scale = math::exp(T(0.5) * math::fmax(c, math::fma(t, h, c)));
            upper = math::fast_div(remainder * scale, t) * math::fast_div(scale, t);
        }
        // Bound half |R''| times the squared distance to the farther bracket endpoint.
        const T radius = math::fmax(t - l, u - t);
        h = math::fma(au, l, slope);
        const T da = -au * radius;
        const T dh = h * radius;
        const T db = math::fma(T(2) * au, l, slope) * radius;
        const T bound = math::exp(math::fmax(c, math::fma(u, math::fma(au, u, slope), c)));
        T error = T(0.5) * da * da + ((T(2) * da * db + da * dh) * h) * T(0x1.5555555555555p-3);
        error += (h * db) * (h * db) * T(0x1.5555555555555p-5);
        upper = math::fma(bound, error, upper);
    }
};

} // namespace detail

template <Scalar T> struct Exp {
    using Scalar = T;
    static constexpr bool secant_is_increasing = true;

    JNP_HD JNP_FORCEINLINE static bool path_domain_valid(Interval<T>, Interval<T>) { return true; }

    template <int Deg> JNP_HD JNP_FORCEINLINE static Jet<T, Deg> native_jet(T c) {
        Jet<T, Deg> result{};
        const T e = math::exp(c);
        result.coeffs[0] = e;
        if constexpr (Deg >= 2) {
            result.coeffs[1] = e;
        }
        if constexpr (Deg >= 3) {
            result.coeffs[2] = e / T(2);
        }
        return result;
    }

    template <int Deg> JNP_HD JNP_FORCEINLINE static Interval<T> ratio(T c, T x) {
        const T t = x - c;
        T anchor = c;
        T factor, scale;
        if (math::fabs(t) <= T(1)) {
            factor = detail::exp_series<Deg>(t);
            scale = detail::exp_series<Deg>(math::fabs(t));
        } else if (t < T(0)) {
            factor = math::expm1(t) / t;
            scale = factor;
            for (int k = 0; k < Deg - 1; ++k) {
                const T inv = k == 0 ? T(1) : T(0.5);
                factor = (factor - inv) / t;
                scale = (scale + inv) / -t;
            }
        } else {
            const T m = math::exp(-t);
            factor = -math::expm1(-t) / t;
            scale = factor;
            for (int k = 0; k < Deg - 1; ++k) {
                const T inv = k == 0 ? T(1) : T(0.5);
                factor = (factor - m * inv) / t;
                scale = (scale + m * inv) / t;
            }
            anchor = x;
        }
        const T h = math::exp(anchor / T(2));
        const T value = (h * factor) * h;
        if (math::isnan(value)) {
            return {T(0), pos_inf<T>()};
        }
        if (math::isinf(value)) {
            constexpr T floor = max_finite<T>() * (T(1) - T(8) * machine_eps<T>());
            return {floor, value};
        }
        const T pad = (T(8) * machine_eps<T>()) * (scale / factor) * value + guard_tiny<T>();
        return {math::fmax(value - pad, T(0)), value + pad};
    }

    template <int Deg>
    JNP_HD JNP_FORCEINLINE static Interval<T> top_coeff(T c, Interval<T> dom) {
        return {ratio<Deg>(c, dom.lo).lo, ratio<Deg>(c, dom.hi).hi};
    }

    JNP_HD JNP_FORCEINLINE static Interval<T> image(Interval<T> dom) {
        return {ratio<1>(dom.lo, dom.lo).lo, ratio<1>(dom.hi, dom.hi).hi};
    }

    static constexpr bool sharp_affine_remainder = true;

    JNP_HD JNP_FORCEINLINE static Interval<T> sharp_quadratic(const Prepared<T, 1, 2> &p) {
        return comp::sharp::transfer<detail::ExpSharpPolicy<T>>(p);
    }
};

} // namespace jnp::prim
