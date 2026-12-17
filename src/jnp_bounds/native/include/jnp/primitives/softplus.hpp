#pragma once

#include "jnp/composition/sharp.hpp"
#include "jnp/composition/shared_bounds.hpp"
#include "jnp/math/interval.hpp"
#include "jnp/math/native_jax.hpp"
#include "jnp/math/root_finding.hpp"

namespace jnp::prim {
namespace detail {

// Offline minimax fits for the quadratic tails and cubic logarithmic tail.
// The cubic exponential tail uses 1/k! starting at k=4.
template <Scalar T> JNP_HD JNP_FORCEINLINE T softplus_q_exp(T t) {
    if constexpr (same_as<T, float>) {
        constexpr T table[] = {0x1.5555560000000p-3f,  0x1.5555660000000p-5f,
                               0x1.1110fc0000000p-7f,  0x1.6c06880000000p-10f,
                               0x1.a0200a0000000p-13f, 0x1.a83cb20000000p-16f,
                               0x1.74cd5c0000000p-19f};
        return math::horner(t, table);
    } else {
        constexpr T table[] = {0x1.5555555555555p-3,  0x1.5555555555540p-5,  0x1.1111111111168p-7,
                               0x1.6c16c16c1b7e5p-10, 0x1.a01a01a00b550p-13, 0x1.a01a019692736p-16,
                               0x1.71de3a6304fdfp-19, 0x1.27e503ab1ec11p-22, 0x1.ae644cbe3ab49p-26,
                               0x1.1ee6b4a4836e5p-29, 0x1.6125b5ff1199bp-33, 0x1.991409ba78787p-37,
                               0x1.b11017836125dp-41};
        return math::horner(t, table);
    }
}

template <Scalar T> JNP_HD JNP_FORCEINLINE T softplus_q_log(T v) {
    if constexpr (same_as<T, float>) {
        constexpr T table[] = {
            0x1.5555560000000p-2f,  -0x1.fffffa0000000p-3f, 0x1.99998a0000000p-3f,
            -0x1.5557560000000p-3f, 0x1.2498880000000p-3f,  -0x1.ff9e040000000p-4f,
            0x1.c57c9c0000000p-4f,  -0x1.9b8c740000000p-4f, 0x1.86cf8a0000000p-4f,
            -0x1.6c9ada0000000p-4f, 0x1.137f340000000p-4f,  -0x1.09d61c0000000p-5f,
            0x1.cfec6c0000000p-8f};
        return math::horner(v, table);
    } else {
        constexpr T table[] = {0x1.5555555555556p-2,  -0x1.fffffffffffc7p-3, 0x1.999999999952fp-3,
                               -0x1.555555555a3a7p-3, 0x1.24924924cf192p-3,  -0x1.fffffffc75f19p-4,
                               0x1.c71c719d23d66p-4,  -0x1.99999a08e80cfp-4, 0x1.745d1e7889a16p-4,
                               -0x1.555555daae3bap-4, 0x1.3b130b4646a4fp-4,  -0x1.24910308ce748p-4,
                               0x1.11183fbef14f5p-4,  -0x1.001d5a410e926p-4, 0x1.e1c5e95bca98cp-5,
                               -0x1.c503cf0bbc4b6p-5, 0x1.abbc4a079d37bp-5,  -0x1.9e8d6725f49bep-5,
                               0x1.a01d3040ff965p-5,  -0x1.96740dfe553b7p-5, 0x1.579c7182aeb1ap-5,
                               -0x1.c103157f5d264p-6, 0x1.99c3b48cf9c0dp-7,  -0x1.ca262cfa451ddp-9,
                               0x1.d5b9320467497p-12};
        return math::horner(v, table);
    }
}

template <Scalar T> JNP_HD JNP_FORCEINLINE T softplus_cubic_exp(T t) {
    if constexpr (same_as<T, float>) {
        constexpr T table[] = {
            0x1.5555560000000p-5f,  0x1.1111120000000p-7f,  0x1.6c16c20000000p-10f,
            0x1.a01a020000000p-13f, 0x1.a01a020000000p-16f, 0x1.71de3a0000000p-19f,
            0x1.27e4fc0000000p-22f, 0x1.ae64560000000p-26f, 0x1.1eed8e0000000p-29f};
        return math::horner(t, table);
    } else {
        constexpr T table[] = {0x1.5555555555555p-5,  0x1.1111111111111p-7,  0x1.6c16c16c16c17p-10,
                               0x1.a01a01a01a01ap-13, 0x1.a01a01a01a01ap-16, 0x1.71de3a556c734p-19,
                               0x1.27e4fb7789f5cp-22, 0x1.ae64567f544e4p-26, 0x1.1eed8eff8d898p-29,
                               0x1.6124613a86d09p-33, 0x1.93974a8c07c9dp-37, 0x1.ae7f3e733b81fp-41,
                               0x1.ae7f3e733b81fp-45, 0x1.952c77030ad4ap-49, 0x1.6827863b97d97p-53};
        return math::horner(t, table);
    }
}

template <Scalar T> JNP_HD JNP_FORCEINLINE T softplus_cubic_log(T v) {
    if constexpr (same_as<T, float>) {
        constexpr T table[] = {
            -0x1.0000000000000p-2f, 0x1.99999a0000000p-3f,  -0x1.5555540000000p-3f,
            0x1.2492600000000p-3f,  -0x1.0000b20000000p-3f, 0x1.c70ece0000000p-4f,
            -0x1.9933e80000000p-4f, 0x1.7589140000000p-4f,  -0x1.61334a0000000p-4f,
            0x1.3ff2b80000000p-4f,  -0x1.67522a0000000p-5f};
        return math::horner(v, table);
    } else {
        constexpr T table[] = {-0x1.0000000000000p-2, 0x1.999999999999ap-3,  -0x1.5555555555555p-3,
                               0x1.2492492492492p-3,  -0x1.ffffffffffff1p-4, 0x1.c71c71c71c850p-4,
                               -0x1.999999999aba4p-4, 0x1.745d1745c56d9p-4,  -0x1.55555554a2dc3p-4,
                               0x1.3b13b13eab821p-4,  -0x1.2492496410735p-4, 0x1.111110a5be6e6p-4,
                               -0x1.ffffe500c06c6p-5, 0x1.e1e1cf7d180d2p-5,  -0x1.c71fd1d006da7p-5,
                               0x1.af3112c5ea6dfp-5,  -0x1.9960d59a59bd5p-5, 0x1.850c649fa01bap-5,
                               -0x1.75620086e1d3ap-5, 0x1.720da5e2c117dp-5,  -0x1.696c7b12fd722p-5,
                               0x1.16ace9fda80bfp-5,  -0x1.bc4f2a2b4d59ap-7};
        return math::horner(v, table);
    }
}

template <Scalar T> JNP_HD JNP_FORCEINLINE constexpr Interval<T> softplus_turn() {
    if constexpr (same_as<T, float>) {
        return {0x1.5124260000000p+0f, 0x1.51242a0000000p+0f};
    } else {
        return {0x1.5124271980434p+0, 0x1.5124271980436p+0};
    }
}

template <Scalar T> JNP_HD JNP_FORCEINLINE T softplus_secant(T x, T y) {
    const T lo = math::fmin(x, y);
    const T hi = math::fmax(x, y);
    const T al = math::fabs(lo);
    const T ah = math::fabs(hi);
    const T e = math::exp(-math::fmin(al, ah));
    const T m = -math::expm1(-math::fabs(ah - al));
    const T a = e / (T(1) + e * (T(1) - m));
    const T v = a * m;
    const T log_ratio = v != T(0) ? math::log1p(v) / v : T(1);
    T h = hi - lo;
    T scale = T(1);
    if (math::isinf(h)) {
        scale = T(0.5);
        h = hi * scale - lo * scale;
    }
    if (h == T(0)) {
        return (lo >= T(0) ? T(1) : e) / (T(1) + e);
    }
    const T relu = lo >= T(0) ? T(1) : hi <= T(0) ? T(0) : hi * scale / h;
    const T correction = a * (m * scale / h) * log_ratio;
    return al >= ah ? relu + correction : relu - correction;
}

template <Scalar T> struct SoftplusQuadratic {
    T value, budget;
};

template <bool Fast, Scalar T> JNP_HD JNP_FORCEINLINE T softplus_divide(T a, T b) {
    if constexpr (Fast) {
        return math::fast_div(a, b);
    } else {
        return a / b;
    }
}

template <bool Fast, Scalar T>
JNP_HD JNP_FORCEINLINE SoftplusQuadratic<T> softplus_q(T s, T normalizer, T t, T endpoint) {
    if (math::fabs(t) > T(1)) {
        const T z = endpoint - normalizer;
        const T ez = math::exp(-math::fabs(z));
        const T v = z >= T(0) ? (T(1) - s) * ez : ez - s;
        const T delta = math::fmax(z, T(0)) + math::log1p(v);
        return {softplus_divide<Fast>(softplus_divide<Fast>(delta, t) - s, t), T(512)};
    }
    const T a = softplus_q_exp(t);
    const T u = T(1) + t * (T(0.5) + t * a);
    const T atail = t * a;
    const T g = s * u;
    const T v = g * t;
    const T ltail = v * softplus_q_log(v);
    const T w = (T(1) - s) - s * t * (T(0.5) + atail) * (T(1) + u);
    return {softplus_divide<Fast>(s * w, T(2)) + s * atail + g * g * ltail, T(8)};
}

template <Scalar T> struct SoftplusSharpPolicy : comp::sharp::DefaultSharpPolicy<T> {
    struct State {
        T reflect, tail, normalizer;
    };

    JNP_HD JNP_FORCEINLINE static T linear(const State &s, T a) {
        return math::fma(s.reflect * a, s.tail, s.reflect < T(0) ? a : T(0));
    }

    JNP_HD JNP_FORCEINLINE static T ratio(const State &s, T d, T y) {
        return softplus_q<true>(s.tail, s.normalizer, d * s.reflect, y * s.reflect).value;
    }

    JNP_HD JNP_FORCEINLINE static T evaluate(const State &s, T, T a, T h, T t, T d, T y) {
        // The center slot has t = 0 by construction. Its divided difference
        // is S''(c)/2, invariant under reflection of the sigmoid tail.
        const T b = t == T(0) ? (s.tail * (T(1) - s.tail)) * T(0.5) : ratio(s, d, y);
        return math::fma(b * h, h, linear(s, a));
    }

    struct Branch {
        T c, g, a, e;

        JNP_HD JNP_FORCEINLINE T operator()(T t) const {
            const T h = math::fma(a, t, g);
            const T q_prime = math::fma(a, t, h);
            const T reflect = c > T(0) ? T(-1) : T(1);
            const T d = t * (reflect * h);
            const T inv_c = math::fast_div(T(1), T(1) + e);
            constexpr T cutoff = same_as<T, float> ? T(0.125) : T(0x1p-8);
            if (math::fabs(d) <= cutoff) {
                // Expand b and b' through the eighth derivative and cancel the common S''(c).
                const T k = (e * inv_c) * inv_c;
                const T skew = (T(1) - e) * inv_c;
                const T p4 = math::fma(T(-6), k, T(1));
                const T p5 = skew * math::fma(T(-12), k, T(1));
                const T p6 = math::fma(k, math::fma(T(120), k, T(-30)), T(1));
                const T p7 = skew * math::fma(k, math::fma(T(360), k, T(-60)), T(1));
                const T p8 =
                    math::fma(k, math::fma(k, math::fma(T(-5040), k, T(1680)), T(-126)), T(1));
                T b = math::fma(d, math::fast_div(p8, T(40320)), math::fast_div(p7, T(5040)));
                b = math::fma(d, b, math::fast_div(p6, T(720)));
                b = math::fma(d, b, math::fast_div(p5, T(120)));
                b = math::fma(d, b, math::fast_div(p4, T(24)));
                b = math::fma(d, b, math::fast_div(skew, T(6)));
                b = math::fma(d, b, T(0.5));
                T db = math::fma(d, math::fast_div(p8, T(6720)), math::fast_div(p7, T(1008)));
                db = math::fma(d, db, math::fast_div(p6, T(180)));
                db = math::fma(d, db, math::fast_div(p5, T(40)));
                db = math::fma(d, db, math::fast_div(p4, T(12)));
                db = math::fma(d, db, math::fast_div(skew, T(6)));
                const T residual = math::fma(h * (reflect * db), q_prime, a * (T(2) * b));
                return math::copysign(T(1), h) * residual;
            }
            // Cancel the linear tails and scale the residual by |t|*(1+e).
            const T center = -math::fabs(c);
            const T y = math::fma(t, reflect * h, center);
            const T ey = math::exp(-math::fabs(y));
            const T correction = math::log1p((ey - e) * inv_c);
            const T side = y >= T(0) ? -reflect : reflect;
            const T base_slope = y >= T(0) ? inv_c : e * inv_c;
            const T increment = y >= T(0) ? center + correction : correction;
            const T one_plus_e = T(1) + ey;
            const T slope = math::fma(q_prime, ey, (one_plus_e * base_slope) * g);
            return math::copysign(T(1), t) *
                   math::fma(side * t, slope, -T(2) * one_plus_e * increment);
        }
    };

    struct Peak {
        T t, error;
    };

    JNP_HD JNP_FORCEINLINE static Peak maximum(const Branch &p, T lo, T hi, T yl, T yu, bool clip,
                                               const Vec<T, 4> &cuts) {
        const T vertex = math::fast_div(-T(0.5) * p.g, p.a);
        if ((p.g > T(0)) == (p.a > T(0))) {
            lo = math::fmax(lo, vertex);
        } else {
            hi = math::fmin(hi, vertex);
        }
        if (clip) {
            const bool negative = p.g < T(0);
            const T d0 = (negative ? yu : yl) - p.c;
            const T d1 = (negative ? yl : yu) - p.c;
            if (math::fabs(lo * math::fma(p.a, lo, p.g)) > math::fabs(d0)) {
                lo = math::fmax(lo, negative ? cuts[2] : cuts[0]);
            }
            if (math::fabs(hi * math::fma(p.a, hi, p.g)) > math::fabs(d1)) {
                hi = math::fmin(hi, negative ? cuts[0] : cuts[2]);
            }
        }
        // When |q'|² <= 6|a| over the arm, R' cannot change sign.
        const T twice_a = T(2) * p.a;
        const T bmax = math::fmax(math::fabs(math::fma(twice_a, lo, p.g)),
                                  math::fabs(math::fma(twice_a, hi, p.g)));
        if (!(lo < hi && bmax * bmax > T(6) * math::fabs(p.a) && p(lo) > T(0) && p(hi) < T(0))) {
            return {pos_inf<T>(), T(0)};
        }
        const auto bracket = math::bisect<same_as<T, float> ? 15 : 30>(p, lo, hi, true);
        const T l = bracket.lo;
        const T u = bracket.hi;
        const T t = T(0.5) * l + T(0.5) * u;
        const T h =
            math::fmax(math::fabs(math::fma(p.a, l, p.g)), math::fabs(math::fma(p.a, u, p.g)));
        const T extent = math::fmax(math::fabs(l), math::fabs(u));
        const T b = h + math::fabs(p.a) * extent;
        const T radius = math::fmax(t - l, u - t);
        const T da = math::fabs(p.a) * radius;
        const T dh = h * radius;
        const T db = b * radius;
        const T error = T(0.125) * da * da + ((T(2) * da * db + da * dh) * h) * T(0.042) +
                        (h * db) * (h * db) * T(0.011);
        // Only the segment from c to q(z) for z in this bracket enters
        // the derivative bound. Without clipping, bound |q(z)-c| by
        // R (|g| + |a| R) locally instead of forming the full box image.
        T distance = math::fmax(yl, -yu);
        if (!clip) {
            const T speed = interval::add_endpoint<true>(
                math::fabs(p.g), interval::mul_raw<true>(math::fabs(p.a), extent));
            distance = interval::add_endpoint<false>(math::fabs(p.c),
                                                     -interval::mul_raw<true>(extent, speed));
        }
        return {t, error * math::fmin(T(1), T(4) * math::exp(-distance))};
    }

    JNP_HD JNP_FORCEINLINE static void stationary(T c, T g, T al, T au, T lo, T hi, T yl, T yu,
                                                  bool clip, const Vec<T, 4> &,
                                                  const Vec<T, 4> &upper_cuts, T &lower, T &upper,
                                                  State &state) {
        const T e = math::exp(-math::fabs(c));
        Peak peak{pos_inf<T>(), T(0)};
        if (g != T(0)) {
            if (au != T(0)) {
                peak = maximum({c, g, au, e}, lo, hi, yl, yu, clip, upper_cuts);
            } else if (!clip || (yl <= -c && -c <= yu)) {
                peak.t = math::fast_div(-T(2) * c, g);
            }
        }
        lower = pos_inf<T>();
        upper = -pos_inf<T>();
        state = {c > T(0) ? T(-1) : T(1), math::fast_div(e, T(1) + e), math::log1p(e)};
        if (g != T(0) && al != T(0)) {
            const T minimum = math::fast_div(-g, al);
            if (lo <= minimum && minimum <= hi) {
                lower = linear(state, al);
            }
        }
        if (lo <= peak.t && peak.t <= hi) {
            const T h = math::fma(au, peak.t, g);
            const T r = ratio(state, peak.t * h, math::fma(peak.t, h, c));
            upper = math::fma(r * h, h, linear(state, au)) + peak.error;
        }
    }

    JNP_HD JNP_FORCEINLINE static T cap_upper(T g, T au, T upper) {
        return math::fmin(upper, math::fma(T(0.125) * g, g, math::fmax(au, T(0))));
    }
};

// Reflect the negative arm so G, H and the secant increment are nonnegative.
// M and m bound K(s)/s^2. Endpoints of the same ratio at G are blo and bhi.
template <Scalar T>
JNP_HD JNP_FORCEINLINE comp::shared::Rates<T> softplus_rates(T G, T H, T sec, T blo, T bhi, T M,
                                                             T m, T center) {
    const T d = math::fmax(sec, T(0));
    // Reuse K(H) = K(G)+(H-G)*d. An upper estimate of the numerator
    // uses the upper endpoint ratio when forming the stationary point.
    T u = d;
    if (H == 0)
        u = 0;
    else if (G > 0 && M > 0) {
        const T k = math::fmax(T(0), bhi * G * G + (H - G) * d);
        if (H > G && k > M * G * (2 * H - G)) {
            u = math::fmin(d, math::fmax(T(0), d - (M - bhi) * G * G / (H - G)));
        } else {
            const T disc = math::fmax(T(0), H * H - k / M);
            u = math::fmin(d, 2 * k / (H + math::sqrt(disc)));
        }
    }
    const T side = math::fmin(center, blo);
    const T l =
        side > 0 ? math::fmin(d, 2 * m * G / (1 + math::sqrt(math::fmax(T(0), 1 - m / side)))) : d;
    return {u, l};
}

} // namespace detail

template <Scalar T> struct Softplus {
    using Scalar = T;

  private:
    JNP_HD JNP_FORCEINLINE static T native_value(T c) {
        using Native = math::NativeJax<T>;
        return Native::add(math::fmax(c, T(0)), math::log1p(math::exp(-math::fabs(c))));
    }

    JNP_HD JNP_FORCEINLINE static T peak_upper(T c) {
        const T a = math::fabs(c);
        constexpr T small = same_as<T, float> ? T(0x1p-12) : T(0x1p-26);
        if (a <= small) {
            return T(0.125);
        }
        const T value = (math::tanh(a * T(0.5)) / a) * T(0.25);
        constexpr T budget = same_as<T, float> ? T(4) : T(3);
        const T hi = value + (budget * machine_eps<T>()) * value;
        return math::fmin(T(0.125), math::fmax(tiny_normal<T>(), hi));
    }

    JNP_HD JNP_FORCEINLINE static Interval<T> quadratic_curve(T c, Interval<T> dom,
                                                              Interval<T> left, Interval<T> right) {
        const T hi = -c >= dom.hi ? right.hi : -c > dom.lo ? peak_upper(c) : left.hi;
        return {math::fmin(left.lo, right.lo), hi};
    }

    JNP_HD JNP_FORCEINLINE static T derivative_ratio(T x) {
        const T e = math::exp(-math::fabs(x));
        const T s = e / (T(1) + e);
        return -(s * (T(1) - s) / T(6)) * math::tanh(x / T(2));
    }

    JNP_HD JNP_FORCEINLINE static Interval<T> cubic_ratio(T c, T s, T e, T t, T endpoint) {
        const T k = s * (T(1) - s) / T(2);
        T value, pad;
        if (math::fabs(t) > T(0.5)) {
            const auto [q, budget] = detail::softplus_q<false>(s, math::log1p(e), t, endpoint);
            value = (q - k) / t;
            pad = machine_eps<T>() * ((budget + T(4)) * math::fabs(q) + T(4) * math::fabs(k)) /
                  math::fabs(t);
        } else {
            const T a4 = detail::softplus_cubic_exp(t);
            const T a3 = T(0x1.5555555555555p-3) + t * a4;
            const T et = T(0.5) + t * a3;
            const T h = T(1) + t * et;
            const T v = s * t * h;
            const T b4 = detail::softplus_cubic_log(v);
            const T k3 = (k / T(3)) * math::tanh(math::fabs(c) / T(2));
            const T b = -s * (T(2) * a3 + et * et) / T(2);
            const T cc = s * s * et * (h * h + h + T(1)) / T(3);
            const T d = s * s * s * h * h * h * h * b4;
            value = k3 + t * s * (a4 + b + cc + d);
            const T magnitude = math::fabs(a4) + math::fabs(b) + math::fabs(cc) + math::fabs(d);
            const T scale = math::fabs(k3) + math::fabs(t * s) * magnitude;
            constexpr T fitting = same_as<T, float> ? T(2e-11) : T(2e-22);
            pad = (T(24) * machine_eps<T>()) * scale +
                  fitting * math::fabs(t * s * s * s * s * h * h * h * h);
        }
        if (c > T(0)) {
            value = -value;
        }
        pad += T(16) * tiny_normal<T>();
        return {value - pad, value + pad};
    }

  public:
    template <int Deg> JNP_HD JNP_FORCEINLINE static Jet<T, Deg> native_jet(T c) {
        using Native = math::NativeJax<T>;
        Jet<T, Deg> result{};
        const T e = math::exp(-math::fabs(c));
        const T p0 = Native::add(math::fmax(c, T(0)), math::log1p(e));
        result.coeffs[0] = p0;
        if constexpr (Deg >= 2) {
            const T p1 = Native::div(c >= T(0) ? T(1) : e, Native::add(e, T(1)));
            result.coeffs[1] = p1;
            if constexpr (Deg >= 3) {
                result.coeffs[2] = Native::mul(Native::mul(p1, Native::add(T(1), -p1)), T(0.5));
            }
        }
        return result;
    }

    template <int Deg> JNP_HD JNP_FORCEINLINE static Interval<T> ratio(T c, T x) {
        static_assert(Deg >= 1 && Deg <= 3);
        if constexpr (Deg == 1) {
            const T value = detail::softplus_secant(c, x);
            const T pad = (T(8) * machine_eps<T>()) * math::fabs(value) + guard_tiny<T>();
            return {math::fmax(T(0), value - pad), math::fmin(T(1), value + pad)};
        } else {
            const T e = math::exp(-math::fabs(c));
            const T s = e / (T(1) + e);
            const bool reflect = c > T(0);
            const T t = reflect ? -(x - c) : x - c;
            const T endpoint = reflect ? -x : x;
            if constexpr (Deg == 2) {
                const auto [value, k] = detail::softplus_q<false>(s, math::log1p(e), t, endpoint);
                const T pad = k * machine_eps<T>() * math::fabs(value) + guard_tiny<T>();
                return {math::fmax(T(0), value - pad), value + pad};
            } else {
                return cubic_ratio(c, s, e, t, endpoint);
            }
        }
    }

    template <int Deg> JNP_HD JNP_FORCEINLINE static Interval<T> top_coeff(T c, Interval<T> dom) {
        const auto left = ratio<Deg>(c, dom.lo);
        const auto right = ratio<Deg>(c, dom.hi);
        if constexpr (Deg == 1) {
            return {left.lo, right.hi};
        } else if constexpr (Deg == 2) {
            return quadratic_curve(c, dom, left, right);
        } else {
            constexpr auto alpha = detail::softplus_turn<T>();
            if (dom.lo >= -alpha.lo && dom.hi <= alpha.lo) {
                return {right.lo, left.hi};
            }
            if (dom.hi <= -alpha.hi || dom.lo >= alpha.hi) {
                return {left.lo, right.hi};
            }
            const T dl = derivative_ratio(dom.lo);
            const T du = derivative_ratio(dom.hi);
            constexpr T peak = T(0.016037507477489603);
            const T lo = dom.lo <= alpha.hi && dom.hi >= alpha.lo ? -peak : math::fmin(dl, du);
            const T hi = dom.lo <= -alpha.lo && dom.hi >= -alpha.hi ? peak : math::fmax(dl, du);
            const T pl = (T(32) * machine_eps<T>()) * math::fabs(lo) + guard_tiny<T>();
            const T pu = (T(32) * machine_eps<T>()) * math::fabs(hi) + guard_tiny<T>();
            return {lo - pl, hi + pu};
        }
    }

    JNP_HD JNP_FORCEINLINE static Interval<T> image(Interval<T> dom) {
        const T lo = math::nextafter_outward<false>(native_value(dom.lo));
        const T hi = math::nextafter_outward<true>(native_value(dom.hi));
        return {math::fmax(T(0), lo), hi};
    }

    JNP_HD JNP_FORCEINLINE static Interval<T> path_slope(Interval<T> v, Interval<T> u) {
        const T lo = detail::softplus_secant(v.lo, u.lo);
        const T hi = detail::softplus_secant(v.hi, u.hi);
        return {lo < T(0) ? T(0) : lo > T(1) ? T(1) : lo, hi < T(0) ? T(0) : hi > T(1) ? T(1) : hi};
    }

    JNP_HD JNP_FORCEINLINE static Interval<T> path_convex_curve(Interval<T> curve) {
        if (math::isnan(curve.lo) || math::isnan(curve.hi)) {
            return Interval<T>::nan();
        }
        return {math::fmax(T(0), curve.lo), math::fmin(T(0.125), curve.hi)};
    }

    // Factor the cubic as p(1-p) s (q - alpha*s^2). Select the parabola
    // only when its scalar width bound beats both convex path candidates.
    JNP_HD JNP_FORCEINLINE static comp::shared::Bounds<T>
    shared_bounds(T c, T p, Interval<T> v, Interval<T> u, const comp::shared::Input<T> &input) {
        const auto secant = path_slope(v, u);
        const T dl = math::fmax(T(0), p - secant.lo), dr = math::fmax(T(0), secant.hi - p);
        const T gl = c - v.lo, gr = v.hi - c;
        const T alpha = (2 * p - 1) / 6, curvature = p * (1 - p);
        const T extent = math::fabs(input.gx) + math::fabs(input.gy);
        const T square = extent * extent, shift = math::fabs(alpha) * square;
        // Taylor lower bound on the unshifted peak above the center,
        // from the fourth derivative bound 1/8 on the arm opposite the bias.
        const T k = curvature * math::fabs(alpha);
        const T t = math::fmin(alpha > 0 ? gl : gr, 96 * k);
        const T credit = t * (k - t / 192);
        const T same = alpha > 0 ? dr : dl;
        const bool use_parabola = (2 * (dl + dr) + shift * T(.5)) * input.residual_cost(alpha) <=
                                  same * shift + credit * square;
        const T a = use_parabola ? alpha : T(0);
        const auto left = ratio<2>(c, v.lo + a * gl * gl);
        const auto right = ratio<2>(c, v.hi + a * gr * gr);
        const T center = curvature * T(.5);
        if (a != 0) {
            // The center maximizes K(s+a*s^2)/s^2. The minimum occurs
            // at an endpoint or the first return to zero.
            const T l = math::fmax(T(0), 1 - a * gl), r = math::fmax(T(0), 1 + a * gr);
            const T low = math::fmin(center, math::fmin(left.lo * l * l, right.lo * r * r));
            // A Softplus secant is 1/8-Lipschitz in either argument.
            const T step = a * square * T(.125);
            const T minus = math::fmin(p, dl - math::fmin(T(0), step));
            const T plus = math::fmin(1 - p, dr + math::fmax(T(0), step));
            return {a, {low, center}, {minus, minus}, {plus, plus}};
        }
        const auto curve = path_convex_curve(quadratic_curve(c, v, left, right));
        const auto arm = [&](T g, T h, T d, Interval<T> endpoint) {
            return detail::softplus_rates(g, h, d, endpoint.lo, math::fmin(endpoint.hi, curve.hi),
                                          curve.hi, curve.lo, center);
        };
        return {T(0), curve, arm(gl, c - u.lo, dl, left), arm(gr, u.hi - c, dr, right)};
    }

    template <int Dim>
    JNP_HD JNP_FORCEINLINE static Vec<Interval<T>, MonomialBasis<Dim, 2>::n_top>
    convex_candidate(const Vec<Interval<T>, MonomialBasis<Dim, 2>::n_top> &quadratic,
                     const Vec<Interval<T>, MonomialBasis<Dim, 2>::n_top> &base, T slope) {
        static constexpr QuadraticLayout<Dim> layout{};
        Vec<Interval<T>, MonomialBasis<Dim, 2>::n_top> result{};
        const auto coefficient = [&]<usize K>() {
            const auto value = base[K];
            const auto anchor = interval::point_nonneg(quadratic[K], slope);
            if (math::isnan(anchor.lo + anchor.hi) || math::isnan(value.lo + value.hi)) {
                result[K] = Interval<T>::nan();
            } else if constexpr (layout.pair_a[K] == layout.pair_b[K]) {
                result[K] = {math::fmin(anchor.lo, value.hi), value.hi};
            } else {
                result[K] = {math::fmin(anchor.lo, value.lo), math::fmax(anchor.hi, value.hi)};
            }
        };
        [&]<usize... K>(index_sequence<K...>) {
            (coefficient.template operator()<K>(), ...);
        }(make_index_sequence<MonomialBasis<Dim, 2>::n_top>{});
        return result;
    }

    static constexpr bool sharp_affine_remainder = true;

    JNP_HD JNP_FORCEINLINE static Interval<T> sharp_quadratic(const Prepared<T, 1, 2> &p) {
        return comp::sharp::transfer<detail::SoftplusSharpPolicy<T>>(p);
    }
};

} // namespace jnp::prim
