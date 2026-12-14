#pragma once

#include "jnp/math/coth.hpp"
#include "jnp/composition/sharp.hpp"
#include "jnp/math/native_jax.hpp"
#include "jnp/math/quadratic_extrema.hpp"
#include "jnp/math/scalar_rules.hpp"

namespace jnp::prim {
namespace detail {

template <Scalar T> struct TanhSeries {
    T p, a, g;
};

template <Scalar T> JNP_HD JNP_FORCEINLINE TanhSeries<T> tanh_series(T t) {
    // (tanh(t) - t) / t³ has coefficients 4^k (4^k - 1) B_2k / (2k)! for k >= 2.
    const T z = t * t;
    T p;
    if constexpr (same_as<T, float>) {
        constexpr T table[] = {
            -0x1.555556p-2f, 0x1.111112p-3f, -0x1.ba1ba2p-5f, 0x1.664f48p-6f,
            -0x1.226e36p-7f, 0x1.d6d3d0p-9f, -0x1.7da364p-10f, 0x1.355824p-11f,
            -0x1.f57d78p-13f,
        };
        p = math::horner(z, table);
    } else {
        constexpr T table[] = {
            -0x1.5555555555555p-2, 0x1.1111111111111p-3, -0x1.ba1ba1ba1ba1cp-5,
            0x1.664f4882c10fap-6, -0x1.226e355e6c23dp-7, 0x1.d6d3d0e157de0p-9,
            -0x1.7da36452b75e3p-10, 0x1.3558248036744p-11, -0x1.f57d7734d1664p-13,
            0x1.967e18afcafadp-14, -0x1.497d8eea25259p-15, 0x1.0b132d39a6050p-16,
            -0x1.b0f72d3ee24e9p-18, 0x1.5ef2da474e5b7p-19, -0x1.1c77df95c1c0dp-20,
            0x1.cd299de4ae6bbp-22, -0x1.75cde6563fed9p-23,
        };
        p = math::horner(z, table);
    }
    const T a = t * p;
    return {p, a, T(1) + t * a};
}

// Factored first and second divided differences for the nonnegative
// center orientation. SiLU uses the same addition formula at half scale.
template <Scalar T> struct TanhDifferences {
    T factor, first, second, scale;
};

template <Scalar T> JNP_HD JNP_FORCEINLINE TanhDifferences<T> tanh_differences(T v, T slope, T t) {
    const auto series = tanh_series(t);
    const T g = series.g;
    const T factor = slope * math::fast_reciprocal(math::fma(v, t * g, T(1)));
    return {factor, g, math::fma(-v, g, series.a), math::fabs(series.a) + v * g};
}

template <Scalar T> struct TanhChange {
    T numerator, weight, denominator;
};

template <Scalar T>
JNP_HD JNP_FORCEINLINE TanhChange<T> tanh_change(T c, T x, T t, T q) {
    const T e = math::exp(T(-2) * math::fabs(x));
    const bool same_tail = (c <= T(0)) == (x <= T(0));
    return {math::copysign(-math::expm1(T(-2) * math::fabs(t)), t),
            same_tail ? math::fmax(q, e) : T(1), (T(1) + e) * (T(1) + q)};
}

template <Scalar T> JNP_HD JNP_FORCEINLINE T tanh_coth_derivative(T z) {
    // Derivative of d*C(d), where C(d) is math::exp_coth_series(d*d).
    if constexpr (same_as<T, float>) {
        constexpr T table[] = {
            0x1.555556p-4f, -0x1.111112p-8f, 0x1.5ac056p-13f, -0x1.845c8ap-18f,
            0x1.937e12p-23f, -0x1.8f7080p-28f, 0x1.7e9214p-33f, -0x1.65ca94p-38f,
            0x1.48adf8p-43f, -0x1.29c292p-48f,
        };
        return math::horner(z, table);
    } else {
        constexpr T table[] = {
            0x1.5555555555555p-4, -0x1.1111111111111p-8, 0x1.5ac056b015ac0p-13,
            -0x1.845c8a0ce5129p-18, 0x1.937e11175f095p-23, -0x1.8f708069db4efp-28,
            0x1.7e9213ff67620p-33, -0x1.65ca93d81fc07p-38, 0x1.48adf8f3b8187p-43,
            -0x1.29c29163856afp-48, 0x1.0ac2c45e68461p-53, -0x1.d9a47f4a39e55p-59,
            0x1.a14df71266e5ap-64, -0x1.6d508e43e3fb3p-69, 0x1.3e0c15d597333p-74,
            -0x1.1394209a2746fp-79, 0x1.db92ead44ac3dp-85, -0x1.98d933ee6f796p-90,
            0x1.5e5653d7c8e92p-95,
        };
        return math::horner(z, table);
    }
}

// The stationary search uses sigmoid coordinates internally: tanh(x) = 2 sigmoid(2x) - 1.
template <Scalar T> struct TanhSharpPolicy : comp::sharp::DefaultSharpPolicy<T> {
    static constexpr int steps = same_as<T, float> ? 15 : 30;

    struct State {
        T c, e, k, p;
    };

    JNP_HD JNP_FORCEINLINE static T linear(const State &s, T a) { return s.p * (T(4) * a); }

    JNP_HD JNP_FORCEINLINE static T ratio(const State &s, T delta, T y) {
        const T d = T(2) * delta;
        if (math::fabs(d) <= T(1)) {
            const T x = delta;
            const auto series = tanh_series(x);
            return T(4) * s.p * math::fast_div(math::fma(s.k, series.g, series.a),
                                                math::fma(-s.k, x * series.g, T(1)));
        }
        const auto [numerator, weight, denominator] = tanh_change(s.c * T(0.5), y, delta, s.e);
        const bool same_tail = (s.c <= T(0)) == (y <= T(0));
        const T relative = same_tail ? math::exp(math::fmin(s.c <= T(0) ? -d : d, T(0))) : s.e;
        const T dc = T(1) + s.e;
        const T inverse = math::fast_div(T(1), d);
        const T secant = math::fast_div(numerator, denominator) * inverse;
        return T(8) * ((secant - math::fast_div(relative, dc * dc)) * inverse) * weight;
    }

    JNP_HD JNP_FORCEINLINE static T coefficient(const State &s, T g, T a, T h, T t, T d, T y) {
        const T sign_c = s.c <= T(0) ? T(1) : T(-1);
        if (math::fabs(d) > T(1)) {
            const T sign_y = y <= T(0) ? T(1) : T(-1);
            const T ey = math::exp(-math::fabs(y));
            const T factor = math::fma(sign_c * g, t, T(1)) + s.e;
            const T tail = sign_y * math::fast_div(ey, T(1) + ey);
            const T remainder =
                sign_c == sign_y ? math::fma(-sign_c * s.p, factor, tail)
                                 : math::fma(-sign_c * s.p, factor, T(0.5) * (sign_c - sign_y)) + tail;
            return math::fast_div(math::fast_div(remainder, t), t);
        }
        const T x = T(0.5) * d;
        const auto series = tanh_series(x);
        const T den = math::fma(-s.k, x * series.g, T(1));
        const T half_g = T(0.5) * g;
        T base = math::fma(sign_c * half_g, a * t, math::fma(sign_c * half_g, g, a));
        base = math::fma(math::fabs(s.k), base, a * math::fast_div(T(2) * s.e, T(1) + s.e));
        const T near = math::fma(series.a, math::fma(s.k * (half_g * h), x, (T(0.5) * h) * h), base);
        return s.p * math::fast_div(near, den);
    }

    JNP_HD JNP_FORCEINLINE static T evaluate(const State &s, T g, T a, T h, T t, T d, T y) {
        return T(2) * coefficient(s, T(2) * g, T(2) * a, T(2) * h, t, T(2) * d, T(2) * y);
    }

    JNP_HD JNP_FORCEINLINE static T tangent(T c, T e, T y, T w) {
        return math::fma(-e * (c - y), T(1) + w, (T(1) + e) * math::fma(-e, w, T(1)));
    }

    struct Separator {
        State s;

        JNP_HD JNP_FORCEINLINE T operator()(T y) const {
            const T w = math::exp(y);
            const T b = tangent(s.c, s.e, y, w);
            if (b <= T(0)) {
                return T(1);
            }
            const T dc = T(1) + s.e;
            const T dy = T(1) + w;
            const T dp = math::fma(-math::exp(y + s.c), dc * dc, dy * dy);
            const T left = dp * dp * math::fma((s.c - y) * s.e, dp, b * dy);
            const T right = (T(2) * b) * b * ((dc * dc) * math::fma(-w, w, T(1)));
            const T argument = y + T(2) * s.c;
            const T scale = math::exp(-math::fabs(argument));
            return argument > T(0) ? left * scale - right : math::fma(-right, scale, left);
        }
    };

    struct Branch {
        State s;
        T g, a;

        JNP_HD JNP_FORCEINLINE T operator()(T t) const {
            const T h = math::fma(a, t, g);
            const T d = t * h;
            const T slope = math::fma(a, t, h);
            if (math::fabs(d) <= T(2)) {
                const T z = d * d;
                const T b = math::fma(-d, math::exp_coth_series(z), T(0.5) * s.k);
                return math::fma(h, math::fma(g, b * b, -slope * tanh_coth_derivative(z)),
                                 T(2) * a * b);
            }

            // Remove the common exponential scale in the sigmoid tails.
            const T y = math::fma(t, h, s.c);
            const T ey = math::exp(-math::fabs(y));
            const T decay = math::exp(-math::fabs(d));
            T rc = s.e;
            T ry = ey;
            if ((s.c <= T(0)) == (y <= T(0))) {
                const bool toward_zero = (s.c <= T(0)) == (d > T(0));
                rc = toward_zero ? decay : T(1);
                ry = toward_zero ? T(1) : decay;
            }
            const T dc = T(1) + s.e;
            const T dy = T(1) + ey;
            const T slopes = math::fma(slope * ry, dc * dc, (g * rc) * (dy * dy));
            return math::fma(math::copysign(T(1), d) * t, slopes,
                             (T(2) * (decay - T(1))) * (dc * dy));
        }
    };

    JNP_HD JNP_FORCEINLINE static T candidate(const Branch &p, T l, T u, T direction) {
        const T t = T(0.5) * l + T(0.5) * u;
        T h = math::fma(p.a, t, p.g);
        const T d = t * h;
        const T c = p.s.c;
        const T ec = p.s.e;
        const T dc = T(1) + ec;
        T value;
        if (math::fabs(d) <= T(4)) {
            const T v = T(0.5) * d;
            const T small = math::exp_coth_series(v * v);
            const T cd = math::fma(T(0.25), small,
                                   math::fast_div(T(0.0625), math::fma(v * v, small, T(1))));
            const T sign_c = math::copysign(T(1), -c);
            const T half_g = T(0.5) * p.g * sign_c;
            T base = math::fma(half_g, p.a * t, math::fma(half_g, p.g, p.a));
            base = math::fma(math::fabs(p.s.k), base, p.a * math::fast_div(T(2) * ec, dc));
            const T factor = math::upper_fma(-direction * p.g * h, d * cd, direction * base);
            const T x = sign_c * d;
            const T delta = math::expm1(x);
            const T dy = math::fma(ec, delta, dc);
            const T secant = math::fast_div(ec * (x == T(0) ? T(1) : math::fast_div(delta, x)), dc * dy);
            value = math::upper_fma(secant, factor, T(0));
        } else {
            const T y = math::fma(t, h, c);
            const T ey = math::exp(-math::fabs(y));
            const T sign = c <= T(0) ? direction : -direction;
            const T change = sign * ((c <= T(0)) == (y <= T(0)) ? ey - ec
                                                                : math::fma(-ec, ey, T(1)));
            const T gt = p.g * t;
            const T base = math::fma(-direction * ec, gt, change) -
                           direction * ec * math::fma(p.g, t, -gt);
            const T numerator = math::upper_fma(ec, change, math::fma(-direction * ey, ec * gt, base));
            const T abs_t = math::fabs(t);
            value = math::fast_div(math::fast_div(math::fast_div(numerator, dc * dc * (T(1) + ey)),
                                                   abs_t), abs_t);
        }
        if (l == u) {
            return value;
        }

        // Bound half |R''| over the bracket times the squared radius.
        const T radius = math::fmax(t - l, u - t);
        h = math::fmax(math::fabs(math::fma(p.a, l, p.g)), math::fabs(math::fma(p.a, u, p.g)));
        const T twice_a = T(2) * p.a;
        const T slope = math::fmax(math::fabs(math::fma(twice_a, l, p.g)),
                                   math::fabs(math::fma(twice_a, u, p.g)));
        const T da = p.a * radius;
        const T dh = h * radius;
        const T db = slope * radius;
        const T yl = c + math::disp(p.g, p.a, l);
        const T yu = c + math::disp(p.g, p.a, u);
        const T distance = math::fmax(math::fmin(c, math::fmin(yl, yu)),
                                      -math::fmax(c, math::fmax(yl, yu)));
        const T scale = math::fmin(T(0.25), math::exp(-distance));
        T error = T(0.5) * da * da + ((T(2) * da * db + da * dh) * h) * (T(1) / T(6));
        error += (h * db) * (h * db) * (T(1) / T(24));
        return math::fma(scale, error, value);
    }

    JNP_HD JNP_FORCEINLINE static T branch(State s, T g, T a, T lo, T hi, T yl, T direction,
                                            bool clip, const Vec<T, 4> &cuts) {
        const Branch residual{s, g, a};
        const bool quadratic = a != T(0);
        const T v = quadratic ? math::fast_div(T(-0.5) * g, a) : -pos_inf<T>();
        const T dv = quadratic ? v * (T(0.5) * g) : -pos_inf<T>();
        const T m = s.c + dv;
        if (g == T(0)) {
            hi = math::fmax(-lo, hi);
            lo = T(0);
        }

        T bound = -pos_inf<T>();
        if (quadratic && g != T(0)) {
            const T t = math::fast_div(-g, a);
            if (lo <= t && t <= hi) {
                bound = direction * (s.p * a);
            }
        }
        if (g == T(0) && (!quadratic || s.c >= T(0))) {
            return bound;
        }

        const T reflected = T(-2) * s.c;
        bool low_vertex = false;
        bool zero_vertex = false;
        bool pair = false;
        if (s.c > T(0) && quadratic && m < -s.c) {
            const T b = tangent(s.c, s.e, m, math::exp(m));
            low_vertex = b <= T(0);
            zero_vertex = b == T(0);
            pair = b > T(0);
        }
        if (zero_vertex && lo <= v && v <= hi && (!clip || yl <= m)) {
            bound = math::fmax(bound, candidate(residual, v, v, direction));
        }

        T left_end = v;
        T right_start = v;
        if (clip) {
            if (quadratic) {
                lo = math::fmax(lo, cuts[3]);
            }
            hi = math::fmin(hi, cuts[2]);
            // Near tangency a rounded negative discriminant can leave both arms searchable.
            if (yl - s.c > dv && math::isfinite(cuts[0])) {
                left_end = math::fmin(v, cuts[1]);
                right_start = math::fmax(v, cuts[0]);
            }
        }

        // The reflected level either starts the left root pair or splits
        // the right arm. Compute its preimages once before visiting the arms.
        const bool split_right = s.c <= T(0) || low_vertex || !quadratic;
        const auto reflected_cuts = math::quadratic_preimages(g, a, reflected);
        T left_start = lo;
        T right_end = hi;
        right_start = math::fmax(lo, right_start);
        if (pair) {
            left_start = math::fmax(lo, reflected_cuts[1]);
        } else if (split_right) {
            if (direction > T(0)) {
                right_end = math::fmin(hi, reflected_cuts[0]);
            } else {
                right_start = math::fmax(right_start, reflected_cuts[0]);
            }
        }
        for (int arm = 0; arm < 2; ++arm) {
            const bool left = arm == 0;
            T l = left ? left_start : right_start;
            T u = left ? math::fmin(hi, left_end) : right_end;
            if (!(l < u && (!left || s.c < T(0) || low_vertex || pair))) {
                continue;
            }

            if (left && pair) {
                // A separator between the reflected argument and the vertex splits a root pair.
                const auto [sl, su] =
                    math::bisect<steps>(Separator{s}, T(-2) * s.c - T(5), -s.c, true);
                const T before = math::clamp(
                    math::quadratic_preimages(g, a, math::clamp(su - s.c, dv, reflected))[1], l, u);
                const T after = math::clamp(
                    math::quadratic_preimages(g, a, math::clamp(sl - s.c, dv, reflected))[1], l, u);
                if (before < after) {
                    bound = math::fmax(bound, candidate(residual, before, after, direction));
                }
                if (direction > T(0)) {
                    l = after;
                } else {
                    u = before;
                }
            }
            if (l < u) {
                const T fl = zero_vertex && !left && l == v ? T(-1) : residual(l);
                const T fu = zero_vertex && left && u == v ? T(1) : residual(u);
                const T hl = direction * math::fma(a, l, g);
                const T hu = direction * math::fma(a, u, g);
                const bool rising = fl < T(0) && fu > T(0) && math::fmin(hl, hu) <= T(0);
                const bool falling = fl > T(0) && fu < T(0) && math::fmax(hl, hu) >= T(0);
                if (fl == T(0) || fu == T(0)) {
                    const T t = fl == T(0) ? l : u;
                    bound = math::fmax(bound, candidate(residual, t, t, direction));
                } else if (rising || falling) {
                    const auto bracket = math::bisect<steps>(residual, l, u, fl >= T(0));
                    bound = math::fmax(bound, candidate(residual, bracket.lo, bracket.hi, direction));
                }
            }
        }
        return bound;
    }

    JNP_HD JNP_FORCEINLINE static T directed_branch(const State &state, T g, T a, T lo, T hi,
                                                     T yl, T yu, T direction, bool clip,
                                                     const Vec<T, 4> &cuts) {
        const T flip = a < T(0) ? T(-1) : T(1);
        // Preserve the sign bit at zero slope so the same preimage folds onto the positive arm.
        const T offset_sign = math::copysign(T(1), g * flip);
        const bool reverse = offset_sign < T(0);
        const State normalized{state.c * flip, state.e, state.k * flip, state.p};
        const Vec<T, 4> normalized_cuts =
            a < T(0) ? Vec<T, 4>{{offset_sign * cuts[2], offset_sign * cuts[3],
                                  offset_sign * cuts[0], offset_sign * cuts[1]}}
                     : Vec<T, 4>{{offset_sign * cuts[0], offset_sign * cuts[1],
                                  offset_sign * cuts[2], offset_sign * cuts[3]}};
        return branch(normalized, math::fabs(g), math::fabs(a), reverse ? -hi : lo,
                      reverse ? -lo : hi, a < T(0) ? -yu : yl, direction * flip, clip, normalized_cuts);
    }

    JNP_HD JNP_FORCEINLINE static void stationary(T c, T g, T al, T au, T lo, T hi, T yl, T yu,
                                                  bool clip, const Vec<T, 4> &lower_cuts,
                                                  const Vec<T, 4> &upper_cuts, T &lower,
                                                  T &upper, State &state) {
        c *= T(2);
        g *= T(2);
        al *= T(2);
        au *= T(2);
        yl *= T(2);
        yu *= T(2);
        const T e = math::exp(-math::fabs(c));
        const T den = T(1) + e;
        state = {c, e, math::copysign(math::fast_div(T(1) - e, den), -c),
                 math::fast_div(e, den * den)};
        lower = T(-2) * directed_branch(state, g, al, lo, hi, yl, yu, T(-1), clip, lower_cuts);
        upper = T(2) * directed_branch(state, g, au, lo, hi, yl, yu, T(1), clip, upper_cuts);
    }
};

} // namespace detail

template <Scalar T> struct Tanh {
    using Scalar = T;

  private:
    struct Center {
        T value, slope, q;
    };

    template <bool Fast = false> JNP_HD JNP_FORCEINLINE static Center center(T c) {
        const T q = math::exp(T(2) * c);
        const T den = T(1) + q;
        if constexpr (Fast) {
            const T inv = math::fast_reciprocal(den);
            return {math::expm1(T(2) * c) * inv, T(4) * q * inv * inv, q};
        }
        return {math::expm1(T(2) * c) / den, T(4) * q / (den * den), q};
    }

    JNP_HD JNP_FORCEINLINE static T second(T x) {
        const auto s = center(-math::fabs(x));
        return x > T(0) ? s.value * s.slope : -s.value * s.slope;
    }

    JNP_HD JNP_FORCEINLINE static Vec<T, 2> third(T x) {
        const auto s = center(-math::fabs(x));
        const T term = T(3) * s.value * s.value;
        return {{s.slope * (term - T(1)) / T(3), s.slope * (term + T(1)) / T(3)}};
    }

    JNP_HD JNP_FORCEINLINE static constexpr Interval<T> alpha() {
        if constexpr (same_as<T, float>) {
            return {0x1.512426p-1f, 0x1.51242ap-1f};
        } else {
            return {0x1.5124271980434p-1, 0x1.5124271980436p-1};
        }
    }

    JNP_HD JNP_FORCEINLINE static constexpr Interval<T> beta() {
        if constexpr (same_as<T, float>) {
            return {0x1.256e64p+0f, 0x1.256e68p+0f};
        } else {
            return {0x1.256e66a48a3b5p+0, 0x1.256e66a48a3b7p+0};
        }
    }

    // For c >= 0 approximate T(c) in log(1+c), and the exponentially
    // small correction to 1+exp(2c)-c for the opposite contact T(-c).
    JNP_HD JNP_FORCEINLINE static T positive_contact(T z) {
        if constexpr (same_as<T, float>) {
            constexpr T p[] = {-0.7532745f, -2.3828099f, -3.650053f,
                               -5.088429f,  -1.7347709f, -1.2349159f};
            constexpr T q[] = {1.0f, 1.5057478f, 3.1527343f, 1.8439608f, 0.89729255f, 0.101403f};
            return rules::contact_ratio(z, p, q);
        } else {
            constexpr T p[] = {-0.7532733072416863, -3.0569138830596296, -7.897730400282797,
                               -17.628783121914793, -25.8104523900762,   -33.33030961575899,
                               -29.9459922663098,   -18.838413702896695, -8.149786527291788,
                               -1.9976833583958984, -0.12602229381016894};
            constexpr T q[] = {1.0,
                               2.40071401854298,
                               7.308190215631093,
                               12.319895115243286,
                               18.02999591189807,
                               19.45077227061986,
                               14.543346931539952,
                               7.1977628790122425,
                               2.052998556307996,
                               0.20151325971676828,
                               -0.013506201717351307};
            return rules::contact_ratio(z, p, q);
        }
    }

    JNP_HD JNP_FORCEINLINE static T negative_correction(T z) {
        if constexpr (same_as<T, float>) {
            constexpr T p[] = {0.0063943546f, -0.044113092f, 0.11297218f, -0.12500395f,
                               0.05002048f};
            constexpr T q[] = {1.0f, 1.3328022f, 2.1003213f, 1.274012f, 0.3660222f};
            return rules::contact_ratio(z, p, q);
        } else {
            constexpr T p[] = {0.006362844830117453, -0.06260615929646783, 0.2766209048134105,
                               -0.7202339548015655,  1.2174748370474322,   -1.3850834039973754,
                               1.0600259497206193,   -0.5259472742203375,  0.1534172455431051,
                               -0.02003098987324003};
            constexpr T q[] = {1.0,
                               -1.5760544723121828,
                               3.4364868234510713,
                               -2.835624063168921,
                               2.92631880215712,
                               -1.1311939581572699,
                               0.7673652830401869,
                               -0.05361050237478784,
                               0.05766106030472356,
                               0.004131205650359669};
            return rules::contact_ratio(z, p, q);
        }
    }

    JNP_HD JNP_FORCEINLINE static Interval<T> scalar_ratio(T c, T x, Center s) {
        const T t = x - c;
        if (math::fabs(t) <= T(0.5)) {
            const auto d = detail::tanh_differences(-s.value, s.slope, t);
            const T value = d.factor * d.second;
            const T scale = d.factor * d.scale;
            const T pad = (T(8) * machine_eps<T>()) * scale + guard_tiny<T>();
            return {value - pad, value + pad};
        }
        // Outside the series window, same-side exponentials differ by
        // at least a factor e. Across zero use their product instead.
        const T e = math::exp(T(-2) * math::fabs(x));
        const T numerator = x < T(0) ? math::fma(s.q, e, T(-1)) : s.q - e;
        const T change = T(2) * numerator * math::fast_reciprocal((T(1) + s.q) * (T(1) + e));
        return rules::far_quadratic(change, s.slope, t, math::fabs(change), T(8));
    }

    JNP_HD JNP_FORCEINLINE static T minimum(T c) {
        const T h = math::log(T(1) + c);
        if (c <= T(32)) {
            return positive_contact(h * T(4.0 / 7.0) - T(1));
        }
        // In the saturated tail tanh(c)=1 and sech²(c)=0 to working
        // precision. Solve x + log(c-x-1)/2 = 0 from x=-log(1+c)/2.
        const T x = -h / T(2);
        const T d = (c - T(1)) - x;
        const T inv = T(0.5) * math::fast_reciprocal(d);
        const T step = (h - math::log(d)) * T(0.5) * math::fast_reciprocal(T(1) - inv);
        return (x + step) + (step * inv) * (step * inv);
    }

  public:
    template <int Deg> JNP_HD JNP_FORCEINLINE static Jet<T, Deg> native_jet(T c) {
        using Native = math::NativeJax<T>;
        Jet<T, Deg> result{};
        const T y = Native::tanh(c);
        result.coeffs[0] = y;
        if constexpr (Deg >= 2) {
            const T a = Native::add(T(1), y);
            const T q = Native::add(T(1), -y);
            const T slope = Native::mul(a, q);
            result.coeffs[1] = slope;
            if constexpr (Deg >= 3) {
                result.coeffs[2] =
                    Native::mul(Native::add(Native::mul(slope, q), Native::mul(a, -slope)), T(0.5));
            }
        }
        return result;
    }

    template <int Deg> JNP_HD JNP_FORCEINLINE static Interval<T> ratio(T c, T x) {
        static_assert(Deg >= 1 && Deg <= 3);
        const bool flip = c > T(0);
        if (flip) {
            c = -c;
            x = -x;
        }
        const T t = x - c;
        const auto [y, slope, q] = center(c);
        T value, scale;
        if (math::fabs(t) <= T(0.5)) {
            const auto [p, a, g] = detail::tanh_series(t);
            const T den = T(1) + y * (t * g);
            if constexpr (Deg == 1) {
                value = slope * g / den;
                scale = value;
            } else if constexpr (Deg == 2) {
                value = slope * (a - y * g) / den;
                scale = slope * (math::fabs(a) + math::fabs(y) * g) / den;
            } else {
                value = slope * (p * (T(1) - y * t) + y * y * g) / den;
                scale = slope * (math::fabs(p) * (T(1) + math::fabs(y * t)) + y * y * g) / den;
            }
        } else {
            const auto [numerator, weight, den] = detail::tanh_change(c, x, t, q);
            const T secant = ((T(2) * numerator * weight) / den) / t;
            value = secant;
            scale = math::fabs(secant);
            if constexpr (Deg >= 2) {
                value = (secant - slope) / t;
                scale = (scale + slope) / math::fabs(t);
                if constexpr (Deg == 3) {
                    value = (value + y * slope) / t;
                    scale = (scale + math::fabs(y) * slope) / math::fabs(t);
                }
            }
        }
        if constexpr (Deg == 2) {
            value = flip ? -value : value;
        }
        const T pad = (T(8) * machine_eps<T>()) * scale + guard_tiny<T>();
        if constexpr (Deg == 1) {
            return {math::fmax(T(0), value - pad), math::fmin(T(1), value + pad)};
        } else {
            return {value - pad, value + pad};
        }
    }

    JNP_HD JNP_FORCEINLINE static Interval<T> scalar_quadratic(T c, Interval<T> dom,
                                                               const Jet<T, 2> &jet) {
        // Fold by odd symmetry. In this orientation the minimum is
        // to the right of -c, the maximum to its left.
        const bool flip = c < T(0);
        const T l = flip ? -dom.hi : dom.lo;
        const T r = flip ? -dom.lo : dom.hi;
        c = math::fabs(c);
        const auto s = center<true>(-c);
        constexpr T tau = T(1.6061152988027673640881414510424961);
        const T a = math::clamp(c == T(0) ? tau : minimum(c), l, r);
        T b = l;
        if (l < -c) {
            const T correction = c < T(1.4) ? negative_correction(c * T(10.0 / 7.0) - T(1)) : T(0);
            b = math::fmax(l,
                           c == T(0) ? -tau : (c - T(1)) - math::fast_div(T(1), s.q) + correction);
        }
        const rules::JetDifference<T> delta{-s.value - (flip ? -jet.coeffs[0] : jet.coeffs[0]),
                                            s.slope - jet.coeffs[1]};
        const auto at = [&](T x) { return delta.include(scalar_ratio(c, x, s), x - c); };
        // Left of the maximum R increases from zero, while R(c) <= 0.
        // Thus a is the clipped minimum and b suffices on the left.
        // Only a clipped maximum can lose to the right endpoint.
        // If both contacts clip to l, evaluate r in the second slot.
        auto bounds = interval::hull(at(a), at(a == b ? r : b));
        if (a != b && a < r && b == l) {
            bounds = interval::hull(bounds, at(r));
        }
        return flip ? Interval<T>{-bounds.hi, -bounds.lo} : bounds;
    }

    template <int Deg>
    JNP_HD JNP_FORCEINLINE static Interval<T> top_coeff(T c, Interval<T> dom) {
        const auto [lo, hi] = dom;
        const auto left = ratio<Deg>(c, lo);
        const auto right = ratio<Deg>(c, hi);
        if constexpr (Deg == 1) {
            if (hi <= T(0) || lo >= T(0)) {
                return rules::endpoint_rule(left, right, hi <= T(0));
            }
            return {math::fmin(math::fmin(left.lo, right.lo), ratio<1>(c, c).lo), T(1)};
        } else if constexpr (Deg == 2) {
            constexpr auto turn = alpha();
            if (hi <= -turn.hi || lo >= turn.hi) {
                return rules::endpoint_rule(left, right, true);
            }
            if (lo >= -turn.lo && hi <= turn.lo) {
                return rules::endpoint_rule(left, right, false);
            }
            const T dl = second(lo);
            const T du = second(hi);
            constexpr T peak = same_as<T, float> ? T(0x1.8a2346p-2f) : T(0x1.8a2345cc04426p-2);
            const T lower = lo <= turn.hi && hi >= turn.lo ? -peak : math::fmin(dl, du);
            const T upper = lo <= -turn.lo && hi >= -turn.hi ? peak : math::fmax(dl, du);
            const T pad = T(32) * machine_eps<T>();
            return {lower - (pad * math::fabs(lower) + guard_tiny<T>()),
                    upper + (pad * math::fabs(upper) + guard_tiny<T>())};
        } else {
            constexpr auto turn = beta();
            if (hi <= -turn.hi || (lo >= T(0) && hi <= turn.lo)) {
                return rules::endpoint_rule(left, right, true);
            }
            if ((lo >= -turn.lo && hi <= T(0)) || lo >= turn.hi) {
                return rules::endpoint_rule(left, right, false);
            }
            const auto dl = third(lo);
            const auto du = third(hi);
            const T lower = lo <= T(0) && hi >= T(0) ? -T(1) / T(3) : math::fmin(dl[0], du[0]);
            const bool peak = (lo <= turn.hi && hi >= turn.lo) ||
                              (lo <= -turn.lo && hi >= -turn.hi);
            const T upper = peak ? T(1) / T(9) : math::fmax(dl[0], du[0]);
            const T magnitude = math::fmax(dl[1], du[1]);
            const T pad = T(32) * machine_eps<T>();
            return {lower - (pad * math::fmax(math::fabs(lower), magnitude) + guard_tiny<T>()),
                    upper + (pad * math::fmax(math::fabs(upper), magnitude) + guard_tiny<T>())};
        }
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
        constexpr T pad = T(32) * machine_eps<T>();
        static constexpr rules::TurningPoint<T> turns[] = {
            {-neighbor, neighbor, T(1) - pad, T(1) + pad},
        };
        return rules::derivative_range(dom.lo, dom.hi, ratio_fn, turns, T(0), T(1));
    }

    static constexpr bool sharp_affine_remainder = true;

    JNP_HD JNP_FORCEINLINE static Interval<T> sharp_quadratic(const Prepared<T, 1, 2> &p) {
        return comp::sharp::transfer<detail::TanhSharpPolicy<T>>(p);
    }
};

} // namespace jnp::prim
