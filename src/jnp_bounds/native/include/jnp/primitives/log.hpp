#pragma once

#include "jnp/composition/centered.hpp"
#include "jnp/composition/sharp.hpp"
#include "jnp/math/native_jax.hpp"
#include "jnp/math/scalar_rules.hpp"

namespace jnp::prim {
namespace detail {

inline constexpr int log_error_budget = 16;

template <Scalar T> JNP_HD JNP_FORCEINLINE constexpr bool log_in_series(T t) {
    return -T(2) / T(3) <= t && t <= T(2);
}

// The atanh tails use 1/(2k + Offset) on |t/(2+t)| <= 1/2.
template <int Offset, Scalar T> JNP_HD JNP_FORCEINLINE T log_atanh_horner(T w) {
    static_assert(Offset == 1 || Offset == 3);
    if constexpr (Offset == 1) {
        if constexpr (same_as<T, float>) {
            constexpr T table[] = {
                0x1.0000000000000p+0f, 0x1.5555560000000p-2f, 0x1.99999a0000000p-3f,
                0x1.24924a0000000p-3f, 0x1.c71c720000000p-4f, 0x1.745d180000000p-4f,
                0x1.3b13b20000000p-4f, 0x1.1111120000000p-4f, 0x1.e1e1e20000000p-5f,
                0x1.af286c0000000p-5f, 0x1.8618620000000p-5f, 0x1.642c860000000p-5f,
                0x1.47ae140000000p-5f, 0x1.2f684c0000000p-5f,
            };
            return math::horner(w, table);
        } else {
            constexpr T table[] = {
                0x1.0000000000000p+0, 0x1.5555555555555p-2, 0x1.999999999999ap-3,
                0x1.2492492492492p-3, 0x1.c71c71c71c71cp-4, 0x1.745d1745d1746p-4,
                0x1.3b13b13b13b14p-4, 0x1.1111111111111p-4, 0x1.e1e1e1e1e1e1ep-5,
                0x1.af286bca1af28p-5, 0x1.8618618618618p-5, 0x1.642c8590b2164p-5,
                0x1.47ae147ae147bp-5, 0x1.2f684bda12f68p-5, 0x1.1a7b9611a7b96p-5,
                0x1.0842108421084p-5, 0x1.f07c1f07c1f08p-6, 0x1.d41d41d41d41dp-6,
                0x1.bacf914c1bad0p-6, 0x1.a41a41a41a41ap-6, 0x1.8f9c18f9c18fap-6,
                0x1.7d05f417d05f4p-6, 0x1.6c16c16c16c17p-6, 0x1.5c9882b931057p-6,
                0x1.4e5e0a72f0539p-6, 0x1.4141414141414p-6, 0x1.3521cfb2b78c1p-6,
                0x1.29e4129e4129ep-6,
            };
            return math::horner(w, table);
        }
    } else {
        if constexpr (same_as<T, float>) {
            constexpr T table[] = {
                0x1.5555560000000p-2f, 0x1.99999a0000000p-3f, 0x1.24924a0000000p-3f,
                0x1.c71c720000000p-4f, 0x1.745d180000000p-4f, 0x1.3b13b20000000p-4f,
                0x1.1111120000000p-4f, 0x1.e1e1e20000000p-5f, 0x1.af286c0000000p-5f,
                0x1.8618620000000p-5f, 0x1.642c860000000p-5f, 0x1.47ae140000000p-5f,
                0x1.2f684c0000000p-5f, 0x1.1a7b960000000p-5f,
            };
            return math::horner(w, table);
        } else {
            constexpr T table[] = {
                0x1.5555555555555p-2, 0x1.999999999999ap-3, 0x1.2492492492492p-3,
                0x1.c71c71c71c71cp-4, 0x1.745d1745d1746p-4, 0x1.3b13b13b13b14p-4,
                0x1.1111111111111p-4, 0x1.e1e1e1e1e1e1ep-5, 0x1.af286bca1af28p-5,
                0x1.8618618618618p-5, 0x1.642c8590b2164p-5, 0x1.47ae147ae147bp-5,
                0x1.2f684bda12f68p-5, 0x1.1a7b9611a7b96p-5, 0x1.0842108421084p-5,
                0x1.f07c1f07c1f08p-6, 0x1.d41d41d41d41dp-6, 0x1.bacf914c1bad0p-6,
                0x1.a41a41a41a41ap-6, 0x1.8f9c18f9c18fap-6, 0x1.7d05f417d05f4p-6,
                0x1.6c16c16c16c17p-6, 0x1.5c9882b931057p-6, 0x1.4e5e0a72f0539p-6,
                0x1.4141414141414p-6, 0x1.3521cfb2b78c1p-6, 0x1.29e4129e4129ep-6,
                0x1.1f7047dc11f70p-6,
            };
            return math::horner(w, table);
        }
    }
}

template <Scalar T> struct LogSeries {
    T m, value;
};

template <int Offset, Scalar T> JNP_HD JNP_FORCEINLINE LogSeries<T> log_atanh_series(T t) {
    const T m = T(1) / (T(2) + t);
    const T s = t * m;
    const T value = log_atanh_horner<Offset>(s * s);
    if constexpr (Offset == 3) {
        return {m, T(2) * (m * m * m) * value};
    } else {
        return {m, value};
    }
}

enum class LogInput { Invalid, Subnormal, Normal };

template <Scalar T> JNP_HD JNP_FORCEINLINE LogInput log_input_kind(T x) {
    using UInt = conditional_t<same_as<T, float>, u32, u64>;
    const auto bits = bit_cast<UInt>(x);
    if (bits == 0 || bits >= bit_cast<UInt>(pos_inf<T>())) {
        return LogInput::Invalid;
    }
    // Integer classification also distinguishes positive subnormals under device FTZ.
    return bits < bit_cast<UInt>(tiny_normal<T>()) ? LogInput::Subnormal : LogInput::Normal;
}

JNP_HD JNP_FORCEINLINE float log_fraction(float x, int &exponent) {
#if defined(__CUDA_ARCH__)
    return ::frexpf(x, &exponent);
#else
    return __builtin_frexpf(x, &exponent);
#endif
}

JNP_HD JNP_FORCEINLINE float log_binary_scale(float x, int exponent) {
#if defined(__CUDA_ARCH__)
    return ::ldexpf(x, exponent);
#else
    return __builtin_ldexpf(x, exponent);
#endif
}

struct LogFloatCuts {
    struct Pair {
        float head, tail;
    };

    JNP_HD JNP_FORCEINLINE static Pair two_sum(float x, float y) {
        const float sum = x + y;
        const float z = sum - x;
        return {sum, (x - (sum - z)) + (y - z)};
    }

    JNP_HD JNP_FORCEINLINE static Pair add(Pair x, Pair y) {
        const auto [h, he] = two_sum(x.head, y.head);
        const auto [l, le] = two_sum(x.tail, y.tail);
        const float e = he + l;
        const float v = h + e;
        const float tail = (e - (v - h)) + le;
        const float r = v + tail;
        return {r, tail - (r - v)};
    }

    JNP_HD JNP_FORCEINLINE static float quotient(Pair n, Pair d) {
        const float inv = math::fast_div(1.f, d.head);
        const float t = n.head * inv;
        return math::fma(inv, math::fma(-t, d.head, n.head) + math::fma(-t, d.tail, n.tail), t);
    }

    JNP_HD JNP_FORCEINLINE static Vec<float, 4> cuts(float c0, float g0, float a0) {
        // Scale ac and g² so the larger product is in [1/4, 1). Preserve both product
        // tails when testing root multiplicity (g²-4ac) and a center root (g²-3ac).
        int ea = 0, ec = 0, eg = 0;
        const float a = log_fraction(a0, ea);
        log_fraction(c0, ec);
        const float g = log_fraction(g0, eg);
        const int ac_exp = ea + ec;
        const int gg_exp = 2 * eg;
        const int k = ac_exp > gg_exp ? ac_exp : gg_exp;
        const float ca = log_binary_scale(c0, ea - k);
        const float gs = log_binary_scale(g0, eg - k);
        const float ac = math::fma(a, ca, 0.f);
        const float gg = math::fma(g, gs, 0.f);
        const float ace = math::fma(a, ca, -ac);
        const float gge = math::fma(g, gs, -gg);
        const auto [d, de] = add({gg, gge}, {-4.f * ac, -4.f * ace});
        if (a * d > 0.f) {
            const float inf = pos_inf<float>();
            return {{inf, inf, inf, inf}};
        }
        const auto [b, be_sum] = two_sum(gg, -2.f * ac);
        const float be = be_sum + math::fma(-2.f, ace, gge);
        const float s = math::sqrt(-ac * d);
        float se = 0.f;
        if (s > 0.f) {
            const float product = math::fma(-ac, d, 0.f);
            const float pe = math::fma(-ac, d, -product) - math::fma(ac, de, ace * d);
            se = math::fast_div(math::fma(-s, s, product) + pe, 2.f * s);
        }
        const auto [n, ne] = add({d, de}, {ac, ace});
        // Use the like-signed sum and Vieta, then correct both quotients with their residuals.
        const auto [q, qe_sum] = two_sum(b, math::copysign(s, b));
        const float qe = qe_sum + (be + math::copysign(1.f, b) * se);
        const float den = math::fma(a, g, 0.f);
        const float t = log_binary_scale(quotient({-q, -qe}, {den, math::fma(a, g, -den)}),
                                         k - ea - eg);
        const float p = math::fma(-g, n, 0.f);
        const float aq = math::fma(a, q, 0.f);
        const float u = log_binary_scale(
            quotient({p, math::fma(-g, n, -p) - g * ne}, {aq, math::fma(a, q, -aq) + a * qe}),
            eg - ea);
        const auto left = interval::outward_step(Interval<float>::point(math::fmin(t, u)));
        const auto right = interval::outward_step(Interval<float>::point(math::fmax(t, u)));
        return {{left.lo, left.hi, right.lo, right.hi}};
    }
};

template <Scalar T> struct LogSharpPolicy : comp::sharp::DefaultSharpPolicy<T> {
    using State = T;

    JNP_HD JNP_FORCEINLINE static bool check_domain(T, T yl, T) { return yl > T(0); }

    JNP_HD JNP_FORCEINLINE static T linear(const State &c, T a) { return math::fast_div(a, c); }

    struct Factors {
        T value, derivative;
    };

    JNP_HD JNP_FORCEINLINE static Factors factors(T c, T delta, T y) {
        const T x = math::fast_div(delta, c);
        const T inverse = math::fast_div(c, y);
        if (log_in_series(x)) {
            const auto [m, tail] = log_atanh_series<3>(x);
            // L2(x) = -1/2 + x L3(x), and L3(x) = m/2 + tail.
            const T third = math::fma(T(1) / T(2), m, tail);
            return {math::fma(x, third, -T(1) / T(2)), math::fma(T(-2), tail, inverse - m)};
        }
        const T b = math::fast_div(math::fast_div(math::log(math::fast_div(y, c)), x) - T(1), x);
        return {b, math::fast_div(math::fma(T(-2), b, -inverse), x)};
    }

    JNP_HD JNP_FORCEINLINE static T ratio(const State &c, T delta, T y) {
        return math::fast_div(math::fast_div(factors(c, delta, y).value, c), c);
    }

    struct Branch {
        T c, g, a;

        JNP_HD JNP_FORCEINLINE T operator()(T t) const {
            const T h = math::fma(a, t, g);
            const auto [b, bp] = factors(c, t * h, math::fma(t, h, c));
            return h * math::fma(math::fast_div(h, c) * math::fma(a, t, h), bp, T(2) * a * b);
        }

        JNP_HD JNP_FORCEINLINE T prime(T t) const {
            const T h = math::fma(a, t, g);
            // q² N'/t², using the reverse second remainder ratio of f' = 1/q.
            return math::fma(g * h, math::fast_div(h, c), -a * math::fma(T(4) * a, t, T(3) * g));
        }

        JNP_HD JNP_FORCEINLINE T offset(T d, T dl, T du, T left, T right, bool near) const {
            if (d == dl) {
                return left;
            }
            if (d == du) {
                return right;
            }
            return comp::sharp::preimages(g, a, d)[near ? 0 : 1];
        }
    };

    JNP_HD JNP_FORCEINLINE static T candidate(Branch p, T lo, T hi, bool upper, T hull) {
        const T t = lo / T(2) + hi / T(2);
        const T radius = math::fmax(t - lo, hi - t);
        const T h = math::fmax(math::fabs(math::fma(p.a, lo, p.g)), math::fabs(math::fma(p.a, hi, p.g)));
        const T twice_a = T(2) * p.a;
        const T slope = math::fmax(math::fabs(math::fma(twice_a, lo, p.g)),
                                   math::fabs(math::fma(twice_a, hi, p.g)));
        const T minimum = math::fmin(p.c, math::fmin(p.c + math::disp(p.g, p.a, lo),
                                                    p.c + math::disp(p.g, p.a, hi)));
        const T inverse = math::fast_div(T(1), minimum);
        const T m2 = inverse * inverse;
        const T m3 = T(2) * m2 * inverse;
        const T m4 = T(6) * m2 * m2;
        const T da = math::fabs(p.a) * radius;
        const T dh = h * radius;
        const T db = slope * radius;
        // A bound on half |R''| times the squared bracket radius covers its stationary value.
        T error = (T(1) / T(2)) * m2 * da * da + ((T(2) * da * db + da * dh) * h) * (m3 * (T(1) / T(6)));
        error += (h * db) * (h * db) * (m4 * (T(1) / T(24)));
        const T ht = math::fma(p.a, t, p.g);
        const T r = ratio(p.c, t * ht, math::fma(t, ht, p.c));
        const T value = math::fma(r * ht, ht, linear(p.c, p.a));
        return upper ? math::fmax(hull, value + error) : math::fmin(hull, value - error);
    }

    JNP_HD JNP_FORCEINLINE static T solve(Branch p, T lo, T hi, bool upper, T hull) {
        if (lo >= hi) {
            return hull;
        }
        const T fl = p(lo);
        const T fu = p(hi);
        if (math::crosses(fl, fu)) {
            const auto bracket = math::bisect<same_as<T, float> ? 15 : 30>(p, lo, hi, fl >= T(0));
            return candidate(p, bracket.lo, bracket.hi, upper, hull);
        }
        if (fl == T(0) || fu == T(0)) {
            const T t = fl == T(0) ? lo : hi;
            return candidate(p, t, t, upper, hull);
        }
        return hull;
    }

    JNP_HD JNP_FORCEINLINE static float search_cuts(Branch p, const Vec<float, 4> &cuts, float lo,
                                                    float hi, bool upper, float hull) {
        for (int i = 0; i < 3 && lo < hi; ++i) {
            const float cut = i == 0 ? cuts[0] : cuts[2];
            float end = i < 2 ? math::clamp(cut, lo, hi) : hi;
            // N=t³R' is monotone between derivative roots and N(0)=0.
            if (lo > 0.f || end < 0.f) {
                hull = solve(p, lo, end, upper, hull);
            }
            lo = end;
            if (i < 2 && cut <= hi) {
                const float right = i == 0 ? cuts[1] : cuts[3];
                if (lo <= right) {
                    end = math::fmin(right, hi);
                    hull = candidate(p, lo, end, upper, hull);
                    lo = end;
                }
            }
        }
        return hull;
    }

    JNP_HD JNP_FORCEINLINE static float analytic_branch(Branch p, float lo, float hi, float yl,
                                                        float yu, bool clip, bool upper) {
        float hull = upper ? -pos_inf<float>() : pos_inf<float>();
        const auto [c, g, a] = p;
        if (a == 0.f || g == 0.f) {
            return hull;
        }
        // Directed bounds can exclude roots of N' without forming the derivative cuts.
        const float at = math::upper_fma(math::fabs(a), math::fmax(-lo, hi), 0.f);
        const bool outside = at < 0.5f * math::fabs(g);
        const float ac_lo = -math::upper_fma(-a, c, 0.f);
        const bool connected = !clip || a < 0.f || outside || math::upper_fma(g, g, -ac_lo) < 0.f;
        const float ac_hi = math::upper_fma(a, c, 0.f);
        const float low = -math::upper_fma(-g, g, math::upper_fma(3.f, ac_hi, 0.f));
        const float high = math::upper_fma(g, g, math::upper_fma(-3.f, ac_lo, 0.f));
        const float constant = -math::upper_fma(-math::fabs(g), math::fmax(low, -high), 0.f);
        const float linear_term = math::fmax(math::upper_fma(g, g, -2.f * ac_lo),
                                             math::upper_fma(-g, g, 2.f * ac_hi));
        if (connected &&
            constant > math::upper_fma(at, math::upper_fma(math::fabs(g), at, 2.f * linear_term), 0.f)) {
            return hull;
        }
        const auto cuts = LogFloatCuts::cuts(c, g, a);
        if (connected && (cuts[1] < lo || hi < cuts[0]) && (cuts[3] < lo || hi < cuts[2])) {
            return hull;
        }

        // Split convex branches at their vertex so cut bands attain their smallest argument
        // at an endpoint. Clipping can leave two pieces.
        float vertex = hi;
        if (clip || a > 0.f) {
            const float v = math::fast_div(-0.5f * g, a);
            vertex = lo < v && v < hi ? v : hi;
        }
        float l = lo;
        float end = vertex;
        while (true) {
            float u = end;
            if (clip && l < u) {
                const float dl = math::disp(g, a, l);
                const float du = math::disp(g, a, u);
                const float lower = yl - c;
                const float higher = yu - c;
                if (math::fmax(math::fmin(dl, du), lower) >= math::fmin(math::fmax(dl, du), higher)) {
                    u = l;
                } else {
                    const bool near = (dl <= du) == (g > 0.f);
                    if (dl < lower || dl > higher) {
                        l = comp::sharp::preimages(g, a, math::clamp(dl, lower, higher))[near ? 0 : 1];
                    }
                    if (du < lower || du > higher) {
                        u = comp::sharp::preimages(g, a, math::clamp(du, lower, higher))[near ? 0 : 1];
                    }
                }
            }
            hull = search_cuts(p, cuts, l, u, upper, hull);
            if (end == hi) {
                return hull;
            }
            l = vertex;
            end = hi;
        }
    }

    JNP_HD JNP_FORCEINLINE static T isolate(Branch p, T lo, T hi, bool upper, T hull) {
        if (lo >= hi) {
            return hull;
        }
        const T fl = p.prime(lo);
        const T fu = p.prime(hi);
        Interval<T> cut{hi, hi};
        if (math::crosses(fl, fu)) {
            const auto prime = [=](T t) { return p.prime(t); };
            cut = math::bisect<30>(prime, lo, hi, fl >= T(0));
            hull = candidate(p, cut.lo, cut.hi, upper, hull);
        }
        hull = solve(p, lo, cut.lo, upper, hull);
        return solve(p, cut.hi, hi, upper, hull);
    }

    JNP_HD JNP_FORCEINLINE static T curvature_branch(Branch p, T lo, T hi, T yl, T yu,
                                                      bool upper) {
        T hull = upper ? -pos_inf<T>() : pos_inf<T>();
        const T vertex = p.a != T(0) ? math::clamp(math::fast_div(-p.g / T(2), p.a), lo, hi) : T(0);
        const T lower_vertex = math::fmin(vertex, T(0));
        const T upper_vertex = math::fmax(vertex, T(0));
        for (int i = 0; i < 3; ++i) {
            const T left = i == 0 ? lo : i == 1 ? lower_vertex : upper_vertex;
            const T right = i == 0 ? lower_vertex : i == 1 ? upper_vertex : hi;
            if (left >= right) {
                continue;
            }
            const T dl = math::disp(p.g, p.a, left);
            const T du = math::disp(p.g, p.a, right);
            const T lower = math::fmax(math::fmin(dl, du), yl - p.c);
            const T end = math::fmin(math::fmax(dl, du), yu - p.c);
            if (lower >= end) {
                continue;
            }
            const bool near = p.a == T(0) || ((dl <= du) == !math::signbit(p.g));
            T cut = end;
            if (p.a > T(0)) {
                const T level = math::fma(-p.g, math::fast_div(p.g, p.a), T(3) * p.c);
                if (lower < level && level < end) {
                    cut = level;
                }
            }
            const T tl = p.offset(lower, dl, du, left, right, near);
            const T tu = p.offset(end, dl, du, left, right, near);
            const T tcut = p.offset(cut, dl, du, left, right, near);
            hull = isolate(p, math::fmin(tl, tu), tcut, upper, hull);
            hull = isolate(p, tcut, math::fmax(tl, tu), upper, hull);
        }
        return hull;
    }

    JNP_HD JNP_FORCEINLINE static void stationary(T c, T g, T al, T au, T lo, T hi, T yl, T yu,
                                                  bool clip, const Vec<T, 4> &,
                                                  const Vec<T, 4> &, T &lower, T &upper, State &state) {
        state = c;
        if constexpr (same_as<T, float>) {
            lower = analytic_branch({c, g, al}, lo, hi, yl, yu, clip, false);
            upper = analytic_branch({c, g, au}, lo, hi, yl, yu, clip, true);
        } else {
            lower = curvature_branch({c, g, al}, lo, hi, yl, yu, false);
            upper = curvature_branch({c, g, au}, lo, hi, yl, yu, true);
        }
    }
};

} // namespace detail

template <Scalar T> struct Log {
    using Scalar = T;
    static constexpr bool secant_is_increasing = false;

    template <int Deg> JNP_HD JNP_FORCEINLINE static Jet<T, Deg> native_jet(T c) {
        static_assert(Deg >= 1 && Deg <= 3);
        using Native = math::NativeJax<T>;
        Jet<T, Deg> result{};
        result.coeffs[0] = math::log(c);
        if constexpr (Deg >= 2) {
            result.coeffs[1] = Native::div(T(1), c);
        }
        if constexpr (Deg == 3) {
            result.coeffs[2] = Native::mul(-Native::div(T(1), Native::mul(c, c)), T(1) / T(2));
        }
        return result;
    }

    JNP_HD JNP_FORCEINLINE static T domain_center(T c, Interval<T> dom) {
        return dom.lo > T(0) ? c : quiet_nan<T>();
    }

    template <int Deg> JNP_HD JNP_FORCEINLINE static Interval<T> ratio(T c, T x) {
        static_assert(Deg >= 1 && Deg <= 3);
        constexpr T inf = pos_inf<T>();
        constexpr Interval<T> sign_only = Deg == 2 ? Interval<T>{-inf, T(0)} : Interval<T>{T(0), inf};
        const auto center_kind = detail::log_input_kind(c);
        const auto x_kind = detail::log_input_kind(x);
        if (center_kind == detail::LogInput::Invalid || x_kind == detail::LogInput::Invalid) {
            return Interval<T>::nan();
        }
        if (center_kind == detail::LogInput::Subnormal || x_kind == detail::LogInput::Subnormal) {
            return sign_only;
        }
        const T input_ratio = x / c;
        const T t = input_ratio - T(1);
        T value, scale;
        if (detail::log_in_series(t)) {
            const auto [m, series] = detail::log_atanh_series<Deg == 1 ? 1 : 3>(t);
            if constexpr (Deg == 1) {
                value = T(2) * m * series;
                scale = value;
            } else if constexpr (Deg == 2) {
                value = t * series - m;
                scale = math::fabs(t) * series + m;
            } else {
                value = m / T(2) + series;
                scale = value;
            }
            for (int k = 0; k < Deg; ++k) {
                value /= c;
                scale /= c;
            }
        } else {
            T log_ratio, log_scale;
            if (input_ratio >= tiny_normal<T>() && input_ratio <= max_finite<T>()) {
                log_ratio = math::log(input_ratio);
                log_scale = math::fabs(log_ratio);
            } else {
                const T lx = math::log(x);
                const T lc = math::log(c);
                log_ratio = lx - lc;
                log_scale = math::fabs(lx) + math::fabs(lc);
            }
            const T delta = x - c;
            const T abs_delta = math::fabs(delta);
            value = log_ratio / delta;
            scale = log_scale / abs_delta;
            if constexpr (Deg >= 2) {
                const T inv = T(1) / c;
                value = (value - inv) / delta;
                scale = (scale + inv) / abs_delta;
                if constexpr (Deg == 3) {
                    const T correction = (inv / delta) * (inv / T(2));
                    value = value / delta + correction;
                    scale = scale / abs_delta + math::fabs(correction);
                }
            }
        }
        if (math::isnan(value)) {
            return sign_only;
        }
        constexpr T budget = T(detail::log_error_budget) * machine_eps<T>();
        if (math::isinf(value)) {
            constexpr T floor = max_finite<T>() * (T(1) - budget);
            return value > T(0) ? Interval<T>{floor, value} : Interval<T>{value, -floor};
        }
        const T pad = budget * scale + guard_tiny<T>();
        return {value - pad, value + pad};
    }

    template <int Deg> JNP_HD JNP_FORCEINLINE static Interval<T> top_coeff(T c, Interval<T> dom) {
        return rules::endpoint_rule(ratio<Deg>(c, dom.lo), ratio<Deg>(c, dom.hi), Deg % 2 == 0);
    }

  private:
    JNP_HD JNP_FORCEINLINE static Interval<T> image_endpoint(T x) {
        using I = Interval<T>;
        const auto delta = interval::add(I::point(x), I::point(T(-1)));
        return interval::normal::mul(ratio<1>(T(1), x), delta);
    }

    struct CenteredHooks {
        static constexpr auto add = interval::normal::add<T>;
        static constexpr auto mul = interval::normal::mul<T>;
        static constexpr auto mul_points = interval::normal::mul_points<T>;
        static constexpr auto mul_point = interval::normal::mul_point<T>;

        JNP_HD JNP_FORCEINLINE static Interval<T> ratios(T c, Interval<T> u, Interval<T>) {
            return Log::template top_coeff<1>(c, u);
        }

        template <int Dim>
        JNP_HD JNP_FORCEINLINE static Interval<T> offset(const Prepared<T, Dim, 2> &p) {
            return p.offset;
        }

        template <int Dim>
        JNP_HD JNP_FORCEINLINE static comp::CenteredTerms<T>
        active_terms(const Prepared<T, Dim, 2> &, T, T, Interval<T> q, Interval<T> a,
                     Interval<T> factor, Interval<T>) {
            return {q, mul(factor, a)};
        }

        template <int Dim>
        JNP_HD JNP_FORCEINLINE static bool valid(const Prepared<T, Dim, 2> &p, T slope,
                                                const Vec<T, MonomialBasis<Dim, 2>::n_fixed> &out_fixed,
                                                Interval<T>) {
            const T c = p.r[0];
            return comp::monotone_fixed_valid(p, slope, out_fixed) && c > T(0) && T(0) < p.U.lo &&
                   p.U.lo <= c && c <= p.U.hi;
        }
    };

  public:
    JNP_HD JNP_FORCEINLINE static Interval<T> image(Interval<T> dom) {
        return {image_endpoint(dom.lo).lo, image_endpoint(dom.hi).hi};
    }

    JNP_HD JNP_FORCEINLINE static bool path_domain_valid(Interval<T> v, Interval<T> u) {
        return v.lo > T(0) && u.lo > T(0);
    }

    template <int Dim>
    JNP_HD JNP_FORCEINLINE static Vec<Interval<T>, MonomialBasis<Dim, 2>::n_top>
    centered_top(const Prepared<T, Dim, 2> &p, Interval<T> curve, T native_slope,
                 const Vec<T, MonomialBasis<Dim, 2>::n_fixed> &out_fixed) {
        return comp::centered_transfer<CenteredHooks>(p, curve, native_slope, out_fixed);
    }

    static constexpr bool sharp_affine_remainder = true;

    JNP_HD JNP_FORCEINLINE static Interval<T> sharp_quadratic(const Prepared<T, 1, 2> &p) {
        return comp::sharp::transfer<detail::LogSharpPolicy<T>>(p);
    }
};

} // namespace jnp::prim
