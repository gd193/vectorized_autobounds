#pragma once

#include "jnp/composition/gate_search.hpp"
#include "jnp/math/quadratic_extrema.hpp"
#include "jnp/primitives/sigmoid.hpp"

namespace jnp::prim {
namespace detail {

template <Scalar T> struct SwishTurns {
    rules::SlopeExtremaParams<T> slope;
    rules::TurningPoint<T> first[2], second[3], third[4];
    Interval<T> minimum;
};

// Stationary arguments from high-precision roots of successive derivatives of x*sigmoid(x).
template <Scalar T> JNP_HD JNP_FORCEINLINE constexpr SwishTurns<T> swish_turns() {
    if constexpr (same_as<T, float>) {
        return {
            {0x1.331e24p+1f, 0x1.331e22p+1f, 0x1.331e26p+1f, -0x1.98f184p-4f, 0x1.198f58p+0f},
            {{-0x1.331e26p+1f, -0x1.331e22p+1f, -0x1.98f184p-4f, -0x1.98f0b8p-4f},
             {0x1.331e22p+1f, 0x1.331e26p+1f, 0x1.198eccp+0f, 0x1.198f58p+0f}},
            {{-0x1.b7c9a6p+1f, -0x1.b7c9a2p+1f, -0x1.2e675ap-6f, -0x1.2e66c2p-6f},
             {-0x1p-149f, 0x1p-149f, 0x1.ffff8p-3f, 0x1.00004p-2f},
             {0x1.b7c9a2p+1f, 0x1.b7c9a6p+1f, -0x1.2e675ap-6f, -0x1.2e66c2p-6f}},
            {{-0x1.1b7898p+2f, -0x1.1b7894p+2f, -0x1.2ed3e2p-9f, -0x1.2ed34ap-9f},
             {-0x1.082e6cp+0f, -0x1.082e68p+0f, 0x1.a4c4d6p-5f, 0x1.a4c5aap-5f},
             {0x1.082e68p+0f, 0x1.082e6cp+0f, -0x1.a4c5aap-5f, -0x1.a4c4d6p-5f},
             {0x1.1b7894p+2f, 0x1.1b7898p+2f, 0x1.2ed34ap-9f, 0x1.2ed3e2p-9f}},
            {-0x1.474976p+0f, -0x1.474972p+0f},
        };
    } else {
        return {
            {0x1.331e23ad9de11p+1, 0x1.331e23ad9de10p+1, 0x1.331e23ad9de12p+1,
             -0x1.98f11d6cef0bep-4, 0x1.198f11d6cef2cp+0},
            {{-0x1.331e23ad9de12p+1, -0x1.331e23ad9de10p+1, -0x1.98f11d6cef0bep-4, -0x1.98f11d6cef058p-4},
             {0x1.331e23ad9de10p+1, 0x1.331e23ad9de12p+1, 0x1.198f11d6ceee6p+0, 0x1.198f11d6cef2cp+0}},
            {{-0x1.b7c9a33ebea65p+1, -0x1.b7c9a33ebea63p+1, -0x1.2e670d34ab0f2p-6, -0x1.2e670d34ab0a6p-6},
             {-0x1p-1074, 0x1p-1074, 0x1.fffffffffffc0p-3, 0x1.0000000000020p-2},
             {0x1.b7c9a33ebea63p+1, 0x1.b7c9a33ebea65p+1, -0x1.2e670d34ab0f2p-6, -0x1.2e670d34ab0a6p-6}},
            {{-0x1.1b78967fcc118p+2, -0x1.1b78967fcc116p+2, -0x1.2ed3965bf5e86p-9, -0x1.2ed3965bf5e3ap-9},
             {-0x1.082e6a534935fp+0, -0x1.082e6a534935dp+0, 0x1.a4c53f3dbf400p-5, 0x1.a4c53f3dbf46ap-5},
             {0x1.082e6a534935dp+0, 0x1.082e6a534935fp+0, -0x1.a4c53f3dbf46ap-5, -0x1.a4c53f3dbf400p-5},
             {0x1.1b78967fcc116p+2, 0x1.1b78967fcc118p+2, 0x1.2ed3965bf5e3ap-9, 0x1.2ed3965bf5e86p-9}},
            {-0x1.474973c84120dp+0, -0x1.474973c84120bp+0},
        };
    }
}

template <Scalar T>
inline constexpr T swish_beta = same_as<T, float> ? T(0x1.b7c9a4p+1f) : T(0x1.b7c9a33ebea64p+1);

template <Scalar T> struct SwishContact {
    static constexpr T beta = swish_beta<T>;
    // Split the pole downwards so c > threshold tests the real branch.
    static constexpr T threshold = same_as<T, float> ? T(1.2784644f) : T(1.2784645427610737);
    static constexpr T threshold_low =
        same_as<T, float> ? T(1.06230004e-07f) : T(1.0946994183093437e-16);
    static constexpr T contact_scale = T(2);
    JNP_HD JNP_FORCEINLINE static rules::GateTail<T> tail_density(T x) {
        const T e = math::exp(-x);
        const T inv = math::fast_reciprocal(T(1) + e);
        return {e * inv, e * inv * inv};
    }

    JNP_HD JNP_FORCEINLINE static T tail_scale(T, T value) { return T(12) * value; }

    JNP_HD JNP_FORCEINLINE static bool near(T, T t) { return math::fabs(t) <= T(1); }

    JNP_HD JNP_FORCEINLINE static Interval<T> near_ratio(T c, T x, rules::GateTail<T> tail) {
        // R = sigma[x,c] + c sigma[x,c,c] with one shared denominator.
        const auto d = tanh_differences(T(1) - T(2) * tail.q, tail.p, (x - c) / T(2));
        const T value = d.factor * math::fma(c / T(2), d.second, d.first);
        const T scale = d.factor * (d.first + (c / T(2)) * d.scale);
        const T pad = (T(12) * machine_eps<T>()) * scale + guard_tiny<T>();
        return {value - pad, value + pad};
    }

    JNP_HD JNP_FORCEINLINE static T centered_gate(T c) {
        return math::tanh(c / T(2)) / T(2);
    }

    JNP_HD JNP_FORCEINLINE static T product(T z) {
        if constexpr (same_as<T, float>) {
            constexpr T p[] = {4.6492248f, -1.3399191f, -11.259549f, 4.726599f, 14.426108f,
                               -4.024082f, -5.815332f,  2.682269f,   3.8311424f};
            constexpr T q[] = {1.0f,        -0.34487137f, -1.6759057f, 1.2076902f, 1.794709f,
                               -0.9082425f, -0.06763856f, 0.8451161f,  1.2295055f};
            return rules::contact_ratio(z, p, q);
        } else {
            constexpr T p[] = {
                4.649254142000757,  -1.0362122116713541, -35.300726621951334, 9.6161030694504,
                123.62790286839777, -36.14407738335482,  -259.4355573131678,  75.69548483172765,
                357.94574102793734, -98.03647301369037,  -335.5402070554107,  81.08988157248606,
                213.20091935334133, -41.927586760609294, -88.21284780202558,  12.404196455884602,
                21.45206306031348,  -1.4774163278625676, -2.173651743429806};
            constexpr T q[] = {1.0,
                               -0.27941504308437404,
                               -6.8498141293926516,
                               2.5942312066901256,
                               21.44785296549816,
                               -9.625876006061091,
                               -39.64611483561467,
                               19.85161015210096,
                               47.25071630584215,
                               -25.312681770138592,
                               -37.21820914492353,
                               20.649625472872014,
                               19.065152065415713,
                               -10.548609550038783,
                               -5.866857166879717,
                               3.077942234616052,
                               0.842011413199188,
                               -0.33490439238890324,
                               0.05852252702319936};
            return rules::contact_ratio(z, p, q);
        }
    }
};

struct SwishGate {
    static constexpr float inflection = 0x1.331e24p+1f;
    static constexpr float hessian_turn = 0x1.b7c9a4p+1f;
    static constexpr float minimum = -0x1.474974p+0f;
    static constexpr float peak_bound = 12.0f;
    struct State {
        float c, s, a;
        float sigmoid, sigmoid_derivative, tail_slope, base, tail_value;
    };
    JNP_HD JNP_FORCEINLINE static float root_sqrt(float x) { return math::sqrt(x); }
    JNP_HD JNP_FORCEINLINE static bool near_center(State, float d) { return math::fabs(d) <= 2; }
    JNP_HD JNP_FORCEINLINE static float gate(float x) {
        float e = math::exp(-math::fabs(x));
        return math::fast_div(x < 0 ? e : float(1), 1 + e);
    }
    // Subtract the affine asymptote at the center before forming residuals.
    JNP_HD JNP_FORCEINLINE static float tailgate(float x, float base) {
        return base != 0.0f ? -gate(-x) : gate(x);
    }
    JNP_HD JNP_FORCEINLINE static State state(float c, float s) {
        float e = math::exp(-math::fabs(c)), den = 1 + e, d = math::fast_div(e, den * den);
        float base = c > 0, tail = math::fast_div(e, den), z = base != 0.0f ? -tail : tail;
        float slope = math::fma(c, d, z);
        if (math::fabs(c - minimum) < 0.125f) {
            constexpr float ml = 1.2979282650203141e-8f;
            float dx = (c - minimum) - ml;
            slope = d * math::fma(0.2784645427610738f, math::expm1(dx), dx);
        }
        return {c, s, float(0), c < 0 ? tail : math::fast_div(1.0f, den), d, slope, base, c * z};
    }
    // Even series for (coth(d/2)/2 - 1/d)/d on |d| <= 2.
    JNP_HD JNP_FORCEINLINE static float coth_series(float d) {
        const float z = d * d;
        float c = -0x1.f57d96p-53f;
        c = math::fma(z, c, 0x1.355872p-47f);
        c = math::fma(z, c, -0x1.7da4e2p-42f);
        c = math::fma(z, c, 0x1.d6db2cp-37f);
        c = math::fma(z, c, -0x1.22805ep-31f);
        c = math::fma(z, c, 0x1.66a8f2p-26f);
        c = math::fma(z, c, -0x1.bbd77ap-21f);
        c = math::fma(z, c, 0x1.1566acp-15f);
        c = math::fma(z, c, -0x1.6c16c2p-10f);
        return math::fma(z, c, 0x1.555556p-4f);
    }
    JNP_HD JNP_FORCEINLINE static float ratio(State p, float d) {
        float A = math::fma(-d, coth_series(d), 0.5f - p.sigmoid);
        return math::fast_div(p.sigmoid_derivative * math::fma(p.c, A, float(1)), math::fma(-d, A, float(1)));
    }
    JNP_HD JNP_FORCEINLINE static float at_coefficient(State p, float t) {
        float h = math::fma(p.a, t, p.s), d = t * h;
        if (near_center(p, d)) {
            return math::fma(h * h, ratio(p, d), p.a * comp::gate::fprime(p));
        }
        float y = math::fma(t, h, p.c);
        if (p.c > 0 && y < 0) {
            float rem = math::fma(y, gate(y), -p.c * p.sigmoid);
            return math::fast_div(math::fast_div(math::fma(-t, p.s * comp::gate::fprime(p), rem), t), t);
        }
        float dy = y * tailgate(y, p.base) - p.tail_value;
        return p.a * p.base + math::fast_div(math::fast_div(dy, t) - p.tail_slope * p.s, t);
    }
    // With F(t)=SiLU(q(t)), N=t*F'-2*(F-F(0))+t*F'(0)=t^3 R'.
    JNP_HD JNP_FORCEINLINE static float at_first_derivative(State p, float t) {
        float h = math::fma(p.a, t, p.s), d = t * h, v = math::fma(p.a, t, h), y = math::fma(t, h, p.c);
        if (near_center(p, d)) {
            // R' times K^2 / sigmoid'(c), with j = (d*C)'.
            float C = coth_series(d), A = math::fma(-d, C, 0.5f - p.sigmoid),
                  B = math::fma(p.c, A, float(1));
            float j = math::fma(-d * d, C * C, math::fma(-2.f, C, .25f));
            return h * math::fma(B, math::fma(p.s * h, A, 2 * p.a), -h * v * y * j);
        }
        float e = math::exp(-math::fabs(y)), gd = math::fast_div(e, (1 + e) * (1 + e)), z = tailgate(y, p.base);
        float dy = y * z - p.tail_value, slope = z + y * gd;
        return math::copysign(float(1), t) * math::fma(t, math::fma(v, slope, p.tail_slope * p.s), -2 * dy);
    }
    JNP_HD JNP_FORCEINLINE static float at_numerator_derivative(State p, float t) {
        float h = math::fma(p.a, t, p.s), d = t * h, y = math::fma(t, h, p.c);
        if (near_center(p, d)) {
            // Reverse the divided difference of SiLU' about y and clear its
            // denominators. W/K = 1-2*sigmoid(y), J/K^2 = sigmoid'(y)/sigmoid'(c).
            // The result is (N'/t^2)*K^3/sigmoid'(c), including its limit at zero.
            float C = coth_series(d), A = math::fma(-d, C, 0.5f - p.sigmoid),
                  K = math::fma(-d, A, float(1));
            float M = math::fma(d * d, C, float(1)), w = 1 - 2 * p.sigmoid;
            float W = math::fma(w, M, -d / 2), J = (M + d / 2) * (M - d / 2);
            float Ar = math::fma(d, math::fma(C, M, -.25f), w / 2);
            float second = math::fma(math::fma(y, W, K), Ar, K * math::fma(-p.c, p.sigmoid_derivative, W));
            return math::fma(p.s * h * h, second,
                        p.a * math::fma(4 * p.a, t, 3 * p.s) * math::fma(y, W, 2 * K) * J);
        }
        float v = math::fma(p.a, t, h), e = math::exp(-math::fabs(y)), gd = math::fast_div(e, (1 + e) * (1 + e));
        float slope = tailgate(y, p.base) + y * gd;
        return math::fma(t * v * v, gd * (2 - y * math::tanh(y / 2)), p.s * (p.tail_slope - slope));
    }
    JNP_HD JNP_FORCEINLINE static float level(State p, float y) {
        const float e = math::exp(-math::fabs(y));
        const float inv = math::fast_div(1.0f, 1 + e);
        const float w = math::copysign((1 - e) * inv, y);
        const float d = e * inv * inv;
        // Divide the third derivative and curvature by the strictly positive gate
        // derivative.
        float g = 2 - y * w;
        return math::fma(math::fma(4 * p.a, y - p.c, p.s * p.s), -w * g - w - 2 * y * d, 6 * p.a * g);
    }
    JNP_HD JNP_FORCEINLINE static float centered_residual(State p, float x) {
        if (x < 0.125f) {
            float z = x * x;
            return x * (float(1) / 3 +
                        z * (float(2) / 45 + z * (float(1) / 315 + z * (float(2) / 14175)))) -
                   math::fast_div(4 * math::fabs(p.a), p.s * p.s);
        }
        return -math::expm1(-2 * x) -
               2 * x * math::exp(-x) * math::sqrt(1 + math::fast_div(4 * x * math::fabs(p.a), p.s * p.s));
    }
    JNP_HD JNP_FORCEINLINE static float constant_coefficient(State p, float t, float h, float,
                                                              float d, float difference) {
        const float slope = comp::gate::fprime(p);
        return math::fast_div(math::fma(h, math::fma(d, difference, slope), -p.s * slope), t);
    }
};

} // namespace detail

template <Scalar T> struct Swish {
    using Scalar = T;

  private:
    JNP_HD JNP_FORCEINLINE static Interval<T> sigmoid_value(T x) {
        const T e = math::exp(-math::fabs(x));
        const T value = math::NativeJax<T>::div(x >= T(0) ? T(1) : e, T(1) + e);
        const T pad = (T(8) * machine_eps<T>()) * value + guard_tiny<T>();
        return {value - pad, value + pad};
    }

    JNP_HD JNP_FORCEINLINE static Interval<T> endpoint(T x) {
        if (math::isinf(x)) {
            const T value = math::fmax(x, T(0));
            return {value, value};
        }
        return interval::mul_point(sigmoid_value(x), x);
    }

  public:
    template <int Deg> JNP_HD JNP_FORCEINLINE static Jet<T, Deg> native_jet(T c) {
        using Native = math::NativeJax<T>;
        constexpr int gate_degree = Deg == 3 ? 2 : Deg;
        const auto gate = Sigmoid<T>::template native_jet<gate_degree>(c);
        Jet<T, Deg> result{};
        const T s = gate.coeffs[0];
        result.coeffs[0] = Native::mul(c, s);
        if constexpr (Deg >= 2) {
            const T d = gate.coeffs[1];
            result.coeffs[1] = Native::add(s, Native::mul(c, d));
            if constexpr (Deg >= 3) {
                const T q = Native::add(T(1), -s);
                const T dd = Native::add(Native::mul(d, q), Native::mul(s, -d));
                result.coeffs[2] =
                    Native::mul(Native::add(d, Native::add(d, Native::mul(c, dd))), T(0.5));
            }
        }
        return result;
    }

    template <int Deg> JNP_HD JNP_FORCEINLINE static Interval<T> ratio(T c, T x) {
        const auto top = Sigmoid<T>::template ratio<Deg>(c, x);
        Interval<T> below;
        if constexpr (Deg == 1) {
            below = sigmoid_value(x);
        } else {
            below = Sigmoid<T>::template ratio<Deg - 1>(c, x);
        }
        const T p = c * top.lo;
        const T q = c * top.hi;
        const T scale = math::fmax(math::fabs(p), math::fabs(q)) +
                        math::fmax(math::fabs(below.lo), math::fabs(below.hi));
        const T pad = (T(4) * machine_eps<T>()) * scale + guard_tiny<T>();
        return {math::fmin(p, q) + below.lo - pad, math::fmax(p, q) + below.hi + pad};
    }

    JNP_HD JNP_FORCEINLINE static Interval<T> scalar_quadratic(T c, Interval<T> dom,
                                                               const Jet<T, 2> &jet) {
        return rules::even_quadratic<detail::SwishContact<T>>(c, dom, jet);
    }

    template <int Deg>
    JNP_HD JNP_FORCEINLINE static Interval<T> top_coeff(T c, Interval<T> dom) {
        constexpr auto turns = detail::swish_turns<T>();
        const auto ratio_fn = [](T center, T x) { return ratio<Deg>(center, x); };
        if constexpr (Deg == 1) {
            return rules::slope_extrema(c, dom.lo, dom.hi, ratio_fn, turns.slope);
        } else if constexpr (Deg == 2) {
            return rules::turning_point_range_windowed(c, dom.lo, dom.hi, ratio_fn, turns.second,
                                                       turns.second[2].lo_arg);
        } else {
            return rules::turning_point_range(c, dom.lo, dom.hi, ratio_fn, turns.third);
        }
    }

    JNP_HD JNP_FORCEINLINE static Interval<T> image(Interval<T> dom) {
        constexpr auto minimum = detail::swish_turns<T>().minimum;
        const auto left = endpoint(dom.lo);
        const auto right = endpoint(dom.hi);
        T lo = math::fmin(left.lo, right.lo);
        if (dom.lo <= minimum.hi && dom.hi >= minimum.lo) {
            // At the critical point m, Swish(m) = m + 1.
            lo = math::fmin(lo, minimum.lo + T(1));
        }
        return {lo, math::fmax(left.hi, right.hi)};
    }

    JNP_HD JNP_FORCEINLINE static Interval<T> path_slope(Interval<T> v, Interval<T> u) {
        constexpr auto turns = detail::swish_turns<T>();
        const auto dom = interval::hull(v, u);
        if (!(dom.lo <= dom.hi)) {
            return Interval<T>::nan();
        }
        const auto ratio_fn = [](T c, T x) { return ratio<1>(c, x); };
        const auto derivative = rules::derivative_range(dom.lo, dom.hi, ratio_fn, turns.first);
        const auto secant = interval::add(Interval<T>{T(0), T(1)},
                                          interval::mul_nonneg(v, Interval<T>{T(0), T(0.25)}));
        return interval::intersect(derivative, secant);
    }
};

struct SwishSharp : Swish<float> {
    static constexpr bool sharp_affine_remainder = true;

    JNP_HD JNP_FORCEINLINE static Interval<float> sharp_quadratic(const Prepared<float, 1, 2> &p) {
        const auto [lo, hi] = p.X[0];
        const auto [al, au] = p.a[0];
        const auto [yl, yu] = p.restriction;
        const float c = p.r[0];
        const float s = p.r[1];
        if (!(al <= au && lo <= 0.0f && hi >= 0.0f && yl <= c && c <= yu &&
              math::isfinite(c) && math::isfinite(s))) {
            return Interval<float>::nan();
        }
        return comp::gate::GateSearch<detail::SwishGate>::compose({c, s, al, au, lo, hi, yl, yu});
    }
};

} // namespace jnp::prim
