#pragma once

#include "jnp/composition/gate_search.hpp"
#include "jnp/core/enclosure.hpp"
#include "jnp/math/native_jax.hpp"
#include "jnp/math/quadratic_extrema.hpp"
#include "jnp/math/scalar_rules.hpp"

namespace jnp::prim {
namespace detail {

template <Scalar T> struct GeluTurns {
    rules::SlopeExtremaParams<T> slope;
    rules::TurningPoint<T> first[2], second[3], third[4];
    Interval<T> minimum;
    T minimum_value;
};

// Stationary arguments of the Gaussian derivative polynomials and padded derivative values.
template <Scalar T> JNP_HD JNP_FORCEINLINE constexpr GeluTurns<T> gelu_turns() {
    if constexpr (same_as<T, float>) {
        return {
            {0x1.6a09e6p+0f, 0x1.6a09e4p+0f, 0x1.6a09e8p+0f, -0x1.07ff28p-3f, 0x1.210024p+0f},
            {{-0x1.6a09e8p+0f, -0x1.6a09e4p+0f, -0x1.07ff28p-3f, -0x1.07fea4p-3f},
             {0x1.6a09e4p+0f, 0x1.6a09e8p+0f, 0x1.20ff94p+0f, 0x1.210024p+0f}},
            {{-0x1.000002p+1f, -0x1.fffffep+0f, -0x1.ba4bb2p-5f, -0x1.ba4ad6p-5f},
             {-0x1p-149f, 0x1p-149f, 0x1.9883eep-2f, 0x1.9884bap-2f},
             {0x1.fffffep+0f, 0x1.000002p+1f, -0x1.ba4bb2p-5f, -0x1.ba4ad6p-5f}},
            {{-0x1.431d82p+1f, -0x1.431d7ep+1f, -0x1.0da1bp-6f, -0x1.0da128p-6f},
             {-0x1.95a6a6p-1f, -0x1.95a6a2p-1f, 0x1.09d1acp-3f, 0x1.09d23p-3f},
             {0x1.95a6a2p-1f, 0x1.95a6a6p-1f, -0x1.09d23p-3f, -0x1.09d1acp-3f},
             {0x1.431d7ep+1f, 0x1.431d82p+1f, 0x1.0da128p-6f, 0x1.0da1bp-6f}},
            {-0x1.80ead4p-1f, -0x1.80eadp-1f},
            -0x1.5c19ep-3f,
        };
    } else {
        return {
            {0x1.6a09e667f3bcdp+0, 0x1.6a09e667f3bccp+0, 0x1.6a09e667f3bcep+0,
             -0x1.07fee57f1cd5cp-3, 0x1.20ffdcafe39cbp+0},
            {{-0x1.6a09e667f3bcep+0, -0x1.6a09e667f3bccp+0, -0x1.07fee57f1cd5cp-3, -0x1.07fee57f1cd1ap-3},
             {0x1.6a09e667f3bccp+0, 0x1.6a09e667f3bcep+0, 0x1.20ffdcafe3983p+0, 0x1.20ffdcafe39cbp+0}},
            {{-0x1.0000000000001p+1, -0x1.fffffffffffffp+0, -0x1.ba4b436e83b0bp-5, -0x1.ba4b436e83a9dp-5},
             {-0x1p-1074, 0x1p-1074, 0x1.9884533d4361ep-2, 0x1.9884533d43684p-2},
             {0x1.fffffffffffffp+0, 0x1.0000000000001p+1, -0x1.ba4b436e83b0bp-5, -0x1.ba4b436e83a9dp-5}},
            {{-0x1.431d80414cac6p+1, -0x1.431d80414cac4p+1, -0x1.0da16c1a8ccc6p-6, -0x1.0da16c1a8cc82p-6},
             {-0x1.95a6a3fa291bfp-1, -0x1.95a6a3fa291bdp-1, 0x1.09d1edd793866p-3, 0x1.09d1edd7938a8p-3},
             {0x1.95a6a3fa291bdp-1, 0x1.95a6a3fa291bfp-1, -0x1.09d1edd7938a8p-3, -0x1.09d1edd793866p-3},
             {0x1.431d80414cac4p+1, 0x1.431d80414cac6p+1, 0x1.0da16c1a8cc82p-6, 0x1.0da16c1a8ccc6p-6}},
            {-0x1.80ead197f00b5p-1, -0x1.80ead197f00b3p-1},
            -0x1.5c19dd4b1a3fcp-3,
        };
    }
}

// Match JAX 0.12.1 erfc lowering. On CUDA factor the Gaussian
// from a polynomial in 1/(2+|y|).
JNP_HD JNP_FORCEINLINE float gelu_native_erfc(float y) {
#if defined(__CUDA_ARCH__)
    using N = math::NativeJax<float>;
    constexpr float coeffs[] = {
        0.564175904f, 1.12936091f,  1.94741154f, 3.21784306f,  -0.709048152f,
        17.3069077f,  -61.3700523f, 71.7574615f, -29.7377338f,
    };
    const float a = math::fmin(math::fabs(y), 10.5f);
    const float u = math::fast_reciprocal(2.f + a);
    const float v = u * math::horner(u, coeffs);
    const float hi = (a + 196608.f) - 196608.f;
    const float d = N::add(-0.003600928f * (hi * hi), -(a - hi) * (a + hi));
    constexpr float expm1[] = {0.999998927f, 0.4999668f, 0.166369274f, 0.0405363962f,
                               0.00636581238f};
    const float e = math::exp2(-1.4375f * (hi * hi));
    const float tail = e * N::add(v, N::mul(v, d * math::horner(d, expm1)));
    return y < 0.f ? 2.f - tail : tail;
#else
    return math::erfc(y);
#endif
}

JNP_HD JNP_FORCEINLINE double gelu_native_erfc(double y) {
    // JAX 0.12.1 FP64 HLO evaluates erfcx as u*P(u-9/64), u=1/(4+|y|).
    // Splitting the exponent keeps the low part of y² in the tail. A few
    // ulps in erfc are magnified by the cancellation in the GELU tangent.
    constexpr double coeffs[] = {
        1.2312883822661311,  9.584122681402345,   64.687497604633549,  377.184422311244,
        1881.7766344126214,  7884.73724944896,    26777.907602907952,  68197.900381503146,
        101528.07682640621,  -58763.335742080686, -741302.13178706367, -1344487.5543793645,
        2203823.5566122746,  13126642.36599588,   2754780.2173677855,  -96562370.036583349,
        -113571582.60808662, 665991060.07917035,  1262398429.547416,   -3489516529.4090862,
        -8326578548.8538713,
    };
    const double a = math::fmin(math::fabs(y), 27.5);
    const double hi = (a + 0x1.8p31) - 0x1.8p31;
    const double d = -(a - hi) * (a + hi);
    const double u = 1.0 / (4.0 + a);
    const double v = u * math::horner(u - 0.140625, coeffs);
    const double correction = d * math::fma(d, math::fma(d, 1.0 / 6.0, 0.5), 1.0);
    const double tail = math::exp(-hi * hi) * math::fma(v, correction, v);
    return y < 0.0 ? 2.0 - tail : tail;
}

struct GeluGate {
    static constexpr float inflection = 0x1.6a09e6p+0f;
    static constexpr float hessian_turn = 2.0f;
    static constexpr float minimum = -0x1.80ead2p-1f;
    static constexpr float peak_bound = 6.0f;
    struct State {
        float c, s, a;
        float tail_slope, base, tail_value;
    };
    JNP_HD JNP_FORCEINLINE static float root_sqrt(float x) {
#ifdef __CUDA_ARCH__
        float result;
        asm("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(result) : "f"(x));
        return x > 0 && math::isfinite(x) ? x * result : x;
#else
        return math::sqrt(x);
#endif
    }
    // log2(phi(x)) = -x^2/(2 ln 2) - log2(2 pi)/2.
    JNP_HD JNP_FORCEINLINE static float density(float x) {
#ifdef __CUDA_ARCH__
        return math::exp2(math::fma(-.7213475204444817f * x, x, -1.3257480647361592f));
#else
        return .3989422804014327f * math::exp(-.5f * x * x);
#endif
    }
    JNP_HD JNP_FORCEINLINE static float gate(float x) {
        return .5f * math::erfc(-.7071067811865475f * x);
    }
    JNP_HD JNP_FORCEINLINE static float tailgate(float x, float base) {
        return base != 0.0f ? -gate(-x) : gate(x);
    }
    JNP_HD JNP_FORCEINLINE static State state(float c, float s) {
        float base = c > 0, z = tailgate(c, base);
        float slope = math::fma(c, density(c), z);
        if (math::fabs(c - minimum) < 0.125f) {
            // Recover the low part of the root, then integrate f'' from it to c.
            float dx = (c - minimum) - 1.211444944360096e-08f;
            float mid = math::fma(-.5f, dx, c), delta = dx * .3872983346207417f;
            float l = mid - delta, r = mid + delta;
            slope = dx * ((5.f / 18.f) *
                              (density(l) * math::fma(-l, l, 2.f) + density(r) * math::fma(-r, r, 2.f)) +
                          (4.f / 9.f) * density(mid) * math::fma(-mid, mid, 2.f));
        }
        return {c, s, 0, slope, base, c * z};
    }
    JNP_HD JNP_FORCEINLINE static bool near_center(State p, float d) {
        return math::fabs(d) * math::fmax(1.f, math::fabs(p.c)) <= 2.f;
    }
    // Four-point Gauss-Jacobi rule for the weight 1-u on [0,1].
    // The integrand combines f''(c+ud), u*f''' and u^2*f'''' for the
    // second divided difference and its first two argument derivatives.
    JNP_HD JNP_FORCEINLINE static float integral(State p, float d, float w0, float w1,
                                                       float w2) {
        float val = 0;
        static constexpr float nodes[] = {0.05710419611f, 0.2768430136f, 0.5835904324f, 0.8602401357f};
        static constexpr float weights[] = {0.1355069134f, 0.203464568f, 0.1298475476f, 0.03118097095f};
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int i = 0; i < 4; i++) {
            float u = nodes[i], y = math::fma(u, d, p.c), yy = y * y;
            float bend = math::fma(-y, y, 2.f), jerk = u * y * (yy - 4);
            float v = math::fma(w1, jerk, w0 * bend);
            if (w2 != 0) {
                v = math::fma(w2 * u * u, math::fma(yy, 7 - yy, -4.f), v);
            }
            val = math::fma(weights[i] * v, density(y), val);
        }
        return val;
    }
    JNP_HD JNP_FORCEINLINE static float ratio(State p, float d) {
        if (d == 0) {
            return .5f * math::fma(-p.c, p.c, 2.f) * density(p.c);
        }
        return integral(p, d, 1, 0, 0);
    }
    JNP_HD JNP_FORCEINLINE static float at_coefficient(State p, float t) {
        float h = math::fma(p.a, t, p.s), d = t * h;
        if (p.c == 0 && math::fabs(d) < .5f) {
            // Evaluate a/2+h^2*phi(0)*(1-d^2/6+...) with the affine
            // cancellation performed before the small Gaussian corrections.
            float z = d * d, phi = .3989422804014327f, hh = h * h;
            float v = math::fma(z, -1.f / 42240.f, 1.f / 3456.f);
            v = math::fma(z, v, -1.f / 336.f);
            v = math::fma(z, v, 1.f / 40.f);
            float delta = math::fma(z, math::fma(z, v, -1.f / 6.f) * phi, -1.133517008e-8f);
            float hl = math::fma(p.a, t, p.s - h);
            float hhl = math::fma(2 * h, hl, math::fma(h, h, -hh));
            return math::fma(hh, delta, math::fma(hhl, phi, math::fma(hh, phi, .5f * p.a)));
        }
        if (near_center(p, d)) {
            return math::fma(h * h, ratio(p, d), p.a * comp::gate::fprime(p));
        }
        float y = math::fma(t, h, p.c);
        if (p.base != 0.0f && y < 0) {
            const float change = math::fma(y, gate(y), -(p.c + p.tail_value));
            const float remainder = math::fma(-t, p.s * comp::gate::fprime(p), change);
            return math::fast_div(math::fast_div(remainder, t), t);
        }
        float change = math::fma(y, tailgate(y, p.base), -p.tail_value);
        return p.base * p.a + math::fast_div(math::fast_div(change, t) - p.tail_slope * p.s, t);
    }
    JNP_HD JNP_FORCEINLINE static float at_first_derivative(State p, float t) {
        float h = math::fma(p.a, t, p.s), v = math::fma(p.a, t, h), d = t * h, y = math::fma(t, h, p.c);
        if (near_center(p, d)) {
            return h * integral(p, d, 2 * p.a, h * v, 0);
        }
        float z = tailgate(y, p.base), change = math::fma(y, z, -p.tail_value);
        return math::copysign(1.f, t) *
               math::fma(t, math::fma(v, math::fma(y, density(y), z), p.tail_slope * p.s), -2 * change);
    }
    JNP_HD JNP_FORCEINLINE static float at_numerator_derivative(State p, float t) {
        float h = math::fma(p.a, t, p.s), v = math::fma(p.a, t, h), d = t * h, y = math::fma(t, h, p.c);
        if (near_center(p, d)) {
            return integral(p, d, 2 * p.a * (3 * h + t * p.a),
                            h * (3 * h * v + 2 * t * p.a * (2 * v + h)), t * h * h * v * v);
        }
        float ph = density(y), slope = math::fma(y, ph, tailgate(y, p.base));
        return math::fma(t * v * v, (2 - y * y) * ph, p.s * (p.tail_slope - slope));
    }
    // Removing the positive Gaussian density from F''' leaves a quartic
    // in y apart from the quadratic path velocity.
    JNP_HD JNP_FORCEINLINE static float level(State p, float y) {
        float yy = y * y;
        return math::fma(math::fma(4 * p.a, y - p.c, p.s * p.s), y * (yy - 4), 6 * p.a * (2 - yy));
    }
    JNP_HD JNP_FORCEINLINE static float centered_residual(State p, float x) {
        if (x < 0.125f) {
            float z = x * x;
            return x * math::fma(z, math::fma(z, 4.f / 63.f, 11.f / 45.f), 2.f / 3.f) -
                   math::fast_div(4 * math::fabs(p.a), p.s * p.s);
        }
        return .5f * math::erf(.7071067811865475f * x) -
               x * density(x) * root_sqrt(1 + math::fast_div(4 * x * math::fabs(p.a), p.s * p.s));
    }
    JNP_HD JNP_FORCEINLINE static float constant_coefficient(State p, float, float h, float a,
                                                                   float, float difference) {
        return math::fma(h * h, difference, a * comp::gate::fprime(p));
    }
};

template <Scalar T> struct GeluNativeConstants {
    T half_sqrt, density_peak, k1, k3;
};

// XLA folds the constants in the first and second erfc JVP chains.
template <Scalar T> JNP_HD JNP_FORCEINLINE constexpr GeluNativeConstants<T> gelu_native_constants() {
    if constexpr (same_as<T, float>) {
        return {0x1.6a09e6p-1f, 0x1.988454p-2f, 0x1.988454p-1f, -0x1.fffffep-1f};
    } else {
        return {0x1.6a09e667f3bcdp-1, 0x1.9884533d43651p-2, 0x1.9884533d43651p-1,
                -0x1.0000000000001p+0};
    }
}

template <Scalar T> struct GeluContact {
    static constexpr T beta = T(2);
    // Split the pole downwards so c > threshold tests the real branch.
    static constexpr T threshold = same_as<T, float> ? T(0.7517915f) : T(0.7517915246935644);
    static constexpr T threshold_low =
        same_as<T, float> ? T(4.7490197e-08f) : T(9.606554328550577e-17);
    static constexpr T contact_scale = T(1);
    JNP_HD JNP_FORCEINLINE static rules::GateTail<T> tail_density(T x) {
        constexpr auto k = gelu_native_constants<T>();
        return {math::erfc(k.half_sqrt * x) / T(2), k.density_peak * math::exp(-x * x / T(2))};
    }

    JNP_HD JNP_FORCEINLINE static T tail_scale(T x, T value) {
        const T m = math::fmin(math::fabs(x), T(64));
        return (T(20) + T(2) * m * m) * value;
    }

    JNP_HD JNP_FORCEINLINE static bool near(T c, T t) {
        return math::fabs(t) * math::fmax(math::fmin(c, T(64)), T(1)) <= T(0.5);
    }

    JNP_HD JNP_FORCEINLINE static Interval<T> near_ratio(T c, T x, rules::GateTail<T> tail) {
        // Clenshaw evaluation of sum b_k t^(k-1)/(k+1) for k >= 1,
        // k b_k = m b_(k-1) - b_(k-2). Fold the powers into the recurrence
        // so neither large Hermite coefficients nor tiny powers are formed.
        constexpr int terms = same_as<T, float> ? 14 : 23;
        const T m = math::fmin(c, T(64));
        const T t = c - x, span = math::fabs(t);
        const T mt = m * t, tt = t * t;
        T next = T(0), after = T(0);
        for (int k = terms - 1; k >= 1; --k) {
            const T d = math::fma(mt, next, math::fma(-tt, after, T(1) / T(k + 1))) * (T(1) / T(k));
            after = next;
            next = d;
        }
        const T sum = math::fma(m, next, -t * after);
        const T value = tail.p * math::fma(-x, sum, T(1));
        // With h=|t|, z=m h+h²/2 <= 5/8. The integrated absolute series
        // is bounded by (exp(z)-1)/(2h) <= 0.7 (m+h/2), also at h=0.
        const T majorant = T(0.7) * (m + span / T(2));
        const T scale = (T(16) + m * m) * tail.p * (T(1) + math::fabs(x) * majorant);
        const T pad = machine_eps<T>() * scale + guard_tiny<T>();
        return {value - pad, value + pad};
    }

    JNP_HD JNP_FORCEINLINE static T centered_gate(T c) {
        return math::erf(c * gelu_native_constants<T>().half_sqrt) / T(2);
    }

    JNP_HD JNP_FORCEINLINE static T product(T z) {
        if constexpr (same_as<T, float>) {
            constexpr T p[] = {1.5319067f,  -3.2416365f, 0.013625071f, 4.6858053f, 4.1759753f,
                               -16.034613f, 17.63668f,   -9.249419f,   17.966654f};
            constexpr T q[] = {1.0f,     -2.4063594f, 1.7835926f,  1.2800683f, 1.7959476f,
                               -8.7607f, 16.581806f,  -20.374462f, 31.293524f};
            return rules::contact_ratio(z, p, q);
        } else {
            constexpr T p[] = {
                1.5319094871059755, -4.084666071166547,  -6.265288458228591, 25.53370267838977,
                9.185821519715406,  -79.61907955765898,  11.965056415945995, 141.76150918336188,
                -59.06527461251705, -158.71904767002832, 106.19431870017198, 89.56619748720554,
                -85.86993672170303, -11.39473354796012,  41.24898617204627,  -31.15566635842057,
                21.339503230951404, -49.577266831776726, 74.50006457203155};
            constexpr T q[] = {1.0,
                               -2.957083926600985,
                               -2.1535969484282105,
                               15.468897790429935,
                               -4.122151946256327,
                               -39.5545703053884,
                               33.302794308807194,
                               49.48011895293111,
                               -69.0076606173641,
                               -28.074653705068776,
                               83.14198691157104,
                               -20.68159825193877,
                               -37.198037028184125,
                               23.10413766909752,
                               11.532476796559477,
                               2.1998029834430866,
                               2.3686130698085224,
                               -97.59692494379986,
                               126.80870985607855};
            return rules::contact_ratio(z, p, q);
        }
    }
};

} // namespace detail

template <Scalar T> struct Gelu {
    using Scalar = T;

  private:
    static constexpr auto constants = detail::gelu_native_constants<T>();

    struct Estimate {
        T value, error;
    };

    JNP_HD JNP_FORCEINLINE static Estimate tail(T x) {
        using Native = math::NativeJax<T>;
        const T a = math::fabs(x);
        const T q = detail::gelu_native_erfc(Native::mul(a, constants.half_sqrt)) / T(2);
        const T m = math::fmin(a, T(64));
        const T budget = T(16) + Native::mul(Native::mul(T(2), m), m);
        return {q, Native::mul(Native::mul(budget, machine_eps<T>()), q) + guard_tiny<T>()};
    }

    JNP_HD JNP_FORCEINLINE static Interval<T> endpoint(T x) {
        if (math::isinf(x)) {
            const T value = math::fmax(x, T(0));
            return {value, value};
        }
        const auto [q, error] = tail(x);
        const T value = x * (x > T(0) ? T(1) - q : q);
        const T pad = math::fabs(x) * error + (T(2) * machine_eps<T>()) * math::fabs(value) +
                      tiny_normal<T>();
        return {value - pad, value + pad};
    }

  public:
    template <int Deg> JNP_HD JNP_FORCEINLINE static Jet<T, Deg> native_jet(T c) {
        using Native = math::NativeJax<T>;
        Jet<T, Deg> result{};
        const T y = Native::mul(-c, constants.half_sqrt);
        const T h = Native::mul(c, T(0.5));
        const T value = detail::gelu_native_erfc(y);
        result.coeffs[0] = Native::mul(h, value);
        if constexpr (Deg >= 2) {
            const T e = math::exp(-Native::mul(y, y));
            const T derivative = [](T gaussian) {
#if defined(__CUDA_ARCH__)
                if constexpr (same_as<T, float>) {
                    // XLA emits the two products separately on the CUDA f32 path.
                    return Native::mul(Native::mul(gaussian, constants.half_sqrt), 1.12837923f);
                }
#endif
                return Native::mul(gaussian, constants.k1);
            }(e);
            result.coeffs[1] = Native::add(Native::mul(value, T(0.5)), Native::mul(h, derivative));
            if constexpr (Deg >= 3) {
                const T g = Native::mul(e, constants.density_peak);
                const T argument = -Native::mul(-c, constants.k3);
                const T inner = Native::mul(h, Native::mul(Native::mul(argument, e), constants.k1));
                result.coeffs[2] = Native::mul(Native::add(g, Native::add(g, inner)), T(0.5));
            }
        }
        return result;
    }

    template <int Deg> JNP_HD JNP_FORCEINLINE static Interval<T> ratio(T x0, T x) {
        static_assert(Deg >= 1 && Deg <= 3);
        constexpr T eps = machine_eps<T>();
        constexpr int terms = same_as<T, float> ? 14 : 23;
        const bool flip = x0 > T(0);
        const T c = flip ? -x0 : x0;
        const T endpoint = flip ? -x : x;
        const T t = endpoint - c;
        const T span = math::fabs(t);
        const T m = math::fmin(-c, T(64));
        const T density = math::exp(-(m * m) / T(2)) * constants.density_peak;
        const T density_error = (T(8) + m * m) * eps * density + guard_tiny<T>();
        Estimate top{};
        Estimate below{};
        if (span * math::fmax(m, T(1)) <= T(0.5)) {
            // Advance the Gaussian density series alongside its absolute majorant.
            T b = T(1), b_prev = T(0), u = T(1), u_prev = T(0);
            const auto advance = [&](int k) {
                const T inv = T(1) / T(k);
                const T b_next = (m * b - b_prev) * inv;
                const T u_next = (m * u + u_prev) * inv;
                b_prev = b;
                u_prev = u;
                b = b_next;
                u = u_next;
            };
            for (int k = 1; k < Deg; ++k) {
                advance(k);
            }
            constexpr T inv_deg = T(1) / T(Deg);
            constexpr T inv_below = T(1) / T(Deg > 1 ? Deg - 1 : 1);
            T series = b * inv_deg;
            T scale = u * inv_deg;
            const T first = b_prev * inv_below;
            const T first_scale = u_prev * inv_below;
            T power = T(1), absolute_power = T(1);
            for (int k = Deg; k < terms; ++k) {
                advance(k);
                power *= t;
                absolute_power *= span;
                const T inv = T(1) / T(k + 1);
                series += b * inv * power;
                scale += u * inv * absolute_power;
            }
            const T error_scale = density_error + (T(8) * eps) * density;
            top = {density * series, error_scale * scale};
            if constexpr (Deg > 1) {
                below = {density * (first + t * series), error_scale * (first_scale + span * scale)};
            }
        } else {
            const auto [qx, ex] = tail(endpoint);
            const auto [qc, ec] = tail(c);
            const bool positive = endpoint > T(0);
            const T difference = (positive ? T(1) - qx : qx) - qc;
            const T error = ex + ec + eps * (math::fabs(difference) + (positive ? T(1) : T(0)));
            top.value = difference / t;
            top.error = error / span + eps * math::fabs(top.value);
            if constexpr (Deg >= 2) {
                below = top;
                top.value = (below.value - density) / t;
                top.error = (below.error + density_error + eps * (math::fabs(below.value) + density)) /
                            span + eps * math::fabs(top.value);
            }
            if constexpr (Deg == 3) {
                const T correction = c * density / T(2);
                const T correction_error = m * density_error / T(2) + eps * math::fabs(correction);
                below = top;
                top.value = (below.value + correction) / t;
                top.error =
                    (below.error + correction_error +
                     eps * (math::fabs(below.value) + math::fabs(correction))) / span +
                    eps * math::fabs(top.value);
            }
        }
        if (flip) {
            if constexpr (Deg == 2) {
                top.value = -top.value;
            } else if constexpr (Deg == 3) {
                below.value = -below.value;
            }
        }
        if constexpr (Deg == 1) {
            below = tail(x);
            if (x > T(0)) {
                below.value = T(1) - below.value;
                below.error += eps * below.value;
            }
        }
        const T scaled_top = x0 * top.value;
        const T value = scaled_top + below.value;
        const T pad = math::fabs(x0) * top.error + below.error +
                      (T(4) * eps) * (math::fabs(scaled_top) + math::fabs(below.value)) +
                      guard_tiny<T>();
        return {value - pad, value + pad};
    }

    JNP_HD JNP_FORCEINLINE static Interval<T> scalar_quadratic(T c, Interval<T> dom,
                                                               const Jet<T, 2> &jet) {
        return rules::even_quadratic<detail::GeluContact<T>>(c, dom, jet);
    }

    template <int Deg>
    JNP_HD JNP_FORCEINLINE static Interval<T> top_coeff(T c, Interval<T> dom) {
        constexpr auto turns = detail::gelu_turns<T>();
        const auto ratio_fn = [](T center, T x) { return ratio<Deg>(center, x); };
        if constexpr (Deg == 1) {
            return rules::slope_extrema(c, dom.lo, dom.hi, ratio_fn, turns.slope);
        } else if constexpr (Deg == 2) {
            return rules::turning_point_range_windowed(c, dom.lo, dom.hi, ratio_fn, turns.second, T(2));
        } else {
            return rules::turning_point_range(c, dom.lo, dom.hi, ratio_fn, turns.third);
        }
    }

    JNP_HD JNP_FORCEINLINE static Interval<T> image(Interval<T> dom) {
        constexpr auto turns = detail::gelu_turns<T>();
        const auto left = endpoint(dom.lo);
        const auto right = endpoint(dom.hi);
        T lo = math::fmin(left.lo, right.lo);
        if (dom.lo <= turns.minimum.hi && dom.hi >= turns.minimum.lo) {
            lo = math::fmin(lo, turns.minimum_value);
        }
        return {lo, math::fmax(left.hi, right.hi)};
    }

    JNP_HD JNP_FORCEINLINE static Interval<T> path_slope(Interval<T> v, Interval<T> u) {
        constexpr auto turns = detail::gelu_turns<T>();
        const auto dom = interval::hull(v, u);
        if (!(dom.lo <= dom.hi)) {
            return Interval<T>::nan();
        }
        const auto ratio_fn = [](T c, T x) { return ratio<1>(c, x); };
        const auto derivative = rules::derivative_range(dom.lo, dom.hi, ratio_fn, turns.first);
        const auto secant = interval::add(
            Interval<T>{T(0), T(1)}, interval::mul_nonneg(v, Interval<T>{T(0), constants.density_peak}));
        return interval::intersect(derivative, secant);
    }
};

struct GeluSharp : Gelu<float> {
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
        return comp::gate::GateSearch<detail::GeluGate>::compose({c, s, al, au, lo, hi, yl, yu});
    }
};

} // namespace jnp::prim
