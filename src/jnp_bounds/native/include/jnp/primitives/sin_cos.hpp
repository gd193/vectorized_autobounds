#pragma once

#include "jnp/math/quadratic_preimages.hpp"
#include "jnp/core/enclosure.hpp"
#include "jnp/math/interval.hpp"
#include "jnp/math/quadratic_extrema.hpp"
#include "jnp/math/root_finding.hpp"
#include "jnp/math/trigonometry.hpp"

namespace jnp::prim {
namespace detail {

// Taylor tails in powers of d². Differentiate d^(order-2) before rounding
// the coefficients to the kernel type. The periodic search stops at order 12.
template <Scalar T, int First, int Derivative, int Terms>
JNP_HD consteval Vec<T, Terms> trig_coefficients() {
    static_assert(First >= 2 && First <= 5 && Derivative >= 0 && Derivative <= 2);
    constexpr double cosine[] = {
        -0x1.0000000000000p-1,  0x1.5555555555555p-5,   -0x1.6c16c16c16c17p-10,
        0x1.a01a01a01a01ap-16,  -0x1.27e4fb7789f5cp-22, 0x1.1eed8eff8d898p-29,
        -0x1.93974a8c07c9dp-37, 0x1.ae7f3e733b81fp-45,  -0x1.6827863b97d97p-53,
        0x1.e542ba4020225p-62,  -0x1.0ce396db7f853p-70, 0x1.f2cf01972f578p-80,
    };
    constexpr double sine[] = {
        -0x1.5555555555555p-3,  0x1.1111111111111p-7,   -0x1.a01a01a01a01ap-13,
        0x1.71de3a556c734p-19,  -0x1.ae64567f544e4p-26, 0x1.6124613a86d09p-33,
        -0x1.ae7f3e733b81fp-41, 0x1.952c77030ad4ap-49,  -0x1.2f49b46814157p-57,
        0x1.71b8ef6dcf572p-66,  -0x1.761b41316381ap-75,
    };
    Vec<T, Terms> coefficients{};
    for (int i = 0; i < Terms; ++i) {
        const int order = First + 2 * i;
        double coefficient = order % 2 ? sine[(order - 3) / 2] : cosine[(order - 2) / 2];
        for (int j = 0; j < Derivative; ++j) {
            coefficient *= order - 2 - j;
        }
        coefficients[i] = static_cast<T>(coefficient);
    }
    return coefficients;
}

template <int First, int Derivative = 0, int Terms = 0, Scalar T>
JNP_HD JNP_FORCEINLINE T trig_series(T u) {
    constexpr int n = Terms ? Terms : (same_as<T, float> ? 7 : 11);
    constexpr auto table = trig_coefficients<T, First, Derivative, n>();
    // The short stationary-search tails require explicit FMA evaluation.
    return math::horner<(Terms != 0)>(u, table.data);
}

template <Scalar T> JNP_HD JNP_FORCEINLINE constexpr T trig_pi() {
    if constexpr (same_as<T, float>) {
        return 0x1.921fb6p+1f;
    } else {
        return 0x1.921fb54442d18p+1;
    }
}

template <Scalar T> JNP_HD JNP_FORCEINLINE constexpr T trig_phase_window() {
    if constexpr (same_as<T, float>) {
        return 3.14159f;
    } else {
        return 3.14159;
    }
}

template <Scalar T> JNP_HD JNP_FORCEINLINE T trig_endpoint_ulp(T x) {
    int exponent;
    math::frexp(x, exponent);
    return math::ldexp(machine_eps<T>(), exponent - 1);
}

template <int Order, Scalar T> JNP_HD JNP_FORCEINLINE T trig_derivative(const Vec<T, 2> &sc) {
    constexpr int n = Order % 4;
    return n >= 2 ? -sc[n % 2] : sc[n % 2];
}

template <Scalar T> JNP_HD JNP_FORCEINLINE bool trig_attained(T angle, T start, T reach) {
    const T ahead = angle - start;
    return (ahead < T(0) ? ahead + T(2) * trig_pi<T>() : ahead) <= reach;
}

template <int Order, int Deg, Scalar T>
JNP_HD JNP_FORCEINLINE Interval<T> trig_range(Interval<T> dom, const Vec<T, 2> &a,
                                              const Vec<T, 2> &b) {
    constexpr int n = (Order + Deg) % 4;
    constexpr T pi = trig_pi<T>();
    constexpr T half_pi = pi / T(2);
    constexpr T peak = n == 0 ? half_pi : n == 1 ? T(0) : n == 2 ? -half_pi : -pi;
    constexpr T trough = n == 0 ? -half_pi : n == 1 ? pi : n == 2 ? half_pi : T(0);
    const T fa = trig_derivative<n>(a);
    const T fb = trig_derivative<n>(b);
    const T pa = (T(3) / T(2)) * trig_endpoint_ulp(fa);
    const T pb = (T(3) / T(2)) * trig_endpoint_ulp(fb);
    const T width = dom.hi - dom.lo;
    const T reach = width + (T(16) * machine_eps<T>()) * (T(1) + width);
    const T start = math::atan2(a[0], a[1]);
    const T upper = trig_attained(peak, start, reach) ? T(1) : math::fmax(fa + pa, fb + pb);
    const T lower = trig_attained(trough, start, reach) ? T(-1) : math::fmin(fa - pa, fb - pb);
    if constexpr (Deg == 3) {
        constexpr Interval<T> scale = [] {
            if constexpr (same_as<T, float>) {
                return Interval<T>{0x1.555554p-3f, 0x1.555556p-3f};
            } else {
                return Interval<T>{0x1.5555555555555p-3, 0x1.5555555555556p-3};
            }
        }();
        return interval::mul(Interval<T>{lower, upper}, scale);
    } else if constexpr (Deg == 2) {
        return {lower / T(2), upper / T(2)};
    } else {
        return {lower, upper};
    }
}

template <Scalar T> struct TrigRatio {
    T value, scale;
};

template <int Deg, Scalar T> JNP_HD JNP_FORCEINLINE TrigRatio<T> trig_near(T s, T k, T t) {
    const T u = t * t;
    T a, b;
    if constexpr (Deg == 3) {
        a = s * t * trig_series<4>(u);
        b = k * trig_series<3>(u);
    } else {
        const T c = trig_series<2>(u);
        const T sr = t * trig_series<3>(u);
        if constexpr (Deg == 1) {
            a = s * (t * c);
            b = k * (T(1) + t * sr);
        } else {
            a = s * c;
            b = k * sr;
        }
    }
    return {a + b, math::fabs(a) + math::fabs(b)};
}

template <int Deg, Scalar T>
JNP_HD JNP_FORCEINLINE Interval<T> trig_padded(TrigRatio<T> result) {
    constexpr T budget = Deg == 3 ? T(6) : T(4);
    const T pad = (budget * machine_eps<T>()) * result.scale + guard_tiny<T>();
    return {result.value - pad, result.value + pad};
}

template <int Deg, Scalar T>
JNP_HD JNP_FORCEINLINE Interval<T> trig_endpoint(T s, T k, T t, T fx) {
    if (math::fabs(t) <= T(1)) {
        return trig_padded<Deg>(trig_near<Deg>(s, k, t));
    }
    const T abs_t = math::fabs(t);
    T value = (fx - s) / t;
    T scale = (math::fabs(fx) + math::fabs(s)) / abs_t;
    if constexpr (Deg >= 2) {
        value = (value - k) / t;
        scale = (scale + math::fabs(k)) / abs_t;
    }
    if constexpr (Deg == 3) {
        value = (value + s / T(2)) / t;
        scale = (scale + math::fabs(s) / T(2)) / abs_t;
    }
    return trig_padded<Deg>(TrigRatio<T>{value, scale});
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> trig_quadratic_offset(T s, T k, T t) {
    if (math::fabs(t) <= T(1)) {
        return trig_padded<2>(trig_near<2>(s, k, t));
    }
    const T half = math::sincos(t / T(2))[0] / t;
    const T sinc = math::sincos(t)[0] / t;
    const T a = s * (T(-2) * half * half);
    const T b = k * ((sinc - T(1)) / t);
    return trig_padded<2>(TrigRatio<T>{a + b, math::fabs(a) + math::fabs(b)});
}

struct PeriodicPolicy {
    static constexpr Inline root = Inline::Auto, eval = Inline::No, band = Inline::No,
                            trig = Inline::No;
};
template <class Policy = PeriodicPolicy> struct PeriodicSearch {
    static constexpr float pi = 3.14159265358979323846f;
    JNP_HD JNP_FORCEINLINE static void sc(float f, float k, float d, float &y, float &dy) {
        float sn, cs;
#ifdef __CUDA_ARCH__
        if (math::fabs(d) < 4.f) {
            __sincosf(d, &sn, &cs);
        } else {
            auto v = Dispatch<Policy::trig, math::sincos_f32>::call(d);
            sn = v[0];
            cs = v[1];
        }
#else
        sn = math::sin(d);
        cs = math::cos(d);
#endif
        y = math::fma(k, sn, f * cs);
        dy = math::fma(-f, sn, k * cs);
    }
    // G(d)=(f(c+d)-f(c)-k*d)/d^2 and its derivatives at fixed c.
    template <int Derivative>
    JNP_HD JNP_FORCEINLINE static float series(float f, float k, float d) {
        const float z = d * d;
        if constexpr (Derivative == 0) {
            return math::fma(k * d, trig_series<3, 0, 5>(z), f * trig_series<2, 0, 6>(z));
        } else if constexpr (Derivative == 1) {
            return math::fma(f * d, trig_series<4, 1, 5>(z), k * trig_series<3, 1, 5>(z));
        } else {
            return math::fma(k * d, trig_series<5, 2, 4>(z), f * trig_series<4, 2, 5>(z));
        }
    }
    JNP_HD JNP_FORCEINLINE static float eval_impl(float f, float k, float s, int n, float a,
                                                        float t) {
        float h = math::fma(a, t, s), v = math::fma(2 * a, t, s), d = t * h;
        if (n == 3) {
            float y, dy;
            sc(f, k, d, y, dy);
            return -math::fma(v * v, dy, 6 * a * y);
        }
        if (math::fabs(d) <= 1.f) {
            float g = series<0>(f, k, d);
            if (n == 0) {
                return math::fma(h * h, g, a * k);
            }
            float gd = series<1>(f, k, d), first = h * math::fma(h * v, gd, 2 * a * g);
            if (n == 1) {
                return first;
            }
            const float second = 2 * a * math::fma(h * (2 * v + h), gd, a * g);
            return math::fma(t, math::fma(h * h * v * v, series<2>(f, k, d), second), 3 * first);
        }
        float y, dy;
        sc(f, k, d, y, dy);
        if (n == 0) {
            return math::fast_div(math::fast_div(y - f, t) - k * s, t);
        }
        if (n == 1) {
            return math::sign(t) * math::fma(t, math::fma(v, dy, k * s), -2 * (y - f));
        }
        return math::fma(-t * v * v, y, s * (k - dy));
    }
    using Eval = Dispatch<Policy::eval, eval_impl>;
    JNP_HD JNP_FORCEINLINE static float root_impl(float f, float k, float s, int n, float a,
                                                        float x, float z, float fx, float fz) {
        return math::illinois_root<32, 14>([=](float t) { return Eval::call(f, k, s, n, a, t); }, x, z,
                                     fx, fz);
    }
    using Root = Dispatch<Policy::root, root_impl>;
    JNP_HD JNP_FORCEINLINE static void segment(float f, float k, float s, Hull<float> &o, float a,
                                                     float x, float z) {
        float gl = Eval::call(f, k, s, 3, a, x), gr = Eval::call(f, k, s, 3, a, z);
        bool bend = math::crosses(gl, gr);
        if (!bend && (x == 0 || z == 0)) {
            return;
        }
        float vl = Eval::call(f, k, s, 1, a, x), vr = Eval::call(f, k, s, 1, a, z);
        if (vl != 0 && vr != 0 && gl != 0 && gr != 0) {
            bool cross = math::crosses(vl, vr), neg = x < 0, nl = neg ^ (vl < 0);
            bool second = (neg != (math::fma(2 * a, (x + z) * .5f, s) < 0)) != (gl < 0);
            bool unique = x == 0 || z == 0 || (!bend && cross) || (cross && nl != second);
            if (!unique && !bend && nl != second) {
                return;
            }
            if (unique) {
                if (cross) {
                    o.add(Eval::call(f, k, s, 0, a, Root::call(f, k, s, 1, a, x, z, vl, vr)));
                }
                return;
            }
        }
        float cut = bend ? Root::call(f, k, s, 3, a, x, z, gl, gr) : z;
        for (int i = 0; i < 2; ++i) {
            float b = i ? cut : x, e = i ? z : cut;
            math::refine_monotone<false>(
                b, e, [=](int n, float t) { return Eval::call(f, k, s, n, a, t); },
                [=](int n, float l, float r, float fl, float fr) {
                    return Root::call(f, k, s, n, a, l, r, fl, fr);
                },
                [&](float t) { o.add(Eval::call(f, k, s, 0, a, t)); });
            if (cut < z) {
                o.add(Eval::call(f, k, s, 0, a, cut));
            }
        }
    }
    // Stable inverse on the selected side of the vertex.
    // The displacement is monotone between x and z.
    JNP_HD JNP_FORCEINLINE static Vec<float, 2> clip_face(float s, float a, float x, float z,
                                                            float yl, float yu) {
        float dx = math::disp(s, a, x), dz = math::disp(s, a, z);
        bool up = dx < dz;
        float low = math::fmin(dx, dz), high = math::fmax(dx, dz);
        if (yl > high || yu < low) {
            return {{pos_inf<float>(), -pos_inf<float>()}};
        }
        if (yl > low) {
            float t = math::quadratic_preimage_on_branch(s, a, yl, up);
            if (up) {
                x = t;
            } else {
                z = t;
            }
        }
        if (yu < high) {
            float t = math::quadratic_preimage_on_branch(s, a, yu, up);
            if (up) {
                z = t;
            } else {
                x = t;
            }
        }
        return {{x, z}};
    }
    // Return the first active interval after the cursor on this monotone piece.
    // Search one complete period on each side of the two envelope turning points
    // and at each boundary. An intervening period attains both envelope levels.
    JNP_HD JNP_FORCEINLINE static Vec<float, 2> band_impl(float f, float k, float s, float a,
                                                            float x, float z, float yl, float yu,
                                                            float cursor) {
        auto clipped = clip_face(s, a, x, z, yl, yu);
        x = clipped[0];
        z = clipped[1];
        if (x > z) {
            return clipped;
        }
        float dx = math::disp(s, a, x), dz = math::disp(s, a, z);
        bool up = dx < dz;
        float b = math::fmax(x, cursor), e = z;
        if (math::fabs(dz - dx) > 6 * pi) {
            b = z;
            e = z;
            for (int j = 0; j < 4; ++j) {
                float t = j == 0   ? x
                          : j == 1 ? z
                                   : math::fast_div(2 * ((j == 2 ? 1.f : -1.f) - f), k * s);
                if (!(x <= t && t <= z)) {
                    continue;
                }
                float d = math::disp(s, a, t), ld = math::fmax(math::fmin(dx, dz), d - 2 * pi),
                      ud = math::fmin(math::fmax(dx, dz), d + 2 * pi);
                float start =
                    up ? (ld <= dx ? x : math::quadratic_preimage_on_branch(s, a, ld, up))
                       : (ud >= dx ? x : math::quadratic_preimage_on_branch(s, a, ud, up));
                float stop = up ? (ud >= dz ? z : math::quadratic_preimage_on_branch(s, a, ud, up))
                                : (ld <= dz ? z : math::quadratic_preimage_on_branch(s, a, ld, up));
                start = math::fmax(start, cursor);
                if (stop > start && (start < b || (start == b && stop > e))) {
                    b = start;
                    e = stop;
                }
            }
        }
        return {{b, e}};
    }
    using Band = Dispatch<Policy::band, band_impl>;
    JNP_HD JNP_FORCEINLINE static bool has(float f, float k, float low, float high,
                                                 float sign) {
        if (low > high) {
            return false;
        }
        float y, dy;
        sc(f, k, low, y, dy);
        float dist = math::atan2(sign * dy, sign * y);
        if (dist < 0) {
            dist += 2 * pi;
        }
        return dist <= high - low;
    }
    JNP_HD JNP_FORCEINLINE static bool reaches(float maximum, float f, float k, float low,
                                                     float high, float sign) {
        if (low > high) {
            return false;
        }
        if (math::fabs(maximum) < 8 && low >= -4 && high <= 4) {
            float phase = sign > 0 ? maximum : maximum - pi;
            // The nearest occurrence to the midpoint is also nearest to this
            // interval.
            float mid = (low + high) * .5f;
            float turns = math::round((mid - phase) * (0.5f / pi));
            float target = math::fma(turns, 2 * pi, phase);
            float reach = math::fmin(target - low, high - target);
            if (math::fabs(reach) > 3.e-6f) {
                return reach >= 0;
            }
        }
        return has(f, k, low, high, sign);
    }
    // Value and derivative of the moving-face quotient, including its center
    // limit.
    JNP_HD JNP_FORCEINLINE static Vec<float, 2> jet(float f, float k, float s, float a, float t) {
        float h = math::fma(a, t, s), v = math::fma(2 * a, t, s), d = t * h;
        if (math::fabs(d) <= 1) {
            float g = series<0>(f, k, d);
            return {
                {math::fma(h * h, g, a * k), h * math::fma(h * v, series<1>(f, k, d), 2 * a * g)}};
        }
        float y, dy;
        sc(f, k, d, y, dy);
        float value = math::fast_div(math::fast_div(y - f, t) - k * s, t);
        return {{value, math::fast_div(math::fast_div(math::fma(v, dy, -k * s), t) - 2 * value, t)}};
    }
    JNP_HD JNP_FORCEINLINE static void cubic(float f, float k, float s, float a, float x,
                                                   float z, Hull<float> &o) {
        if (x == z) {
            if (x != 0) {
                o.add(jet(f, k, s, a, x)[0]);
            }
            return;
        }
        float step = (z - x) * .25f;
        const float vx = math::fabs(math::fma(2 * a, x, s));
        const float vz = math::fabs(math::fma(2 * a, z, s));
        const float v = math::fmax(math::fabs(s), math::fmax(vx, vz));
        float vv = v * v, A = math::fabs(a);
        float third = v * (vv * (vv + 20 * A) + 60 * A * A) * .05f;
        float sixth = vv * (vv * (vv + 30 * A) + 180 * A * A) + 120 * A * A * A;
        float t0 = x;
        auto left = jet(f, k, s, a, x);
        o.add(left[0]);
        for (int i = 1; i <= 4; ++i) {
            float t = i == 4 ? z : math::fma(static_cast<float>(i), step, x);
            auto right = jet(f, k, s, a, t);
            float h = t - t0, h2 = h * h, margin = h2 * third * .125f;
            o.add(right[0]);
            if (math::fmin(left[1], right[1]) <= margin && math::fmax(left[1], right[1]) >= -margin) {
                float err = sixth * h2 * h2 * (1.f / 11520.f);
                // Keep the Hermite derivative in displacement units until evaluation.
                float d0 = left[1] * h, d2 = right[1] * h, span = right[0] - left[0];
                float d1 = 3 * span - (d0 + d2), B = d1 - d0, C = d0 - 2 * d1 + d2;
                float low = math::fmin(left[0], right[0]), high = math::fmax(left[0], right[0]);
                if (math::fmin(math::fmin(d0, d2), d1) < 0 && math::fmax(math::fmax(d0, d2), d1) > 0) {
                    float disc = math::fma(-C, d0, B * B);
                    if (disc >= 0) {
                        float q = -B - math::copysign(math::sqrt(disc), B);
                        for (int j = 0; j < 2; ++j) {
                            float u = j ? (q != 0 ? math::fast_div(d0, q) : 0)
                                        : (C != 0 ? math::fast_div(q, C) : 0);
                            if (u > 0 && u < 1) {
                                const float val =
                                    math::fma(u, math::fma(u, math::fma(u, C / 3, B), d0), left[0]);
                                low = math::fmin(low, val);
                                high = math::fmax(high, val);
                            }
                        }
                    }
                }
                o.add(low - err);
                o.add(high + err);
            }
            t0 = t;
            left = right;
        }
    }
    JNP_HD JNP_FORCEINLINE static Interval<float> run(float maximum, float f, float k, float s,
                                                      float al, float au, float l, float r,
                                                      float yl, float yu) {
        auto o = Hull<float>::empty();
        for (int b = 0; b < 2; ++b) {
            if (b && al == au) {
                break;
            }
            float a = b ? au : al;
            math::add_center_limit(o, s, a, al, au, l, r, yl, yu, 0.f,
                                   [=](float ac) { return math::fma(-.5f * f, s * s, ac * k); });
            const float vmax = math::fmax(math::fabs(math::fma(2 * a, l, s)),
                                          math::fabs(math::fma(2 * a, r, s)));
            if ((r - l) * vmax < 12 && (r - l) * (r - l) * math::fabs(a) < 12) {
                float v = a != 0 ? math::clamp(math::fast_div(-s, 2 * a), l, r) : r;
                for (int i = 0; i < 2; ++i) {
                    float x = i ? v : l, z = i ? r : v;
                    if (x >= z) {
                        continue;
                    }
                    auto active = clip_face(s, a, x, z, yl, yu);
                    x = active[0];
                    z = active[1];
                    if (x <= z) {
                        cubic(f, k, s, a, x, z, o);
                    }
                }
                continue;
            }
            float vertex = a != 0 ? math::fast_div(-s, 2 * a) : 0, x = l;
            while (x < r) {
                float z = x < 0 ? 0 : r;
                if (x < vertex && vertex < z) {
                    z = vertex;
                }
                float cursor = x;
                while (cursor < z) {
                    auto active = Band::call(f, k, s, a, x, z, yl, yu, cursor);
                    float t = active[0], end = active[1];
                    if (!(t < end)) {
                        if (t == end && t != 0) {
                            o.add(Eval::call(f, k, s, 0, a, t));
                        }
                        break;
                    }
                    float db = math::disp(s, a, t), de = math::disp(s, a, end), y, dy, ye, dye;
                    bool up = db < de;
                    sc(f, k, db, y, dy);
                    sc(f, k, de, ye, dye);
                    bool one = math::fabs(de - db) < pi && !math::crosses(y, ye);
                    float ph = one ? 0 : math::atan2(y, dy), step = up ? pi : -pi;
                    float d = up ? (ph < 0 ? -ph : pi - ph) : (ph > 0 ? -ph : -pi - ph);
                    o.add(Eval::call(f, k, s, 0, a, t));
                    for (int i = 0; i < 9; ++i) {
                        float delta = math::fma(static_cast<float>(i), step, d), next = end;
                        if (!one && (up ? delta < de - db : delta > de - db)) {
                            next = math::fmin(
                                end, math::quadratic_preimage_on_branch(s, a, db + delta, up));
                            if (next <= t) {
                                continue;
                            }
                        }
                        segment(f, k, s, o, a, t, next);
                        o.add(Eval::call(f, k, s, 0, a, next));
                        if (next == end) {
                            break;
                        }
                        t = next;
                    }
                    cursor = end;
                    if (cursor < z && math::fabs(math::disp(s, a, z) - math::disp(s, a, x)) <= 6 * pi) {
                        break;
                    }
                }
                x = z;
            }
        }
        for (int j = 0; j < 2; ++j) {
            float d = j == 0 ? yl : yu;
            if (!math::isfinite(d)) {
                continue;
            }
            float y, dy;
            sc(f, k, d, y, dy);
            bool small = math::fabs(d) <= 1;
            float g = small ? series<0>(f, k, d) : 0;
            float diff = small ? d * math::fma(d, g, k) : y - f;
            for (int i = 0; i < 3; ++i) {
                float t = i == 0 ? l : i == 1 ? r : math::fast_div(2 * diff, k * s);
                if (math::check_constant_level(s, al, au, l, r, d, t)) {
                    if (small) {
                        float h = math::fast_div(d, t);
                        const float adjusted = math::fast_div(math::fma(-s, t, d), t);
                        o.add(math::fma(h * h, g, k * math::fast_div(adjusted, t)));
                    } else {
                        o.add(math::fast_div(math::fast_div(diff, t) - k * s, t));
                    }
                }
            }
        }
        // Along a trigonometric crest, the stationary quotient has a minimum.
        // Along a trough, it has a maximum. Both are saddles in the face interior.
        for (int i = 0; i < 2; ++i) {
            float t = i ? r : l;
            if (t == 0) {
                continue;
            }
            const float low = math::fmax(yl, math::disp(s, al, t));
            const float high = math::fmin(yu, math::disp(s, au, t));
            for (int j = 0; j < 2; ++j) {
                float sign = j ? 1.f : -1.f;
                float diff = sign * f > 0 ? sign * math::fast_div(k * k, 1 + sign * f) : sign - f;
                float val = math::fast_div(math::fast_div(diff, t) - k * s, t);
                if ((j ? val > o.hi : val < o.lo) && reaches(maximum, f, k, low, high, sign)) {
                    if (j) {
                        o.hi = val;
                    } else {
                        o.lo = val;
                    }
                }
            }
        }
        // If the supplied range admits only the center, the fixed term
        // encloses its image for every choice of quadratic coefficient.
        if (o.lo > o.hi) {
            return {0.f, 0.f};
        }
        return o.interval();
    }
};
template <int Order, class Policy = PeriodicPolicy>
JNP_HD JNP_FORCEINLINE Interval<float> periodic(float c, float s, float al, float au, float l,
                                                float r, float yl, float yu) {
    auto sc = math::sincos(c);
    return PeriodicSearch<Policy>::run((Order == 0 ? 1.5707963267948966f : 0.f) - c, sc[Order],
                                       Order == 0 ? sc[1] : -sc[0], s, al, au, l, r, yl - c,
                                       yu - c);
}

} // namespace detail

template <Scalar T, bool IsCos> struct Trig {
    using Scalar = T;

  private:
    static constexpr int order = IsCos ? 1 : 0;

  public:
    template <int Deg> JNP_HD JNP_FORCEINLINE static Jet<T, Deg> native_jet(T c) {
        static_assert(Deg >= 1 && Deg <= 3);
        const auto center = math::sincos(c);
        Jet<T, Deg> result{};
        result.coeffs[0] = detail::trig_derivative<order>(center);
        if constexpr (Deg >= 2) {
            result.coeffs[1] = detail::trig_derivative<order + 1>(center);
        }
        if constexpr (Deg == 3) {
            result.coeffs[2] = -result.coeffs[0] / T(2);
        }
        return result;
    }

    template <int Deg> JNP_HD JNP_FORCEINLINE static Interval<T> ratio(T c, T x) {
        static_assert(Deg >= 1 && Deg <= 3);
        const auto jet = native_jet<2>(c);
        const T fx = detail::trig_derivative<order>(math::sincos(x));
        return detail::trig_endpoint<Deg>(jet.coeffs[0], jet.coeffs[1], x - c, fx);
    }

  private:
    JNP_HD JNP_FORCEINLINE static Interval<T> reflection(T k, T t) {
        const T value = math::fast_div(-k, t);
        return detail::trig_padded<2>(detail::TrigRatio<T>{value, math::fabs(value)});
    }

    JNP_HD JNP_FORCEINLINE static Interval<T> side(T s, T k, T reach, T first, T x, bool clipped) {
        if (clipped && math::fabs(reach) >= math::fabs(first)) {
            return reflection(k, first);
        }
        Interval<T> bounds;
        if (math::fabs(reach) <= T(1)) {
            bounds = detail::trig_padded<2>(detail::trig_near<2>(s, k, reach));
        } else {
            const T fx = detail::trig_derivative<order>(math::sincos(x));
            bounds = rules::far_quadratic(fx - s, k, reach, math::fabs(fx) + math::fabs(s), T(4));
        }
        if (math::fabs(reach) >= math::fabs(first)) {
            bounds = interval::hull(bounds, reflection(k, first));
            const T period = math::copysign(T(2) * detail::trig_pi<T>(), first);
            const T turns = math::floor(math::fast_div(reach - first, period));
            if (turns >= T(1)) {
                bounds = interval::hull(bounds, reflection(k, math::fma(turns, period, first)));
            }
        }
        return bounds;
    }

  public:
    JNP_HD JNP_FORCEINLINE static Interval<T> scalar_quadratic(T c, Interval<T> dom,
                                                               const Jet<T, 2> &jet) {
        const T s = jet.coeffs[0], k = jet.coeffs[1];
        const T l = dom.lo - c, r = dom.hi - c;
        constexpr T period = T(2) * detail::trig_pi<T>();
        // For u=t/2 the derivative numerator factors into
        // 4(u cos u - sin u)(k cos u - s sin u). At tan u=u, t²R''=2(R-R(0)),
        // so that family cannot improve the hull containing R(0). At every
        // reflection (second factor zero), R=-k/t, monotone on each half-line.
        const T principal = T(2) * math::atan(math::fast_div(k, s));
        const T left = principal < T(0) ? principal : principal - period;
        const T right = principal > T(0) ? principal : principal + period;
        // Two clipped reflections suffice for symmetric boxes or once both
        // contacts are present. For k=0 the center is itself a reflection.
        const bool clipped = -l == r || (l <= left && r >= right);
        const auto a = side(s, k, l, left, dom.lo, clipped);
        const auto b = side(s, k, r, right, dom.hi, clipped);
        return interval::hull(Interval<T>::point(-s / T(2)), interval::hull(a, b));
    }

    template <int Deg> JNP_HD JNP_FORCEINLINE static Interval<T> top_coeff(T c, Interval<T> dom) {
        static_assert(Deg >= 1 && Deg <= 3);
        const auto jet = native_jet<2>(c);
        const T s = jet.coeffs[0];
        const T k = jet.coeffs[1];
        const auto a = math::sincos(dom.lo);
        const auto b = math::sincos(dom.hi);
        const T ta = dom.lo - c;
        const T tb = dom.hi - c;
        constexpr T window = detail::trig_phase_window<T>();
        T turning = T(0);
        if constexpr (Deg == 2) {
            // The zero of f' nearest the midpoint defines the Theorem 2 window.
            constexpr T pi = detail::trig_pi<T>();
            const T delta = math::atan(k / s);
            const T turns = math::round(((ta + tb) / T(2) - delta) / pi);
            turning = delta + turns * pi;
            if (!(ta >= turning - window && tb <= turning + window)) {
                return detail::trig_range<order, Deg>(dom, a, b);
            }
        } else {
            const T ga = detail::trig_derivative<order + Deg + 1>(a);
            const T gb = detail::trig_derivative<order + Deg + 1>(b);
            const bool same = (ga >= T(0) && gb >= T(0)) || (ga <= T(0) && gb <= T(0));
            if (!(dom.hi - dom.lo < window && same)) {
                return detail::trig_range<order, Deg>(dom, a, b);
            }
        }
        const auto left = detail::trig_endpoint<Deg>(s, k, ta, detail::trig_derivative<order>(a));
        const auto right = detail::trig_endpoint<Deg>(s, k, tb, detail::trig_derivative<order>(b));
        Interval<T> bounds{math::fmin(left.lo, right.lo), math::fmax(left.hi, right.hi)};
        if constexpr (Deg == 2) {
            const auto peak = detail::trig_quadratic_offset(s, k, math::clamp(T(2) * turning, ta, tb));
            bounds = {math::fmin(bounds.lo, peak.lo), math::fmax(bounds.hi, peak.hi)};
        }
        return bounds;
    }

    JNP_HD JNP_FORCEINLINE static Interval<T> image(Interval<T> dom) {
        return detail::trig_range<order, 0>(dom, math::sincos(dom.lo), math::sincos(dom.hi));
    }

    JNP_HD JNP_FORCEINLINE static Interval<T> path_slope(Interval<T> v, Interval<T> u) {
        const auto dom = interval::hull(v, u);
        return detail::trig_range<order, 1>(dom, math::sincos(dom.lo), math::sincos(dom.hi));
    }
};

template <Scalar T> using Sin = Trig<T, false>;
template <Scalar T> using Cos = Trig<T, true>;

template <bool IsCos> struct TrigSharp : Trig<float, IsCos> {
    static constexpr bool sharp_affine_remainder = true;

    JNP_HD JNP_FORCEINLINE static Interval<float> sharp_quadratic(const Prepared<float, 1, 2> &p) {
        const auto [lo, hi] = p.X[0];
        const auto [al, au] = p.a[0];
        const auto [yl, yu] = p.restriction;
        const float c = p.r[0];
        const float g = p.r[1];
        if (!(al <= au && lo <= 0.f && 0.f <= hi && yl <= c && c <= yu && math::isfinite(c) &&
              math::isfinite(g))) {
            return Interval<float>::nan();
        }
        return detail::periodic<IsCos ? 1 : 0>(c, g, al, au, lo, hi, yl, yu);
    }
};

using SinSharp = TrigSharp<false>;
using CosSharp = TrigSharp<true>;

} // namespace jnp::prim
