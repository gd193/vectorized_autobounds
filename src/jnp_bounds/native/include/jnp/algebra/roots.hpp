#pragma once

#include "jnp/math/binary_scale.hpp"

namespace jnp::roots {

namespace detail {

template <Scalar T> JNP_HD JNP_FORCEINLINE T divide(T a, T b) { return a / (b == T(0) ? T(1) : b); }

template <int Divisor> JNP_HD JNP_FORCEINLINE int floor_div(int a) {
    return a / Divisor - static_cast<int>(a % Divisor < 0);
}

template <Scalar T> struct DistanceEvaluation {
    T value, derivative, dual;
};

template <Scalar T, int Dim>
JNP_HD JNP_FORCEINLINE DistanceEvaluation<T> evaluate_distance(T delta, T c, const Vec<T, Dim> &v,
                                                               const Vec<T, Dim> &z, T mu0) {
    T value = c;
    T derivative = T(0);
    T numerator = c;
    [&]<usize... I>(index_sequence<I...>) {
        const auto axis = [&]<usize K>() {
            const T inverse = divide(T(1), z[K] + delta);
            const T x = (v[K] / T(2)) * inverse;
            const T ratio = (mu0 + delta) * inverse;
            value = value - ((z[K] + mu0 + T(2) * delta) * x) * x;
            derivative = derivative + T(2) * ratio * x * x;
            numerator = numerator - (v[K] / T(2)) * x;
        };
        (axis.template operator()<I>(), ...);
    }(make_index_sequence<Dim>{});
    return {value, derivative, divide(numerator, mu0 + delta)};
}

} // namespace detail

template <Scalar T, int Steps> JNP_HD JNP_FORCEINLINE T cubic_bound(T k0, T k1, T k2, T k3) {
    static_assert(Steps >= 0);
    if (!(math::isfinite(k0) && math::isfinite(k1) && math::isfinite(k2) && math::isfinite(k3) &&
          k0 >= T(0) && k1 >= T(0) && k2 >= T(0) && k3 >= T(0))) {
        return quiet_nan<T>();
    }
    if (k0 == T(0)) {
        return T(0);
    }
    const int e0 = math::frexp_exponent(k0);
    constexpr int no_shift = 4096;
    int shift = no_shift;
    if (k1 > T(0)) {
        shift = e0 - math::frexp_exponent(k1);
    }
    if (k2 > T(0)) {
        const int candidate = detail::floor_div<2>(e0 - math::frexp_exponent(k2));
        shift = candidate < shift ? candidate : shift;
    }
    if (k3 > T(0)) {
        const int candidate = detail::floor_div<3>(e0 - math::frexp_exponent(k3));
        shift = candidate < shift ? candidate : shift;
    }
    if (shift == no_shift) {
        return pos_inf<T>();
    }

    // Solve for t = r / 2**shift in the equation divided by 2**e0.
    const T m0 = math::frexp_fraction(k0);
    const T a = math::ldexp_scale(k1, shift - e0) / m0;
    const T b = math::ldexp_scale(k2, 2 * shift - e0) / m0;
    const T c = math::ldexp_scale(k3, 3 * shift - e0) / m0;
    T t = T(1) / math::fmax(a, math::fmax(math::sqrt(b), math::cbrt(c)));
    for (int i = 0; i < Steps; ++i) {
        const T value = t * (a + t * (b + t * c));
        const T derivative = a + t * (T(2) * b + t * T(3) * c);
        t = math::fmax(T(0), t - (value - T(1)) / derivative);
    }
    const T value = t * (a + t * (b + t * c));
    return math::ldexp_scale(t * math::fmin(T(1), T(1) / value), shift);
}

template <Scalar T, int Dim, int Steps>
JNP_HD JNP_FORCEINLINE T quadratic_distance(T c, const Vec<T, Dim> &v, const Vec<T, Dim> &lam,
                                            T error) {
    static_assert(Dim >= 1 && Steps >= 0);
    bool valid = math::isfinite(c) && c >= T(0) && math::isfinite(error) && error >= T(0);
    Vec<T, Dim> a{};
    T amin = pos_inf<T>();
    T vscale = T(0);
    const auto check = [&]<usize K>() {
        a[K] = lam[K] - error;
        valid = valid && math::isfinite(v[K]) && math::isfinite(lam[K]) && math::isfinite(a[K]);
        amin = math::fmin(amin, a[K]);
        vscale = math::fmax(vscale, math::fabs(v[K]));
    };
    [&]<usize... I>(index_sequence<I...>) {
        (check.template operator()<I>(), ...);
    }(make_index_sequence<Dim>{});
    if (!valid) {
        return quiet_nan<T>();
    }
    if (c == T(0)) {
        return T(0);
    }
    const T mu0 = math::fmax(T(0), -amin);
    Vec<T, Dim> z{};
    bool singular = false;
    T boundary_value = c;
    T boundary_norm = T(0);
    T norm_sq = T(0);
    const auto boundary = [&]<usize K>() {
        z[K] = a[K] + mu0;
        if (z[K] == T(0)) {
            singular = singular || v[K] != T(0);
        } else {
            const T x = (v[K] / T(2)) / z[K];
            boundary_value = boundary_value - ((z[K] + mu0) * x) * x;
            boundary_norm = boundary_norm + x * x;
        }
        if (vscale != T(0)) {
            const T scaled = v[K] / vscale;
            norm_sq = norm_sq + scaled * scaled;
        }
    };
    [&]<usize... I>(index_sequence<I...>) {
        (boundary.template operator()<I>(), ...);
    }(make_index_sequence<Dim>{});
    if (!singular && boundary_value >= T(0)) {
        if (mu0 == T(0)) {
            return boundary_value > T(0) ? pos_inf<T>() : math::sqrt(boundary_norm);
        }
        return math::sqrt(math::fmax(T(0), boundary_norm + boundary_value / mu0));
    }

    const T norm = vscale * math::sqrt(norm_sq);
    const T half = norm / T(2);
    // Evaluate hypot(half, sqrt(c)*sqrt(mu0)) without squaring large values.
    const T other = math::sqrt(c) * math::sqrt(mu0);
    const T scale = math::fmax(half, other);
    T hyp = T(0);
    if (scale != T(0)) {
        const T u = half / scale;
        const T w = other / scale;
        hyp = scale * math::sqrt(u * u + w * w);
    }
    T hi = (norm / c) * (half + hyp);
    T lo = T(0);
    T best = T(0);
    T delta = hi + T(0);
    for (int i = 0; i < Steps; ++i) {
        const auto step = detail::evaluate_distance(delta, c, v, z, mu0);
        best = math::fmax(best, step.dual);
        if (step.value < T(0)) {
            lo = delta;
        } else {
            hi = delta;
        }
        const T newton = delta - detail::divide(step.value, step.derivative);
        delta = lo + (hi - lo) / T(2);
        if (math::isfinite(newton) && step.derivative > T(0) && lo < newton && newton < hi) {
            delta = newton;
        }
    }
    const auto step = detail::evaluate_distance(delta, c, v, z, mu0);
    return math::sqrt(math::fmax(best, step.dual));
}

} // namespace jnp::roots
