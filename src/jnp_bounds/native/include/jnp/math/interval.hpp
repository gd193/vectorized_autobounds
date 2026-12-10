#pragma once

#include "jnp/core/types.hpp"
#include "jnp/math/scalar.hpp"

namespace jnp::interval {

namespace detail {

template <Scalar T> JNP_HD JNP_FORCEINLINE bool has_nan(Interval<T> value) {
    return math::isnan(value.lo) || math::isnan(value.hi);
}

// Warp's host min/max keep the first argument when endpoints compare equal.
template <Scalar T> JNP_HD JNP_FORCEINLINE T min(T a, T b) {
#if defined(__CUDA_ARCH__)
    return math::fmin(a, b);
#else
    return a <= b || math::isnan(b) ? a : b;
#endif
}

template <Scalar T> JNP_HD JNP_FORCEINLINE T max(T a, T b) {
#if defined(__CUDA_ARCH__)
    return math::fmax(a, b);
#else
    return a >= b || math::isnan(b) ? a : b;
#endif
}

template <Scalar T> JNP_HD JNP_FORCEINLINE bool zero_inf(T a, T b) {
    return (a == T(0) && math::fabs(b) == pos_inf<T>()) ||
           (b == T(0) && math::fabs(a) == pos_inf<T>());
}

} // namespace detail

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> neg(Interval<T> value) {
    return {-value.hi, -value.lo};
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> hull(Interval<T> a, Interval<T> b) {
    if (detail::has_nan(a) || detail::has_nan(b)) {
        return Interval<T>::nan();
    }
    return {detail::min(a.lo, b.lo), detail::max(a.hi, b.hi)};
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> outward_step(Interval<T> value) {
    return {math::nextafter_outward<false>(value.lo), math::nextafter_outward<true>(value.hi)};
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> intersect(Interval<T> a, Interval<T> b) {
    const T lo = detail::max(a.lo, b.lo);
    const T hi = detail::min(a.hi, b.hi);
    if (detail::has_nan(a) || detail::has_nan(b) || lo > hi) {
        return Interval<T>::nan();
    }
    return {lo, hi};
}

template <bool Upper, Scalar T> JNP_HD JNP_FORCEINLINE T add_endpoint(T a, T b) {
#if defined(__CUDA_ARCH__)
    if constexpr (same_as<T, float>) {
        return Upper ? __fadd_ru(a, b) : __fadd_rd(a, b);
    } else {
        return Upper ? __dadd_ru(a, b) : __dadd_rd(a, b);
    }
#else
    // Keep each TwoSum intermediate rounded to T.
    const volatile T h = a + b;
    const volatile T v = h - a;
    const volatile T hv = h - v;
    const volatile T av = a - hv;
    const volatile T bv = b - v;
    const T error = av + bv;
    const bool inward = Upper ? error > T(0) : error < T(0);
    const bool overflow = h == (Upper ? -pos_inf<T>() : pos_inf<T>());
    const bool finite_inputs = math::isfinite(a) && math::isfinite(b);
    const bool adjust = inward || (finite_inputs && (overflow || math::isnan(error)));
    return adjust ? math::nextafter_outward<Upper>(T(h)) : T(h);
#endif
}

template <bool Upper, Scalar T> JNP_HD JNP_FORCEINLINE T mul_raw(T a, T b) {
#if defined(__CUDA_ARCH__)
    if constexpr (same_as<T, float>) {
        return Upper ? __fmul_ru(a, b) : __fmul_rd(a, b);
    } else {
        return Upper ? __dmul_ru(a, b) : __dmul_rd(a, b);
    }
#else
    // Warp shares the host product path between raw and checked callers.
    const T h = detail::zero_inf(a, b) ? T(0) : a * b;
    const bool exact = a == T(0) || b == T(0) || math::fabs(a) == T(1) || math::fabs(b) == T(1) ||
                       !(math::isfinite(a) && math::isfinite(b));
    return exact ? h : math::nextafter_outward<Upper>(h);
#endif
}

template <bool Upper, Scalar T> JNP_HD JNP_FORCEINLINE T mul_endpoint(T a, T b) {
#if defined(__CUDA_ARCH__)
    if (detail::zero_inf(a, b)) {
        return T(0);
    }
#endif
    return mul_raw<Upper>(a, b);
}

template <bool Upper, Scalar T> JNP_HD JNP_FORCEINLINE T recip_endpoint(T x) {
#if defined(__CUDA_ARCH__)
    if constexpr (same_as<T, float>) {
        return Upper ? __fdiv_ru(1.0f, x) : __fdiv_rd(1.0f, x);
    } else {
        return Upper ? __ddiv_ru(1.0, x) : __ddiv_rd(1.0, x);
    }
#else
    const T h = T(1) / x;
    return math::isinf(x) || math::fabs(x) == T(1) ? h : math::nextafter_outward<Upper>(h);
#endif
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> add(Interval<T> a, Interval<T> b) {
    return {add_endpoint<false>(a.lo, b.lo), add_endpoint<true>(a.hi, b.hi)};
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> sub(Interval<T> a, Interval<T> b) {
    return add(a, neg(b));
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> mul_points(T a, T b) {
    return {mul_endpoint<false>(a, b), mul_endpoint<true>(a, b)};
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> mul_point(Interval<T> a, T b) {
    if (detail::has_nan(a)) {
        const auto l = mul_points(a.lo, b);
        const auto u = mul_points(a.hi, b);
        return {detail::min(l.lo, u.lo), detail::max(l.hi, u.hi)};
    }
    const T lo = b >= T(0) ? a.lo : a.hi;
    const T hi = b >= T(0) ? a.hi : a.lo;
    return {mul_endpoint<false>(lo, b), mul_endpoint<true>(hi, b)};
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> mul(Interval<T> a, Interval<T> b) {
    if constexpr (same_as<T, float>) {
        // Keep zero endpoints on the four-corner path to preserve signed zeros.
        if (a.lo <= a.hi && b.lo <= b.hi && b.lo != T(0) && b.hi != T(0)) {
            const bool positive = a.lo > T(0);
            if (positive || a.hi < T(0)) {
                const T left = positive ? b.lo : b.hi;
                const T right = positive ? b.hi : b.lo;
                return {
                    mul_endpoint<false>(left >= T(0) ? a.lo : a.hi, left),
                    mul_endpoint<true>(right >= T(0) ? a.hi : a.lo, right),
                };
            }
        }
    }
    const auto l = mul_point(a, b.lo);
    const auto u = mul_point(a, b.hi);
    return {detail::min(l.lo, u.lo), detail::max(l.hi, u.hi)};
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> square(Interval<T> a) {
    const T left = math::fabs(a.lo);
    const T right = math::fabs(a.hi);
    const T near = detail::min(left, right);
    const T far = detail::max(left, right);
    const bool contains_zero = a.lo <= T(0) && a.hi >= T(0);
    const T lo = contains_zero ? T(0) : detail::max(T(0), mul_raw<false>(near, near));
    return {lo, mul_raw<true>(far, far)};
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> cube(Interval<T> a) {
    const auto left = mul_point(mul_points(a.lo, a.lo), a.lo);
    const auto right = mul_point(mul_points(a.hi, a.hi), a.hi);
    return {left.lo, right.hi};
}

namespace detail {

template <Scalar T>
JNP_HD JNP_FORCEINLINE Interval<T> nonneg_products(Interval<T> a, Interval<T> m) {
    return {
        mul_raw<false>(a.lo, a.lo >= T(0) ? m.lo : m.hi),
        mul_raw<true>(a.hi, a.hi >= T(0) ? m.hi : m.lo),
    };
}

// Square the leading binary prefix, then append the current bit.
template <int Exp, Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> point_power(Interval<T> base) {
    if constexpr (Exp == 1) {
        return base;
    } else {
        const auto value = square(point_power<Exp / 2>(base));
        if constexpr (Exp % 2 == 0) {
            return value;
        } else {
            return mul(value, base);
        }
    }
}

} // namespace detail

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> mul_nonneg(Interval<T> a, Interval<T> m) {
    const auto value = detail::nonneg_products(a, m);
    return detail::has_nan(value) ? mul(a, m) : value;
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> nonneg_mul(Interval<T> m, Interval<T> a) {
    const auto value = detail::nonneg_products(a, m);
    return detail::has_nan(value) ? mul(m, a) : value;
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> point_nonneg(Interval<T> a, T b) {
    const Interval<T> value{mul_raw<false>(a.lo, b), mul_raw<true>(a.hi, b)};
    return detail::has_nan(value) ? mul_point(a, b) : value;
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> reciprocal(Interval<T> value) {
    if (detail::has_nan(value) || value.lo > value.hi) {
        return Interval<T>::nan();
    }
    if (value.lo <= T(0) && value.hi >= T(0)) {
        return Interval<T>::unconstrained();
    }
    return {recip_endpoint<false>(value.hi), recip_endpoint<true>(value.lo)};
}

template <int Exp, Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> int_pow(Interval<T> a) {
    static_assert(Exp >= 0);
    if constexpr (Exp == 0) {
        return Interval<T>::point(T(1));
    } else if constexpr (Exp == 1) {
        return a;
    } else if constexpr (Exp == 2) {
        return square(a);
    } else {
        if (detail::has_nan(a)) {
            return Interval<T>::nan();
        }
        const auto left = detail::point_power<Exp>(Interval<T>::point(a.lo));
        const auto right = detail::point_power<Exp>(Interval<T>::point(a.hi));
        if constexpr (Exp % 2 == 1) {
            return {left.lo, right.hi};
        } else {
            const T lo = a.lo <= T(0) && a.hi >= T(0) ? T(0) : detail::min(left.lo, right.lo);
            return {lo, detail::max(left.hi, right.hi)};
        }
    }
}

namespace normal {

template <Scalar T> JNP_HD JNP_FORCEINLINE bool is_normal(Interval<T> value) {
    return math::isfinite(value.lo) && math::isfinite(value.hi) &&
           (value.lo == T(0) || math::fabs(value.lo) >= tiny_normal<T>()) &&
           (value.hi == T(0) || math::fabs(value.hi) >= tiny_normal<T>());
}

template <Scalar T> JNP_HD JNP_FORCEINLINE bool normal_product(T a, T b) {
    if (!math::isfinite(a) || !math::isfinite(b)) {
        return false;
    }
    if (a == T(0) || b == T(0)) {
        return true;
    }
    const T value = a * b;
    return math::isfinite(value) && math::fabs(value) >= tiny_normal<T>();
}

namespace detail {

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> checked(Interval<T> value) {
    return is_normal(value) ? value : Interval<T>::nan();
}

} // namespace detail

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> add(Interval<T> a, Interval<T> b) {
    const auto value = interval::add(a, b);
    if (!is_normal(value) ||
        (value.lo == T(0) && value.hi == T(0) && (a.lo != -b.lo || a.hi != -b.hi))) {
        return Interval<T>::nan();
    }
    return value;
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> mul_points(T a, T b) {
    if (!normal_product(a, b)) {
        return Interval<T>::nan();
    }
    return detail::checked(interval::mul_points(a, b));
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> mul_point(Interval<T> a, T b) {
    if (!normal_product(a.lo, b) || !normal_product(a.hi, b)) {
        return Interval<T>::nan();
    }
    return detail::checked(interval::mul_point(a, b));
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> mul(Interval<T> a, Interval<T> b) {
    if (!normal_product(a.lo, b.lo) || !normal_product(a.lo, b.hi) || !normal_product(a.hi, b.lo) ||
        !normal_product(a.hi, b.hi)) {
        return Interval<T>::nan();
    }
    return detail::checked(interval::mul(a, b));
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> square(Interval<T> a) {
    if (!normal_product(a.lo, a.lo) || !normal_product(a.hi, a.hi)) {
        return Interval<T>::nan();
    }
    return detail::checked(interval::square(a));
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> reciprocal(Interval<T> a) {
    const auto value = interval::reciprocal(a);
    if (!is_normal(value) || value.lo == T(0) || value.hi == T(0)) {
        return Interval<T>::nan();
    }
    return value;
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> divide(Interval<T> a, Interval<T> b) {
    return normal::mul(a, normal::reciprocal(b));
}

} // namespace normal

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> midpoint_radius_pack(Interval<T> value) {
    const T lo = value.lo;
    const T hi = value.hi;
    if (detail::has_nan(value) || lo > hi) {
        return Interval<T>::nan();
    }
    if (lo == hi) {
        return {lo, T(0)};
    }
    if (math::isinf(lo) || math::isinf(hi)) {
        return {T(0), pos_inf<T>()};
    }
    const T mid = lo * T(0.5) + hi * T(0.5);
    const T dl = add_endpoint<true>(mid, -lo);
    const T du = add_endpoint<true>(hi, -mid);
    return {mid, detail::max(dl, du)};
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> midpoint_radius_unpack(T mid, T rad) {
    return {add_endpoint<false>(mid, -rad), add_endpoint<true>(mid, rad)};
}

} // namespace jnp::interval
