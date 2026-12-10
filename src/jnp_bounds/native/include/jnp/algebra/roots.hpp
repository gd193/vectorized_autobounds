#pragma once

#include "jnp/core/enclosure.hpp"
#include "jnp/math/interval.hpp"
#include "jnp/math/trigonometry.hpp"

namespace jnp::roots {

enum class RootStatus : i32 { Ok = 0, IdenticallyZero = 1, InvalidInput = 2, NumericalFailure = 3 };

template <Scalar T> struct RootResult {
    Vec<T, 3> roots;
    i32 status;
};

template <Scalar T, int Deg> struct LineRestriction {
    Vec<T, Deg> fixed;
    Interval<T> top;
};

namespace detail {

template <Scalar T> struct Binary {
    using UInt = conditional_t<same_as<T, float>, u32, u64>;
    static constexpr int mantissa_bits = same_as<T, float> ? 23 : 52;
    static constexpr int bias = same_as<T, float> ? 127 : 1023;
    static constexpr int special_exponent = 2 * bias + 1;
    static constexpr UInt hidden_bit = UInt(1) << mantissa_bits;
    static constexpr UInt mantissa_mask = hidden_bit - 1;
    static constexpr UInt exponent_mask = UInt(special_exponent) << mantissa_bits;
    static constexpr UInt sign_mask = ~(exponent_mask | mantissa_mask);

    struct Decomposed {
        UInt sign;
        UInt significand;
        int exponent;
    };

    JNP_HD JNP_FORCEINLINE static Decomposed decompose(UInt bits) {
        const UInt sign = bits & sign_mask;
        const int exponent = static_cast<int>((bits & exponent_mask) >> mantissa_bits);
        const UInt fraction = bits & mantissa_mask;
        if (exponent != 0) {
            return {sign, hidden_bit | fraction, exponent};
        }
        // Normalize a nonzero subnormal using its integer significand.
#if defined(__CUDA_ARCH__)
        const int leading = same_as<T, float> ? __clz(static_cast<u32>(fraction))
                                              : __clzll(static_cast<unsigned long long>(fraction));
#else
        const int leading = same_as<T, float>
                                ? __builtin_clz(static_cast<unsigned int>(fraction))
                                : __builtin_clzll(static_cast<unsigned long long>(fraction));
#endif
        const int shift = leading - (static_cast<int>(sizeof(UInt) * 8) - mantissa_bits - 1);
        return {sign, fraction << shift, 1 - shift};
    }
};

template <Scalar T> JNP_HD JNP_FORCEINLINE T exponent_scale(T x) {
    using B = Binary<T>;
    return bit_cast<T>(bit_cast<typename B::UInt>(x) & B::exponent_mask);
}

template <Scalar T> JNP_HD JNP_FORCEINLINE T frexp_fraction(T x) {
    using B = Binary<T>;
    using UInt = typename B::UInt;
    const auto bits = bit_cast<UInt>(x);
    const UInt magnitude = bits & ~B::sign_mask;
    if (magnitude == 0 || magnitude >= B::exponent_mask) {
        return x;
    }
    const auto parts = B::decompose(bits);
    return bit_cast<T>(parts.sign | (UInt(B::bias - 1) << B::mantissa_bits) |
                       (parts.significand & B::mantissa_mask));
}

template <Scalar T> JNP_HD JNP_FORCEINLINE int frexp_exponent(T x) {
    using B = Binary<T>;
    const auto bits = bit_cast<typename B::UInt>(x);
    const auto magnitude = bits & ~B::sign_mask;
    if (magnitude == 0 || magnitude >= B::exponent_mask) {
        return 0;
    }
    return B::decompose(bits).exponent - (B::bias - 1);
}

template <Scalar T> JNP_HD JNP_FORCEINLINE T ldexp_scale(T x, int shift) {
    using B = Binary<T>;
    using UInt = typename B::UInt;
    const auto bits = bit_cast<UInt>(x);
    const UInt magnitude = bits & ~B::sign_mask;
    if (magnitude == 0 || magnitude >= B::exponent_mask) {
        return x;
    }
    const auto parts = B::decompose(bits);
    const i64 exponent = static_cast<i64>(parts.exponent) + shift;
    if (exponent >= B::special_exponent) {
        return bit_cast<T>(parts.sign | B::exponent_mask);
    }
    if (exponent > 0) {
        return bit_cast<T>(parts.sign | (UInt(exponent) << B::mantissa_bits) |
                           (parts.significand & B::mantissa_mask));
    }
    if (exponent < -B::mantissa_bits) {
        return bit_cast<T>(parts.sign);
    }

    // Round at the subnormal boundary, including a carry into the smallest normal.
    const int right = static_cast<int>(1 - exponent);
    UInt result = parts.significand >> right;
    const UInt half = UInt(1) << (right - 1);
    const UInt remainder = parts.significand & (UInt(2) * half - 1);
    result += remainder > half || (remainder == half && (result & UInt(1)) != 0);
    return bit_cast<T>(parts.sign | result);
}

template <Scalar T> JNP_HD JNP_FORCEINLINE T divide(T a, T b) {
    return a / (b == T(0) ? T(1) : b);
}

template <Scalar T> struct QuadraticRoots {
    Vec<T, 3> roots;
    T disc;
};

template <Scalar T> JNP_HD JNP_FORCEINLINE QuadraticRoots<T> quadratic(T d, T e, T b) {
    const T inf = pos_inf<T>();
    Vec<T, 3> roots{{inf, inf, inf}};
    const T disc = e * e - T(4) * b * d;
    if (disc >= T(0)) {
        const T q = -T(0.5) * (e + math::copysign(math::sqrt(disc), e));
        roots[0] = divide(q, b);
        roots[1] = q != T(0) ? d / q : roots[0];
    }
    return {roots, disc};
}

template <Scalar T> JNP_HD JNP_FORCEINLINE T polish(T x, T d, T e, T b, T a) {
    if (math::isfinite(x)) {
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int i = 0; i < 2; ++i) {
            const T residual = ((a * x + b) * x + e) * x + d;
            const T derivative = (T(3) * a * x + T(2) * b) * x + e;
            if (derivative != T(0)) {
                const T updated = x - residual / derivative;
                const T new_residual = ((a * updated + b) * updated + e) * updated + d;
                if (math::isfinite(updated) && math::fabs(new_residual) < math::fabs(residual)) {
                    x = updated;
                }
            }
        }
    }
    return x;
}

template <Scalar T> JNP_HD JNP_FORCEINLINE bool small_residual(T x, T d, T e, T b, T a) {
    const bool reverse = math::fabs(x) > T(1);
    const T t = reverse ? T(1) / x : x;
    const T c0 = reverse ? d : a;
    const T c1 = reverse ? e : b;
    const T c2 = reverse ? b : e;
    const T c3 = reverse ? a : d;
    const T residual = ((c0 * t + c1) * t + c2) * t + c3;
    const T abs_t = math::fabs(t);
    const T magnitude =
        ((math::fabs(c0) * abs_t + math::fabs(c1)) * abs_t + math::fabs(c2)) * abs_t +
        math::fabs(c3);
    return math::isfinite(residual) && math::isfinite(magnitude) &&
           math::fabs(residual) <= T(16) * machine_eps<T>() * magnitude;
}

template <Scalar T>
JNP_HD JNP_FORCEINLINE Vec<T, 3> cubic_roots(T d, T e, T b, T a, RootStatus &status) {
    T cubic_disc = T(0);
    T root = T(0);
    if (d != T(0)) {
        const T inverse = T(1) / a;
        const T B = b * inverse;
        const T C = e * inverse;
        const T D = d * inverse;
        const T p = C - B * B / T(3);
        const T q = T(2) * B * B * B / T(27) - B * C / T(3) + D;
        T delta = q * q / T(4) + p * p * p / T(27);
        cubic_disc = b * b * e * e - T(4) * a * e * e * e - T(4) * b * b * b * d -
                     T(27) * a * a * d * d + T(18) * a * b * e * d;
        if (cubic_disc == T(0) && math::isfinite(delta)) {
            delta = T(0);
        }
        if (cubic_disc > T(0) && p < T(0)) {
            const T radius = math::sqrt(-p / T(3));
            const T angle = math::acos(math::clamp(
                divide(-q / T(2), radius * radius * radius), T(-1), T(1)));
            root = T(2) * radius * math::cos_small(angle / T(3)) - B / T(3);
            // Warp materializes wp.pi as float before casting to the working dtype.
            constexpr T pi = T(0x1.921fb6p+1f);
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
            for (int k = 1; k < 3; ++k) {
                const T candidate =
                    T(2) * radius * math::cos_small((angle + T(2) * T(k) * pi) / T(3)) -
                    B / T(3);
                if (math::fabs(candidate) > math::fabs(root)) {
                    root = candidate;
                }
            }
        } else {
            const T u =
                math::cbrt(-q / T(2) - math::copysign(math::sqrt(math::fmax(delta, T(0))), q));
            const T v = divide(-p / T(3), u);
            root = u + v - B / T(3);
            const T repeated = -(u + v) / T(2) - B / T(3);
            if (delta == T(0) && math::fabs(repeated) > math::fabs(root)) {
                root = repeated;
            }
        }
        if (!(math::isfinite(p) && math::isfinite(q) && math::isfinite(delta))) {
            status = RootStatus::NumericalFailure;
        }
        root = polish(root, d, e, b, a);
    }

    // Recover small roots by deflating around the largest-magnitude root.
    T factor_b = a * root + b;
    T factor_c = factor_b * root + e;
    const T reverse_c = divide(-d, root);
    if (root != T(0) && math::fabs(a) > math::fabs(divide(divide(reverse_c, root), root))) {
        factor_b = (reverse_c - e) / root;
        factor_c = reverse_c;
    }
    const auto remaining = quadratic(factor_c, factor_b, a);
    const T disc = remaining.disc;
    if (!math::isfinite(root) || !math::isfinite(disc) ||
        (disc >= T(0) &&
         !(math::isfinite(remaining.roots[0]) && math::isfinite(remaining.roots[1]))) ||
        (cubic_disc > T(0) && disc < T(0))) {
        status = RootStatus::NumericalFailure;
    }
    return {{root, remaining.roots[0], remaining.roots[1]}};
}

template <Scalar T> JNP_HD JNP_FORCEINLINE T nonzero_magnitude(T x) {
    return x == T(0) ? pos_inf<T>() : math::fabs(x);
}

template <int Divisor> JNP_HD JNP_FORCEINLINE int floor_div(int a) {
    return a / Divisor - static_cast<int>(a % Divisor < 0);
}

template <Scalar T> struct DistanceEvaluation {
    T value, derivative, dual;
};

template <Scalar T, int Dim>
JNP_HD JNP_FORCEINLINE DistanceEvaluation<T>
evaluate_distance(T delta, T c, const Vec<T, Dim> &v, const Vec<T, Dim> &z, T mu0) {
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

template <Scalar T, int Dim, int Deg, bool IntervalTop>
JNP_HD JNP_FORCEINLINE LineRestriction<T, Deg>
ray_restrict(const Enclosure<T, Dim, Deg> &poly, const Vec<T, Dim> &direction) {
    static_assert(Deg >= 1 && Deg <= 3);
    using Basis = MonomialBasis<Dim, Deg>;
    LineRestriction<T, Deg> result{};
    const auto accumulate = [&]<usize Row>() {
        T scale = T(1);
        [&]<usize... Axes>(index_sequence<Axes...>) {
            const auto multiply_axis = [&]<usize Axis>() {
                constexpr int power = Basis::exponents.e[Row][Axis];
                [&]<usize... P>(index_sequence<P...>) {
                    (((void)P, scale = scale * direction[Axis]), ...);
                }(make_index_sequence<power>{});
            };
            (multiply_axis.template operator()<Axes>(), ...);
        }(make_index_sequence<Dim>{});
        if constexpr (Row < Basis::n_fixed) {
            constexpr int order = []<usize... Axes>(index_sequence<Axes...>) {
                return (0 + ... + Basis::exponents.e[Row][Axes]);
            }(make_index_sequence<Dim>{});
            result.fixed[order] = result.fixed[order] + poly.fixed[Row] * scale;
        } else {
            constexpr usize k = Row - Basis::n_fixed;
            if constexpr (IntervalTop) {
                result.top = interval::add(result.top, interval::mul_point(poly.top[k], scale));
            } else {
                result.top = Interval<T>::point(result.top.lo + poly.top[k].lo * scale);
            }
        }
    };
    [&]<usize... Rows>(index_sequence<Rows...>) {
        (accumulate.template operator()<Rows>(), ...);
    }(make_index_sequence<Basis::n_total>{});
    return result;
}

template <Scalar T, int Deg, bool LowerOpen>
JNP_HD JNP_FORCEINLINE RootResult<T> real_roots(T d0, T e0, T b0, T a0, T lo, T hi) {
    static_assert(Deg >= 1 && Deg <= 3);
    const T inf = pos_inf<T>();
    Vec<T, 3> roots{{inf, inf, inf}};
    RootStatus status = RootStatus::Ok;
    const T scale = math::fmax(
        math::fabs(d0), math::fmax(math::fabs(e0), math::fmax(math::fabs(b0), math::fabs(a0))));
    const T smallest = math::fmin(
        math::fmin(detail::nonzero_magnitude(d0), detail::nonzero_magnitude(e0)),
        math::fmin(detail::nonzero_magnitude(b0), detail::nonzero_magnitude(a0)));
    T power = detail::exponent_scale(scale);
    if (!(math::isfinite(d0) && math::isfinite(e0) && math::isfinite(b0) && math::isfinite(a0) &&
          lo <= hi)) {
        status = RootStatus::InvalidInput;
    } else if (scale == T(0)) {
        status = RootStatus::IdenticallyZero;
    } else if (smallest < power * tiny_normal<T>()) {
        status = RootStatus::NumericalFailure;
    } else {
        if (power == T(0)) {
            power = T(1);
        }
        const T d = d0 / power;
        const T e = e0 / power;
        const T b = b0 / power;
        const T a = a0 / power;
        if (Deg == 3 && a != T(0)) {
            roots = detail::cubic_roots(d, e, b, a, status);
        } else if (b != T(0)) {
            const auto result = detail::quadratic(d, e, b);
            roots = result.roots;
            if (!math::isfinite(result.disc)) {
                status = RootStatus::NumericalFailure;
            }
        } else if (e != T(0)) {
            roots[0] = -d / e;
            if (!math::isfinite(roots[0])) {
                status = RootStatus::NumericalFailure;
            }
        }
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int i = 0; i < 3; ++i) {
            roots[i] = detail::polish(roots[i], d, e, b, a);
            if (Deg == 3 && a != T(0) && math::isfinite(roots[i]) &&
                !detail::small_residual(roots[i], d, e, b, a)) {
                status = RootStatus::NumericalFailure;
            }
        }
    }

#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int i = 0; i < 3; ++i) {
        const T x = roots[i];
        const bool allowed = LowerOpen ? x > lo : x >= lo;
        if (!(math::isfinite(x) && allowed && x <= hi && status == RootStatus::Ok)) {
            roots[i] = inf;
        }
    }

    const T a = roots[0];
    const T b = roots[1];
    const T c = roots[2];
    roots[0] = math::fmin(a, math::fmin(b, c));
    roots[2] = math::fmax(a, math::fmax(b, c));
    roots[1] = math::fmax(math::fmin(a, b), math::fmin(math::fmax(a, b), c));
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int i = 0; i < 3; ++i) {
        if (!math::isfinite(roots[i])) {
            roots[i] = quiet_nan<T>();
        }
    }
    return {roots, static_cast<i32>(status)};
}

template <Scalar T, int Dim, int Deg, bool IntervalTop, bool LowerOpen>
JNP_HD JNP_FORCEINLINE RootResult<T> ray_envelope_roots(const Enclosure<T, Dim, Deg> &poly,
                                                         const Vec<T, Dim> &direction, i32 side,
                                                         T lo, T hi, T level) {
    if (!(lo >= T(0) && (side == 1 || side == -1))) {
        const T nan = quiet_nan<T>();
        return {{{nan, nan, nan}}, static_cast<i32>(RootStatus::InvalidInput)};
    }
    const auto line = ray_restrict<T, Dim, Deg, IntervalTop>(poly, direction);
    const T top = side == 1 ? line.top.hi : line.top.lo;
    const T d = line.fixed[0] - level;
    if constexpr (Deg == 1) {
        return real_roots<T, Deg, LowerOpen>(d, top, T(0), T(0), lo, hi);
    } else if constexpr (Deg == 2) {
        return real_roots<T, Deg, LowerOpen>(d, line.fixed[1], top, T(0), lo, hi);
    } else {
        return real_roots<T, Deg, LowerOpen>(d, line.fixed[1], line.fixed[2], top, lo, hi);
    }
}

template <Scalar T, int Steps>
JNP_HD JNP_FORCEINLINE T cubic_bound(T k0, T k1, T k2, T k3) {
    static_assert(Steps >= 0);
    if (!(math::isfinite(k0) && math::isfinite(k1) && math::isfinite(k2) && math::isfinite(k3) &&
          k0 >= T(0) && k1 >= T(0) && k2 >= T(0) && k3 >= T(0))) {
        return quiet_nan<T>();
    }
    if (k0 == T(0)) {
        return T(0);
    }
    const int e0 = detail::frexp_exponent(k0);
    constexpr int no_shift = 4096;
    int shift = no_shift;
    if (k1 > T(0)) {
        shift = e0 - detail::frexp_exponent(k1);
    }
    if (k2 > T(0)) {
        const int candidate = detail::floor_div<2>(e0 - detail::frexp_exponent(k2));
        shift = candidate < shift ? candidate : shift;
    }
    if (k3 > T(0)) {
        const int candidate = detail::floor_div<3>(e0 - detail::frexp_exponent(k3));
        shift = candidate < shift ? candidate : shift;
    }
    if (shift == no_shift) {
        return pos_inf<T>();
    }

    // Solve for t = r / 2**shift in the equation divided by 2**e0.
    const T m0 = detail::frexp_fraction(k0);
    const T a = detail::ldexp_scale(k1, shift - e0) / m0;
    const T b = detail::ldexp_scale(k2, 2 * shift - e0) / m0;
    const T c = detail::ldexp_scale(k3, 3 * shift - e0) / m0;
    T t = T(1) / math::fmax(a, math::fmax(math::sqrt(b), math::cbrt(c)));
    for (int i = 0; i < Steps; ++i) {
        const T value = t * (a + t * (b + t * c));
        const T derivative = a + t * (T(2) * b + t * T(3) * c);
        t = math::fmax(T(0), t - (value - T(1)) / derivative);
    }
    const T value = t * (a + t * (b + t * c));
    return detail::ldexp_scale(t * math::fmin(T(1), T(1) / value), shift);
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
