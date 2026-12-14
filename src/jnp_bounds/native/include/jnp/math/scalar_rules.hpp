#pragma once

#include "jnp/core/enclosure.hpp"
#include "jnp/math/interval.hpp"

namespace jnp::rules {

template <class Prim, Scalar T, int Deg>
JNP_HD JNP_FORCEINLINE Interval<T> scalar_top(T c, Interval<T> dom, const Jet<T, Deg> &jet) {
    if constexpr (Deg == 2 && requires { Prim::scalar_quadratic(c, dom, jet); }) {
        return Prim::scalar_quadratic(c, dom, jet);
    } else {
        return Prim::template top_coeff<Deg>(c, dom);
    }
}

// A standalone interval is an absolute domain. Its center and remainder
// hooks are properties of the primitive, independent of coefficient storage.
template <class Prim, int Deg, Scalar T>
JNP_HD JNP_FORCEINLINE Enclosure<T, 1, Deg> scalar_enclosure(T c, Interval<T> dom) {
    if constexpr (requires { Prim::domain_center(c, dom); }) {
        c = Prim::domain_center(c, dom);
    }
    const auto jet = Prim::template native_jet<Deg>(c);
    return {jet.coeffs, {{scalar_top<Prim>(c, dom, jet)}}};
}

template <Scalar T> struct TurningPoint {
    T lo_arg, hi_arg, lo_val, hi_val;
};

template <Scalar T> struct ExtremaResult {
    Interval<T> range;
    bool has_turning;
};

template <Scalar T> struct SlopeExtremaParams {
    T point, arg_lo, arg_hi, trough, peak;
};

template <Scalar T>
JNP_HD JNP_FORCEINLINE Interval<T> select_endpoints(Interval<T> left, Interval<T> right,
                                                    bool increasing) {
    return increasing ? Interval<T>{left.lo, right.hi} : Interval<T>{right.lo, left.hi};
}

template <Scalar T>
JNP_HD JNP_FORCEINLINE Interval<T> endpoint_rule(Interval<T> left, Interval<T> right,
                                                 bool increasing) {
    if (math::isnan(left.lo) || math::isnan(left.hi) || math::isnan(right.lo) ||
        math::isnan(right.hi)) {
        return Interval<T>::nan();
    }
    return select_endpoints(left, right, increasing);
}

template <Scalar T, class NativeFn>
JNP_HD JNP_FORCEINLINE Interval<T> endpoint_image(NativeFn native_fn, Interval<T> region) {
    return interval::outward_step(Interval<T>{native_fn(region.lo), native_fn(region.hi)});
}

template <Scalar T, usize N, class RatioFn>
JNP_HD JNP_FORCEINLINE ExtremaResult<T> derivative_extrema(T lo, T hi, RatioFn ratio,
                                                           const TurningPoint<T> (&turns)[N]) {
    const auto left = ratio(lo, lo);
    const auto right = ratio(hi, hi);
    Interval<T> range{math::fmin(left.lo, right.lo), math::fmax(left.hi, right.hi)};
    bool has_turning = false;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (usize i = 0; i < N; ++i) {
        const auto turn = turns[i];
        if (lo <= turn.hi_arg && hi >= turn.lo_arg) {
            range.lo = math::fmin(range.lo, turn.lo_val);
            range.hi = math::fmax(range.hi, turn.hi_val);
            has_turning = true;
        }
    }
    return {range, has_turning};
}

template <Scalar T, usize N, class RatioFn>
JNP_HD JNP_FORCEINLINE Interval<T>
derivative_range(T lo, T hi, RatioFn ratio, const TurningPoint<T> (&turns)[N],
                 T minimum = -pos_inf<T>(), T maximum = pos_inf<T>()) {
    const auto range = derivative_extrema(lo, hi, ratio, turns).range;
    return {math::fmax(range.lo, minimum), math::fmin(range.hi, maximum)};
}

namespace detail {

template <Scalar T, usize N, class RatioFn>
JNP_HD JNP_FORCEINLINE Interval<T> outside_window(T lo, T hi, RatioFn ratio,
                                                  const TurningPoint<T> (&turns)[N],
                                                  Interval<T> left, Interval<T> right) {
    const auto extrema = derivative_extrema(lo, hi, ratio, turns);
    return extrema.has_turning
               ? extrema.range
               : Interval<T>{math::fmin(left.lo, right.lo), math::fmax(left.hi, right.hi)};
}

template <bool Maximum, Scalar T, class RatioFn>
JNP_HD JNP_FORCEINLINE T split_slope(T c, T s, T far, T extreme, RatioFn ratio) {
    const T w = far != c ? math::clamp((s - c) / (far - c), T(0), T(1)) : T(0);
    const auto r = ratio(c, s);
    const T near = Maximum ? r.hi : r.lo;
    const T value = extreme + w * (near - extreme);
    const T pad = T(8) * machine_eps<T>() * (math::fabs(extreme) + math::fabs(near)) +
                  T(8) * tiny_normal<T>();
    return Maximum ? value + pad : value - pad;
}

} // namespace detail

template <Scalar T, usize N, class RatioFn>
JNP_HD JNP_FORCEINLINE Interval<T> turning_point_range(T c, T lo, T hi, RatioFn ratio,
                                                       const TurningPoint<T> (&turns)[N]) {
    const auto left = ratio(c, lo);
    const auto right = ratio(c, hi);
    return detail::outside_window(lo, hi, ratio, turns, left, right);
}

template <Scalar T, usize N, class RatioFn>
JNP_HD JNP_FORCEINLINE Interval<T> turning_point_range_windowed(T c, T lo, T hi, RatioFn ratio,
                                                                const TurningPoint<T> (&turns)[N],
                                                                T inner_window) {
    const auto left = ratio(c, lo);
    const auto right = ratio(c, hi);
    if (lo >= -inner_window && hi <= inner_window) {
        const auto peak = ratio(c, math::clamp(-c, lo, hi));
        return {math::fmin(left.lo, right.lo), peak.hi};
    }
    return detail::outside_window(lo, hi, ratio, turns, left, right);
}

template <Scalar T, class RatioFn>
JNP_HD JNP_FORCEINLINE Interval<T> slope_extrema(T c, T lo, T hi, RatioFn ratio,
                                                 SlopeExtremaParams<T> params) {
    const auto left = ratio(c, lo);
    const auto right = ratio(c, hi);
    const auto middle = ratio(c, c);
    T low = math::fmin(math::fmin(left.lo, right.lo), middle.lo);
    T high = math::fmax(math::fmax(left.hi, right.hi), middle.hi);
    if (lo <= -params.arg_lo && hi >= -params.arg_hi) {
        const bool before = c < -params.point;
        const T s = before ? -params.arg_hi : -params.arg_lo;
        const T far = before ? hi : lo;
        low = math::fmin(low, detail::split_slope<false>(c, s, far, params.trough, ratio));
    }
    if (lo <= params.arg_hi && hi >= params.arg_lo) {
        const bool before = c < params.point;
        const T s = before ? params.arg_lo : params.arg_hi;
        const T far = before ? hi : lo;
        high = math::fmax(high, detail::split_slope<true>(c, s, far, params.peak, ratio));
    }
    return {math::fmax(low, params.trough), math::fmin(high, params.peak)};
}

} // namespace jnp::rules
