#pragma once

#include "jnp/math/interval.hpp"

namespace jnp::rules {

// P/Q locates a stationary argument, never the coefficient itself. At a
// contact the quotient error is quadratic in the argument error, including
// when clipping moves a nearby contact onto an endpoint.
template <Scalar T, int N>
JNP_HD JNP_FORCEINLINE T contact_ratio(T z, const T (&p)[N], const T (&q)[N]) {
    return math::horner(z, p) * math::fast_reciprocal(math::horner(z, q));
}

// For long offsets, include the quotient with the stored native jet as well
// as the mathematical one. In the tails the difference in slopes can dominate
// the entire curvature term. No finite coefficient can absorb a nonzero fixed
// coefficient error arbitrarily close to the center.
template <Scalar T> struct JetDifference {
    T value, slope;
    JNP_HD JNP_FORCEINLINE Interval<T> include(Interval<T> q, T t) const {
        if (math::fabs(t) > T(1)) {
            const T inv = math::fast_reciprocal(t);
            const T delta = math::fma(value, inv, slope) * inv;
            q.lo += math::fmin(T(0), delta);
            q.hi += math::fmax(T(0), delta);
        }
        return q;
    }
};

template <Scalar T> struct GateTail {
    T q, p;
};

// A far endpoint needs one reciprocal for the secant, the remainder
// and its absolute error scale. Near the center use the primitive series.
template <Scalar T>
JNP_HD JNP_FORCEINLINE Interval<T> far_quadratic(T change, T slope, T t, T scale, T budget) {
    const T inv = math::fast_reciprocal(t);
    const T value = math::fma(change, inv, -slope) * inv;
    const T weight = math::fabs(inv);
    const T pad = (budget * machine_eps<T>()) * (scale * weight + math::fabs(slope)) * weight +
                  guard_tiny<T>();
    return {value - pad, value + pad};
}

template <class Gate, Scalar T>
JNP_HD JNP_FORCEINLINE Interval<T> gate_ratio(T c, T x, GateTail<T> tail) {
    const T t = x - c;
    if (Gate::near(c, t)) {
        return Gate::near_ratio(c, x, tail);
    }
    // R = (x (G(x)-G(c))/t - c G'(c))/t. Tail differences retain
    // small positive-branch secants even when G has rounded to one.
    const T q = Gate::tail_density(math::fabs(x)).q;
    const T change = x < T(0) ? (tail.q + q) - T(1) : tail.q - q;
    const T inv = math::fast_reciprocal(t);
    const T factor = x * inv;
    const T slope = c * tail.p;
    const T value = math::fma(factor, change, -slope) * inv;
    // Bound the two tails separately before subtraction. Crossing zero
    // also introduces the unit term in G(x)-G(c).
    const T error = Gate::tail_scale(c, tail.q) + Gate::tail_scale(x, q) + (x < T(0) ? T(8) : T(0));
    const T scale = math::fabs(factor) * error + Gate::tail_scale(c, slope);
    const T pad = machine_eps<T>() * scale * math::fabs(inv) + guard_tiny<T>();
    return {value - pad, value + pad};
}

// For f(x)=x G(x), G(-x)=1-G(x), remove the affine term x/2.
// The even part has a reflected maximum and at most one positive minimum.
// Keep both endpoints: on an asymmetric box the positive image of the
// negative endpoint need not be feasible.
template <class Gate, Scalar T>
JNP_HD JNP_FORCEINLINE Interval<T> even_quadratic(T center, Interval<T> dom, const Jet<T, 2> &jet) {
    const T c = math::fabs(center);
    const T l = center < T(0) ? -dom.hi : dom.lo;
    const T r = center < T(0) ? -dom.lo : dom.hi;
    const auto tail = Gate::tail_density(c);
    const JetDifference<T> delta{-c * tail.q - (center < T(0) ? jet.coeffs[0] : jet.coeffs[0] - c),
                                 math::fma(c, tail.p, -tail.q) -
                                     (center < T(0) ? -jet.coeffs[1] : jet.coeffs[1] - T(1))};
    const auto at = [&](T x) { return delta.include(gate_ratio<Gate>(c, x, tail), x - c); };
    const auto left = at(l);
    const auto right = at(r);
    auto bounds = interval::hull(left, right);
    if (l < -c) {
        // The reflected maximum is F'(c)/(2c) for F(x)=x(G(x)-1/2).
        // Evaluate the centered gate directly to avoid cancellation at zero.
        const T peak =
            c == T(0) ? tail.p : (tail.p + math::fast_div(Gate::centered_gate(c), c)) / T(2);
        const T pad = machine_eps<T>() * (T(8) * peak + c * (c * tail.p));
        const auto reflected = delta.include({peak - pad, peak + pad}, -T(2) * c);
        bounds.hi = math::fmax(bounds.hi, reflected.hi);
    }
    // T exchanges the two sides of beta. Its pole at d (f'(d)=1)
    // becomes removable in (c-d)(T(c)-d), which also has a finite
    // limit as c tends to infinity by involution. Map c-d to [-1,1].
    constexpr T beta = Gate::beta;
    T contact = r;
    if (c > Gate::threshold && ((c <= beta && r >= beta) || (c >= beta && l <= beta))) {
        const T u = (c - Gate::threshold) - Gate::threshold_low;
        const T z = (u - Gate::contact_scale) * math::fast_reciprocal(u + Gate::contact_scale);
        contact = math::clamp(Gate::threshold + Gate::product(z) * math::fast_reciprocal(u), l, r);
    }
    if (contact != r && contact != l) {
        const auto minimum = at(contact);
        bounds.lo = math::fmin(bounds.lo, minimum.lo);
    }
    return bounds;
}

} // namespace jnp::rules
