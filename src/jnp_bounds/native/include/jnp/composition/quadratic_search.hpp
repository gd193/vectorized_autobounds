#pragma once

#include "jnp/core/enclosure.hpp"
#include "jnp/math/scalar.hpp"

namespace jnp::comp {

// Extremize (f(q(t)) - f(c) - t*s*f'(c))/t^2 over the admitted box
// for each quadratic endpoint q(t) = c + t*(s + a*t).
struct QuadraticQuery {
    float c, s, al, au, l, u, yl, yu;
};

template <class Primitive, auto Search> struct SharpQuadraticSearch : Primitive {
    static constexpr bool sharp_affine_remainder = true;

    JNP_HD JNP_FORCEINLINE static Interval<float> sharp_quadratic(const Prepared<float, 1, 2> &p) {
        const auto [lo, hi] = p.X[0];
        const auto [al, au] = p.a[0];
        const auto [yl, yu] = p.restriction;
        const float c = p.r[0];
        const float s = p.r[1];
        if (!(al <= au && lo <= 0.0f && hi >= 0.0f && yl <= c && c <= yu && math::isfinite(c) &&
              math::isfinite(s))) {
            return Interval<float>::nan();
        }
        return Search(QuadraticQuery{c, s, al, au, lo, hi, yl, yu});
    }
};

} // namespace jnp::comp
