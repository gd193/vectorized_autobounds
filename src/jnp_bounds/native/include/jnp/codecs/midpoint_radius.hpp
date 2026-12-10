#pragma once

#include "jnp/core/types.hpp"
#include "jnp/math/scalar.hpp"
#include "jnp/math/interval.hpp"

namespace jnp::codecs {

struct MidpointRadius {
    static constexpr int stored_buffers = 2;
    static constexpr int prepared_components = 2;
    static constexpr bool packed_prepared = false;

    template <Scalar T> JNP_HD JNP_FORCEINLINE static Interval<T> unpack(T mid, T rad) {
        return interval::midpoint_radius_unpack(mid, rad);
    }

    template <Scalar T> JNP_HD JNP_FORCEINLINE static Vec<T, 2> pack(Interval<T> value) {
        const auto packed = interval::midpoint_radius_pack(value);
        return {{packed.lo, packed.hi}};
    }

    template <Scalar T>
    JNP_HD JNP_FORCEINLINE static Vec<T, 2> pack_prepared(Interval<T> value, T alpha, T beta) {
        const auto packed = interval::midpoint_radius_pack(value);
        return {{packed.lo, alpha * math::fabs(packed.lo) + beta * packed.hi}};
    }
};

} // namespace jnp::codecs
