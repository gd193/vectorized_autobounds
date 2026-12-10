#pragma once

#include "jnp/core/types.hpp"
#include "jnp/math/scalar.hpp"

namespace jnp::codecs {

struct Endpoint {
    static constexpr int stored_buffers = 2;
    static constexpr int prepared_components = 3;
    static constexpr bool packed_prepared = true;

    template <Scalar T> JNP_HD JNP_FORCEINLINE static constexpr Interval<T> unpack(T a, T b) {
        return {a, b};
    }

    template <Scalar T> JNP_HD JNP_FORCEINLINE static constexpr Vec<T, 2> pack(Interval<T> value) {
        return {{value.lo, value.hi}};
    }

    template <Scalar T>
    JNP_HD JNP_FORCEINLINE static Vec<T, 3> pack_prepared(Interval<T> value, T padding) {
        const T magnitude = math::fmax(math::fabs(value.lo), math::fabs(value.hi));
        return {{value.lo, value.hi, padding * magnitude}};
    }
};

} // namespace jnp::codecs
