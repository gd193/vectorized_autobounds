#pragma once

#include "jnp/core/views.hpp"

namespace jnp::codecs {

template <class Codec, class T>
concept DotBoundary = Scalar<T> && requires(T sample, Interval<T> value) {
    { Codec::pack(value) } -> same_as<Vec<T, 2>>;
    { Codec::unpack(sample, sample) } -> same_as<Interval<T>>;
} && ((Codec::packed_prepared && requires(T sample, Interval<T> value) {
                          {
                              Codec::pack_prepared(value, sample)
                          } -> same_as<Vec<T, Codec::prepared_components>>;
                      }) || (!Codec::packed_prepared && requires(T sample, Interval<T> value) {
                          { Codec::pack_prepared(value, sample, sample) } -> same_as<Vec<T, 2>>;
                      }));

namespace detail {

template <Scalar T, int Dim, int Deg, class Codec, int PermAxes, bool Packed>
struct PreparedBoundary;

template <Scalar T, int Dim, int Deg, class Codec, int PermAxes>
struct PreparedBoundary<T, Dim, Deg, Codec, PermAxes, false> {
    struct Writer {
        views::CoeffWriter<T, Dim, Deg, Codec> coefficients;
        T alpha;
        T beta;

        JNP_HD JNP_FORCEINLINE void store(i64 tid, const Enclosure<T, Dim, Deg> &enc) const {
            coefficients.store_prepared_midrad(tid, enc, alpha, beta);
        }
    };
};

template <Scalar T, int Dim, int Deg, class Codec, int PermAxes>
struct PreparedBoundary<T, Dim, Deg, Codec, PermAxes, true> {
    using Writer = views::PackedWriter<T, Dim, Deg, Codec, PermAxes>;
};

} // namespace detail

template <Scalar T, int Dim, int Deg, class Codec, int PermAxes = 0>
    requires DotBoundary<Codec, T>
struct BoundaryWriter {
    using Coefficients = views::CoeffWriter<T, Dim, Deg, Codec>;
    using Prepared = typename detail::PreparedBoundary<T, Dim, Deg, Codec, PermAxes,
                                                       Codec::packed_prepared>::Writer;

    JNP_HD JNP_FORCEINLINE static Interval<T> reload(Interval<T> value) {
        const auto stored = Codec::pack(value);
        return Codec::unpack(stored[0], stored[1]);
    }

    JNP_HD JNP_FORCEINLINE static Enclosure<T, Dim, Deg> reload(Enclosure<T, Dim, Deg> enc) {
        for (int i = 0; i < enc.n_top; ++i) {
            enc.top[i] = reload(enc.top[i]);
        }
        return enc;
    }

    JNP_HD JNP_FORCEINLINE static void store(const Coefficients &writer, i64 tid,
                                             const Enclosure<T, Dim, Deg> &enc) {
        writer.store(tid, enc);
    }

    JNP_HD JNP_FORCEINLINE static void store_prepared(const Prepared &writer, i64 tid,
                                                      const Enclosure<T, Dim, Deg> &enc) {
        writer.store(tid, enc);
    }
};

} // namespace jnp::codecs
