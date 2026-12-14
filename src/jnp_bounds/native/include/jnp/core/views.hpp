#pragma once

#include "jnp/core/config.hpp"
#include "jnp/core/launch.hpp"
#include "jnp/core/types.hpp"
#include "jnp/core/enclosure.hpp"
#include "jnp/codecs/endpoint.hpp"

namespace jnp::views {

namespace detail {

template <int NumAxes>
JNP_HD JNP_FORCEINLINE i64 remap_col(i64 tid, const i64 *strides, const i64 *sizes) {
    i64 col = 0;
    for (int axis = 0; axis < NumAxes; ++axis) {
        col = col * sizes[axis] + (tid / strides[axis]) % sizes[axis];
    }
    return col;
}

template <Scalar T, int Dim, int Deg>
JNP_HD JNP_FORCEINLINE void store_fixed(T *JNP_RESTRICT real, i64 batch, i64 col,
                                        const Enclosure<T, Dim, Deg> &enc) {
    for (int row = 0; row < Enclosure<T, Dim, Deg>::n_fixed; ++row) {
        real[row * batch + col] = enc.fixed[row];
    }
}

} // namespace detail

// Each buffer base is already offset to the current vmap slice.
template <Scalar T, int Dim, int Deg, int StoredFixed, int StoredIntv, class Codec>
struct CoeffReader {
    const T *JNP_RESTRICT real;
    const T *JNP_RESTRICT a;
    const T *JNP_RESTRICT b;
    i64 batch;

    using Basis = MonomialBasis<Dim, Deg>;
    static_assert(StoredIntv == 0 || StoredIntv == Basis::n_top);
    static_assert(StoredFixed > 0 && StoredFixed <= Basis::n_total);

    static constexpr Form form =
        StoredIntv == 0 && StoredFixed <= Dim + 1 ? Form::Affine : Form::Taylor;
    using Input = Enclosure<T, Dim, Deg, form>;

    JNP_HD JNP_FORCEINLINE Input load(i64 col) const {
        Input out{};
        constexpr int fixed = StoredFixed < Input::n_fixed ? StoredFixed : Input::n_fixed;
        for (int row = 0; row < fixed; ++row) {
            out.fixed[row] = real[row * batch + col];
        }
        if constexpr (StoredIntv > 0) {
            for (int row = 0; row < StoredIntv; ++row) {
                const i64 idx = row * batch + col;
                out.top[row] = Codec::unpack(a[idx], b[idx]);
            }
        } else if constexpr (StoredFixed > Input::n_fixed) {
            for (int row = Basis::n_fixed; row < StoredFixed; ++row) {
                out.top[row - Basis::n_fixed] = Interval<T>::point(real[row * batch + col]);
            }
        }
        return out;
    }
};

JNP_HD JNP_FORCEINLINE i64 shared_col(i64 tid, i64 region_features) {
    if (region_features == 1) {
        return tid;
    }
    if (tid <= 0x7fffffffLL && region_features <= 0x7fffffffLL) {
        return static_cast<i64>(static_cast<u32>(tid) / static_cast<u32>(region_features));
    }
    return tid / region_features;
}

template <Scalar T, int Dim, class Codec> struct RegionReader {
    const T *JNP_RESTRICT a;
    const T *JNP_RESTRICT b;
    i64 columns;

    JNP_HD JNP_FORCEINLINE Box<T, Dim> load(i64 col) const {
        Box<T, Dim> box{};
        for (int axis = 0; axis < Dim; ++axis) {
            const i64 idx = axis * columns + col;
            box[axis] = Codec::unpack(a[idx], b[idx]);
        }
        return box;
    }
};

template <Scalar T> struct BiasReader {
    const T *JNP_RESTRICT bias;
    i64 bias_size;

    JNP_HD JNP_FORCEINLINE T load(i64 tid) const {
        if (tid <= 0x7fffffffLL && bias_size <= 0x7fffffffLL) {
            return bias[static_cast<u32>(tid) % static_cast<u32>(bias_size)];
        }
        return bias[tid % bias_size];
    }
};

template <Scalar T> JNP_HD JNP_FORCEINLINE T load_bias(const BiasReader<T> &reader, i64 tid) {
    return reader.load(tid);
}

template <Scalar T> JNP_HD JNP_FORCEINLINE T load_bias(Absent, i64) { return T(0); }

template <Scalar T, class Codec, int NumAxes> struct RangeReader {
    static_assert(NumAxes >= 0);
    const T *JNP_RESTRICT a;
    const T *JNP_RESTRICT b;
    i64 strides[NumAxes > 0 ? NumAxes : 1];
    i64 sizes[NumAxes > 0 ? NumAxes : 1];

    JNP_HD JNP_FORCEINLINE Interval<T> load(i64 tid) const {
        const i64 col = detail::remap_col<NumAxes>(tid, strides, sizes);
        return Codec::unpack(a[col], b[col]);
    }
};

template <Scalar T, class Codec> struct DirectRangeReader {
    const T *JNP_RESTRICT a;
    const T *JNP_RESTRICT b;

    JNP_HD JNP_FORCEINLINE Interval<T> load(i64 tid) const { return Codec::unpack(a[tid], b[tid]); }
};

template <Scalar T, class Reader>
JNP_HD JNP_FORCEINLINE Interval<T> load_range(const Reader &reader, i64 tid) {
    return reader.load(tid);
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> load_range(Absent, i64) {
    return Interval<T>::unconstrained();
}

template <Scalar T, int Dim, int Deg, class Codec> struct CoeffWriter {
    T *JNP_RESTRICT real;
    T *JNP_RESTRICT a;
    T *JNP_RESTRICT b;
    i64 batch;

    JNP_HD JNP_FORCEINLINE void store(i64 col, const Enclosure<T, Dim, Deg> &enc) const {
        detail::store_fixed(real, batch, col, enc);
        for (int row = 0; row < Enclosure<T, Dim, Deg>::n_top; ++row) {
            const auto v = Codec::pack(enc.top[row]);
            const i64 idx = row * batch + col;
            a[idx] = v[0];
            b[idx] = v[1];
        }
    }

    JNP_HD JNP_FORCEINLINE void store_prepared_midrad(i64 col, const Enclosure<T, Dim, Deg> &enc,
                                                      T alpha, T beta) const {
        detail::store_fixed(real, batch, col, enc);
        for (int row = 0; row < Enclosure<T, Dim, Deg>::n_top; ++row) {
            const auto v = Codec::pack_prepared(enc.top[row], alpha, beta);
            const i64 idx = row * batch + col;
            a[idx] = v[0];
            b[idx] = v[1];
        }
    }
};

template <Scalar T, int Dim, int Deg, int NumPermAxes> struct PackedEndpointWriter {
    static_assert(NumPermAxes >= 0);
    T *JNP_RESTRICT real;
    T *JNP_RESTRICT packed;
    i64 batch;
    i64 contraction_size;
    T padding;
    i64 perm_strides[NumPermAxes > 0 ? NumPermAxes : 1];
    i64 perm_sizes[NumPermAxes > 0 ? NumPermAxes : 1];

    JNP_HD JNP_FORCEINLINE void store(i64 tid, const Enclosure<T, Dim, Deg> &enc) const {
        detail::store_fixed(real, batch, tid, enc);
        i64 idx = tid;
        if constexpr (NumPermAxes > 0) {
            idx = detail::remap_col<NumPermAxes>(tid, perm_strides, perm_sizes);
        }
        constexpr i64 components = codecs::Endpoint::prepared_components;
        i64 group;
        i64 feature;
        if (idx <= 0x7fffffffLL && contraction_size <= 0x7fffffffLL) {
            const auto uidx = static_cast<u32>(idx);
            const auto ucon = static_cast<u32>(contraction_size);
            const u32 ugrp = uidx / ucon;
            group = static_cast<i64>(ugrp);
            feature = static_cast<i64>(uidx - ugrp * ucon);
        } else {
            group = idx / contraction_size;
            feature = idx % contraction_size;
        }
        const i64 col_base = group * (components * contraction_size) + feature;
        for (int row = 0; row < Enclosure<T, Dim, Deg>::n_top; ++row) {
            const auto v = codecs::Endpoint::pack_prepared(enc.top[row], padding);
            const i64 base = row * (components * batch) + col_base;
            for (int c = 0; c < components; ++c) {
                packed[base + c * contraction_size] = v[c];
            }
        }
    }
};

template <Scalar T, class Codec> struct IntervalWriter {
    T *JNP_RESTRICT a;
    T *JNP_RESTRICT b;
    i64 batch;

    JNP_HD JNP_FORCEINLINE void store(i64 col, Interval<T> value) const {
        const auto v = Codec::pack(value);
        a[col] = v[0];
        b[col] = v[1];
    }
};

template <Scalar T, class Codec>
JNP_HD JNP_FORCEINLINE void store_interval(const IntervalWriter<T, Codec> &writer, i64 col,
                                           Interval<T> value) {
    writer.store(col, value);
}

template <Scalar T> JNP_HD JNP_FORCEINLINE void store_interval(Absent, i64, Interval<T>) {}

} // namespace jnp::views
