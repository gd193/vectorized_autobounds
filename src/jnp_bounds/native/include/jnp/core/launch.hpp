#pragma once

#include "jnp/core/config.hpp"
#include "jnp/core/traits.hpp"

namespace jnp {

inline constexpr int kLaunchSchemaVersion = 1;
inline constexpr int kMaxInputs = 16;
inline constexpr int kMaxOutputs = 8;
inline constexpr int kMaxVmapDims = 4;
inline constexpr int kMaxScalars = 8;

struct FastDiv32 {
    u32 d;
    u32 mul;
    u32 shift;

    JNP_HD JNP_FORCEINLINE static constexpr FastDiv32 make(u32 d) {
        if (d <= 1) {
            return {d, 0, 0};
        }
        u32 log2_ceil = 0;
        for (u32 bits = d - 1; bits != 0; bits >>= 1) {
            ++log2_ceil;
        }
        // Subtract 2^32 from the rounded-up multiplier before forming its numerator.
        // This keeps the numerator in 64 bits even when ceil(log2(d)) is 32.
        const u64 gap = (u64{1} << log2_ceil) - d;
        const u64 mul_low = ((gap << 32) + d - 1) / d;
        return {d, static_cast<u32>(mul_low), log2_ceil - 1};
    }

    JNP_HD JNP_FORCEINLINE constexpr u32 div(u32 n) const {
        if (d <= 1) {
            return d == 1 ? n : 0;
        }
        const u32 high = static_cast<u32>((static_cast<u64>(mul) * n) >> 32);
        return (high + ((n - high) >> 1)) >> shift;
    }

    JNP_HD JNP_FORCEINLINE constexpr u32 mod(u32 n, u32 q) const { return n - q * d; }
};
static_assert(sizeof(FastDiv32) == 12);

struct VmapLayout {
    i32 ndim;
    i32 _pad;
    i32 extents[kMaxVmapDims];
    FastDiv32 ext_div[kMaxVmapDims];
    i64 in_strides[kMaxInputs][kMaxVmapDims];
    i64 out_strides[kMaxOutputs][kMaxVmapDims];
};

struct LaunchArgs {
    const void *in[kMaxInputs];
    void *out[kMaxOutputs];
    i64 batch;
    i64 total_vmap;
    FastDiv32 batch_div;
    i64 scalars[kMaxScalars];
    VmapLayout vmap;

    template <class T>
    JNP_HD JNP_FORCEINLINE const T *input_ptr(int idx, i64 vmap_offset = 0) const {
        const T *JNP_RESTRICT ptr = static_cast<const T *>(in[idx]);
        return vmap_offset == 0 ? ptr : ptr + vmap_offset;
    }

    template <class T> JNP_HD JNP_FORCEINLINE T *output_ptr(int idx, i64 vmap_offset = 0) const {
        T *JNP_RESTRICT ptr = static_cast<T *>(out[idx]);
        return vmap_offset == 0 ? ptr : ptr + vmap_offset;
    }

    struct LaneCoords {
        i64 tid;
        i32 vmap_coords[kMaxVmapDims];
    };

    JNP_HD JNP_FORCEINLINE LaneCoords decode_lane(i64 lane) const {
        LaneCoords coords{lane, {}};
        if (vmap.ndim == 0) {
            return coords;
        }

        i64 vmap_linear;
        if (lane <= 0x7fffffffLL && batch <= 0x7fffffffLL) {
            const auto n = static_cast<u32>(lane);
            const u32 q = batch_div.div(n);
            vmap_linear = q;
            coords.tid = batch_div.mod(n, q);
        } else {
            vmap_linear = lane / batch;
            coords.tid = lane % batch;
        }
        #pragma unroll
        for (i32 d = kMaxVmapDims - 1; d > 0; --d) {
            if (d < vmap.ndim) {
                if (vmap_linear <= 0xffffffffLL) {
                    const auto n = static_cast<u32>(vmap_linear);
                    const u32 q = vmap.ext_div[d].div(n);
                    coords.vmap_coords[d] = static_cast<i32>(vmap.ext_div[d].mod(n, q));
                    vmap_linear = q;
                } else {
                    coords.vmap_coords[d] = static_cast<i32>(vmap_linear % vmap.extents[d]);
                    vmap_linear /= vmap.extents[d];
                }
            }
        }
        coords.vmap_coords[0] = static_cast<i32>(vmap_linear);
        return coords;
    }

    JNP_HD JNP_FORCEINLINE i64 input_vmap_offset(int idx, const LaneCoords &lc) const {
        if (vmap.ndim == 0) {
            return 0;
        }
        i64 offset = 0;
        #pragma unroll
        for (i32 d = 0; d < kMaxVmapDims; ++d) {
            if (d < vmap.ndim) {
                offset += static_cast<i64>(lc.vmap_coords[d]) * vmap.in_strides[idx][d];
            }
        }
        return offset;
    }

    JNP_HD JNP_FORCEINLINE i64 output_vmap_offset(int idx, const LaneCoords &lc) const {
        if (vmap.ndim == 0) {
            return 0;
        }
        i64 offset = 0;
        #pragma unroll
        for (i32 d = 0; d < kMaxVmapDims; ++d) {
            if (d < vmap.ndim) {
                offset += static_cast<i64>(lc.vmap_coords[d]) * vmap.out_strides[idx][d];
            }
        }
        return offset;
    }
};
static_assert(sizeof(LaunchArgs) == 1128);

} // namespace jnp

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
#define JNP_DEFINE_KERNEL(BODY_FN)                                                                 \
    extern "C" __global__ void jnp_entry(jnp::LaunchArgs args) {                                   \
        const jnp::i64 total = args.batch * args.total_vmap;                                       \
        const jnp::i64 stride =                                                                    \
            static_cast<jnp::i64>(gridDim.x) * static_cast<jnp::i64>(blockDim.x);                  \
        jnp::i64 lane = static_cast<jnp::i64>(blockIdx.x) * static_cast<jnp::i64>(blockDim.x) +    \
                        static_cast<jnp::i64>(threadIdx.x);                                        \
        for (; lane < total; lane += stride) {                                                     \
            BODY_FN(args, lane);                                                                   \
            if (total - lane <= stride) {                                                          \
                break;                                                                             \
            }                                                                                      \
        }                                                                                          \
    }
#else
#define JNP_DEFINE_KERNEL(BODY_FN)                                                                 \
    extern "C" void jnp_entry(jnp::LaunchArgs args, jnp::i64 begin, jnp::i64 end) {                \
        for (jnp::i64 lane = begin; lane < end; ++lane) {                                          \
            BODY_FN(args, lane);                                                                   \
        }                                                                                          \
    }
#endif
