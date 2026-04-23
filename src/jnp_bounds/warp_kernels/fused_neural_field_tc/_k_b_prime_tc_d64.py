"""K_B' (affine stage) — TC prototype at hardcoded d_hidden=64.

Pairs with the existing SIMT ``fused_elementwise_compose_degree2`` kernel
to form a full K_B-equivalent pipeline (affine + compose). The compose
kernel reads in-place from (real, lo, hi) and writes the composed
enclosure back to the same arrays.

Layout chosen to match K_B SIMT so the compose kernel drops in:
    x_real  : (4,  batch, d_in=64)  fp32
    x_lo    : (6,  batch, d_in=64)  fp32
    x_hi    : (6,  batch, d_in=64)  fp32
    W, absW : (d_out=64, d_in=64)   fp16, row-major
    bias    : (d_out=64,)           fp32
    → out_real: (4, batch, d_out=64) fp32
      out_lo  : (6, batch, d_out=64) fp32
      out_hi  : (6, batch, d_out=64) fp32

Kernel flow:
  1. Cooperative load W, absW, bias into smem (once per block).
  2. 4 real-slot matmuls against W (bias on slot 0) → write out_real.
  3. For each of 6 interval-slot pairs:
       a. c-pass: W @ x_c → c-fragment in per-thread registers
       b. hw-pass: |W| @ x_hw → hw-fragment in per-thread registers
       c. write lo = c - hw, hi = c + hw → out_lo, out_hi
"""

import warp as wp

D_IN = 64
D_OUT = 64
NUM_REAL = 4
NUM_INTV = 6

BATCH_PER_WARP = 8
WARPS_PER_BLOCK = 4
BLOCK_DIM = WARPS_PER_BLOCK * 32
BATCH_PER_BLOCK = WARPS_PER_BLOCK * BATCH_PER_WARP

REQUIRED_ARCH = 86


_K_B_PRIME_TC_SNIPPET = r"""
    // ================================================================
    // Globals + strides
    // ================================================================
    const wp::half* W_ptr    = W.data;
    const wp::half* absW_ptr = absW.data;
    const float*    b_ptr    = bias.data;
    const float*    x_real_ptr = x_real.data;
    const float*    x_lo_ptr   = x_lo.data;
    const float*    x_hi_ptr   = x_hi.data;
    float*          out_real_ptr = out_real.data;
    float*          out_lo_ptr   = out_lo.data;
    float*          out_hi_ptr   = out_hi.data;

    // 3D arrays laid out (slot, B, d): strides in #elements of the dtype
    const int xr_slot_stride  = x_real.strides[0] / (int)sizeof(float);
    const int xr_b_stride     = x_real.strides[1] / (int)sizeof(float);
    const int xi_slot_stride  = x_lo.strides[0]   / (int)sizeof(float);
    const int xi_b_stride     = x_lo.strides[1]   / (int)sizeof(float);
    const int or_slot_stride  = out_real.strides[0] / (int)sizeof(float);
    const int or_b_stride     = out_real.strides[1] / (int)sizeof(float);
    const int oi_slot_stride  = out_lo.strides[0]   / (int)sizeof(float);
    const int oi_b_stride     = out_lo.strides[1]   / (int)sizeof(float);

    // ================================================================
    // Shared memory (~20 KB per block)
    // ================================================================
    __shared__ __align__(16) wp::half smem_W[64 * 64];
    __shared__ __align__(16) wp::half smem_absW[64 * 64];
    __shared__ __align__(16) float    smem_bias[64];
    __shared__ __align__(16) wp::half smem_x[4 * 64 * 8];   // one tile per warp

    const int t       = threadIdx.x;
    const int warp_id = t / 32;
    const int lane    = t % 32;
    const int batch_base = blockIdx.x * 32 + warp_id * 8;

    // ---- Cooperative weight load (4096 elems / 128 threads = 32 each) ----
    #pragma unroll
    for (int i = 0; i < 32; i++) {
        const int idx = i * 128 + t;
        smem_W[idx]    = W_ptr[idx];
        smem_absW[idx] = absW_ptr[idx];
    }
    if (t < 64) smem_bias[t] = b_ptr[t];
    __syncthreads();

    wp::half* z_smem = smem_x + warp_id * 64 * 8;

    // ================================================================
    // Inlined macro: stage a (d_in=64, B=8)-slot tile into z_smem from
    // HBM (x_src is a (B, d_in) slice). Casts fp32→fp16.
    //   xsp   : base pointer of the slot in x_* (already advanced by
    //           slot * slot_stride)
    //   b_str : stride between consecutive batch rows in #floats
    // ================================================================
    #define STAGE_SLOT(xsp, b_str)                                              \
        do {                                                                    \
            for (int rc = 0; rc < 2; rc++) {                                    \
                const int row = rc * 32 + lane;                                 \
                for (int col = 0; col < 8; col++) {                             \
                    const int b_idx = batch_base + col;                         \
                    float v = 0.0f;                                             \
                    if (b_idx < batch_size) {                                   \
                        v = (xsp)[b_idx * (b_str) + row];                       \
                    }                                                           \
                    z_smem[row * 8 + col] = wp::half(v);                        \
                }                                                               \
            }                                                                   \
            __syncwarp();                                                       \
        } while(0)

    // ================================================================
    // Inlined macro: run 4 M-tiles × 4 K-tiles of mma, storing the 16
    // per-thread fp32 fragments into c_out[16] in register order:
    //   c_out[m_tile*4 + 0] = c0  (row = m_base + T/4,   col = batch_base + 2*(T%4))
    //   c_out[m_tile*4 + 1] = c1  (row = same,            col = + 1)
    //   c_out[m_tile*4 + 2] = c2  (row = m_base + T/4+8,  col = batch_base + 2*(T%4))
    //   c_out[m_tile*4 + 3] = c3  (row = same,            col = + 1)
    //
    //   w_base : smem pointer (smem_W or smem_absW)
    //   add_bias_flag : int, 1 to add bias for slot 0, 0 otherwise
    // ================================================================
    #define RUN_MMA_4x4(c_out, w_base, add_bias_flag)                           \
        do {                                                                    \
            for (int m_tile = 0; m_tile < 4; m_tile++) {                        \
                const int m_base = m_tile * 16;                                 \
                float c0, c1, c2, c3;                                           \
                if (add_bias_flag) {                                            \
                    const float bv_r0 = smem_bias[m_base + lane / 4];           \
                    const float bv_r1 = smem_bias[m_base + lane / 4 + 8];       \
                    c0 = bv_r0; c1 = bv_r0; c2 = bv_r1; c3 = bv_r1;             \
                } else {                                                        \
                    c0 = 0.0f; c1 = 0.0f; c2 = 0.0f; c3 = 0.0f;                 \
                }                                                               \
                for (int k_tile = 0; k_tile < 4; k_tile++) {                    \
                    uint32_t b0, b1;                                            \
                    {                                                           \
                        const int row = (lane & 15) + k_tile * 16;              \
                        const wp::half* p = z_smem + row * 8;                   \
                        uint32_t p_s = static_cast<uint32_t>(                   \
                            __cvta_generic_to_shared(p));                       \
                        asm volatile(                                           \
                            "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 "   \
                            "{%0, %1}, [%2];\n"                                 \
                            : "=r"(b0), "=r"(b1)                                \
                            : "r"(p_s));                                        \
                    }                                                           \
                    uint32_t a0, a1, a2, a3;                                    \
                    {                                                           \
                        const int sub = lane / 8;                               \
                        const int row_in_sub = lane % 8;                        \
                        const int row_off = (sub & 1) * 8;                      \
                        const int col_off = (sub / 2) * 8;                      \
                        const wp::half* p = (w_base)                            \
                            + (m_base + row_in_sub + row_off) * 64              \
                            + (k_tile * 16 + col_off);                          \
                        uint32_t p_s = static_cast<uint32_t>(                   \
                            __cvta_generic_to_shared(p));                       \
                        asm volatile(                                           \
                            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "         \
                            "{%0, %1, %2, %3}, [%4];\n"                         \
                            : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)            \
                            : "r"(p_s));                                        \
                    }                                                           \
                    asm volatile(                                               \
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "    \
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "        \
                        "{%0, %1, %2, %3};\n"                                   \
                        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)                \
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),                   \
                          "r"(b0), "r"(b1));                                    \
                }                                                               \
                c_out[m_tile*4 + 0] = c0;                                       \
                c_out[m_tile*4 + 1] = c1;                                       \
                c_out[m_tile*4 + 2] = c2;                                       \
                c_out[m_tile*4 + 3] = c3;                                       \
            }                                                                   \
        } while(0)

    // ================================================================
    // Inlined macro: given a fragment array ``c_arr[16]`` (4 M-tiles ×
    // 4 fragment positions), write each value to out[b_idx, j] where
    // (b_idx, j) is the thread's fragment position.
    // ================================================================
    #define WRITE_FRAG(out_base, b_str, c_arr)                                  \
        do {                                                                    \
            for (int m_tile = 0; m_tile < 4; m_tile++) {                        \
                const int m_base = m_tile * 16;                                 \
                const int r0 = m_base + lane / 4;                               \
                const int r1 = r0 + 8;                                          \
                const int col0 = batch_base + 2 * (lane % 4);                   \
                const int col1 = col0 + 1;                                      \
                if (col0 < batch_size) {                                        \
                    (out_base)[col0 * (b_str) + r0] = c_arr[m_tile*4 + 0];      \
                    (out_base)[col0 * (b_str) + r1] = c_arr[m_tile*4 + 2];      \
                }                                                               \
                if (col1 < batch_size) {                                        \
                    (out_base)[col1 * (b_str) + r0] = c_arr[m_tile*4 + 1];      \
                    (out_base)[col1 * (b_str) + r1] = c_arr[m_tile*4 + 3];      \
                }                                                               \
            }                                                                   \
        } while(0)

    // ================================================================
    // Phase 1: 4 real-slot matmuls → out_real
    //   slot 0 has bias; slots 1..3 do not.
    // ================================================================
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        const float* xsp = x_real_ptr + s * xr_slot_stride;
        STAGE_SLOT(xsp, xr_b_stride);

        float c_arr[16];
        const int ab = (s == 0) ? 1 : 0;
        RUN_MMA_4x4(c_arr, smem_W, ab);

        float* out_base = out_real_ptr + s * or_slot_stride;
        WRITE_FRAG(out_base, or_b_stride, c_arr);
    }

    // ================================================================
    // Phase 2: 6 interval slot pairs: (c-pass with W, hw-pass with |W|,
    //           reconstruct lo = c - hw, hi = c + hw, write).
    // ================================================================
    #pragma unroll
    for (int s = 0; s < 6; s++) {
        // ---- c-pass: W @ x_c (we use (lo + hi) / 2 = x_c computed
        //                        on the caller side, passed as x_lo array
        //                        if we only had lo/hi... no, caller computes
        //                        and passes BOTH lo and hi; we compute c
        //                        and hw on the fly here).
        // Easier: caller passes x_lo and x_hi. We compute c = (lo+hi)/2
        // and hw = (hi-lo)/2 when staging into smem.
        // Stage centers:
        const float* xlo_sp = x_lo_ptr + s * xi_slot_stride;
        const float* xhi_sp = x_hi_ptr + s * xi_slot_stride;

        for (int rc = 0; rc < 2; rc++) {
            const int row = rc * 32 + lane;
            for (int col = 0; col < 8; col++) {
                const int b_idx = batch_base + col;
                float lo_v = 0.0f, hi_v = 0.0f;
                if (b_idx < batch_size) {
                    lo_v = xlo_sp[b_idx * xi_b_stride + row];
                    hi_v = xhi_sp[b_idx * xi_b_stride + row];
                }
                z_smem[row * 8 + col] = wp::half((lo_v + hi_v) * 0.5f);
            }
        }
        __syncwarp();

        float c_arr[16];
        RUN_MMA_4x4(c_arr, smem_W, 0);

        // Stage half-widths:
        for (int rc = 0; rc < 2; rc++) {
            const int row = rc * 32 + lane;
            for (int col = 0; col < 8; col++) {
                const int b_idx = batch_base + col;
                float lo_v = 0.0f, hi_v = 0.0f;
                if (b_idx < batch_size) {
                    lo_v = xlo_sp[b_idx * xi_b_stride + row];
                    hi_v = xhi_sp[b_idx * xi_b_stride + row];
                }
                z_smem[row * 8 + col] = wp::half((hi_v - lo_v) * 0.5f);
            }
        }
        __syncwarp();

        float hw_arr[16];
        RUN_MMA_4x4(hw_arr, smem_absW, 0);

        // Reconstruct lo/hi and write
        float lo_arr[16];
        float hi_arr[16];
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            lo_arr[i] = c_arr[i] - hw_arr[i];
            hi_arr[i] = c_arr[i] + hw_arr[i];
        }

        float* olo_base = out_lo_ptr + s * oi_slot_stride;
        float* ohi_base = out_hi_ptr + s * oi_slot_stride;
        WRITE_FRAG(olo_base, oi_b_stride, lo_arr);
        WRITE_FRAG(ohi_base, oi_b_stride, hi_arr);
    }

    #undef STAGE_SLOT
    #undef RUN_MMA_4x4
    #undef WRITE_FRAG
"""


@wp.func_native(_K_B_PRIME_TC_SNIPPET)
def _k_b_prime_tc_native(
    W:        wp.array2d(dtype=wp.float16),
    absW:     wp.array2d(dtype=wp.float16),
    bias:     wp.array1d(dtype=wp.float32),
    x_real:   wp.array3d(dtype=wp.float32),
    x_lo:     wp.array3d(dtype=wp.float32),
    x_hi:     wp.array3d(dtype=wp.float32),
    out_real: wp.array3d(dtype=wp.float32),
    out_lo:   wp.array3d(dtype=wp.float32),
    out_hi:   wp.array3d(dtype=wp.float32),
    batch_size: int,
    tid: int,
):
    ...


@wp.kernel(enable_backward=False)
def k_b_prime_tc_d64_kernel(
    W:        wp.array2d(dtype=wp.float16),
    absW:     wp.array2d(dtype=wp.float16),
    bias:     wp.array1d(dtype=wp.float32),
    x_real:   wp.array3d(dtype=wp.float32),
    x_lo:     wp.array3d(dtype=wp.float32),
    x_hi:     wp.array3d(dtype=wp.float32),
    out_real: wp.array3d(dtype=wp.float32),
    out_lo:   wp.array3d(dtype=wp.float32),
    out_hi:   wp.array3d(dtype=wp.float32),
    batch_size: int,
):
    tid = wp.tid()
    _k_b_prime_tc_native(
        W, absW, bias, x_real, x_lo, x_hi,
        out_real, out_lo, out_hi, batch_size, tid,
    )


def launch_k_b_prime_tc_d64(
    W, absW, bias, x_real, x_lo, x_hi, out_real, out_lo, out_hi, batch_size: int
):
    _check_arch()
    launch_dim = padded_launch_size(batch_size)
    wp.launch(
        k_b_prime_tc_d64_kernel,
        dim=[launch_dim],
        inputs=[W, absW, bias, x_real, x_lo, x_hi, out_real, out_lo, out_hi, batch_size],
        block_dim=BLOCK_DIM,
    )


def _check_arch() -> None:
    device = wp.get_device()
    if not device.is_cuda or device.arch != REQUIRED_ARCH:
        raise RuntimeError(
            f"k_b_prime_tc_d64 requires an sm_{REQUIRED_ARCH} CUDA device; "
            f"got device={device} arch=sm_{getattr(device, 'arch', 'cpu')}."
        )


def padded_launch_size(batch_size: int) -> int:
    return ((batch_size + BATCH_PER_BLOCK - 1) // BATCH_PER_BLOCK) * BLOCK_DIM
