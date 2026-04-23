"""M2: 16-slot enclosure affine at d_hidden=64, fp16 mma + fp32 accumulator.

Extends the M1 matmul to the Taylor-enclosure affine used in K_B:
    4 real coefficient slots        → W @ x_real + bias_on_slot0
    6 interval center slots         → W @ x_center
    6 interval half-width slots     → |W| @ x_hw

The (c, hw) representation lets us use branchless tensor-core matmul
for the interval path. Caller precomputes x_center and x_hw from
(x_lo, x_hi) and |W| from W.

This module is the affine-only half of K_B'; M3 will add the per-sample
compose pipeline on top of the post-affine register fragments.

Layout:
    W, absW : (d_out=64, d_in=64) fp16, row-major
    bias    : (d_out=64,)          fp32
    x_slots : (16, d_in=64, B)     fp32, row-major
              [0..3]   = real coeffs
              [4..9]   = interval centers  = (lo+hi)/2
              [10..15] = interval halfwidths = (hi-lo)/2
    out     : (16, d_out=64, B)    fp32
"""

import warp as wp

# ── tile geometry (mirrors M1) ────────────────────────────────────
D_IN = 64
D_OUT = 64

NUM_REAL = 4
NUM_INTV = 6
NUM_SLOTS = NUM_REAL + 2 * NUM_INTV   # 16

BATCH_PER_WARP = 8
WARPS_PER_BLOCK = 4
BLOCK_DIM = WARPS_PER_BLOCK * 32
BATCH_PER_BLOCK = WARPS_PER_BLOCK * BATCH_PER_WARP

NUM_M_TILES = D_OUT // 16     # 4
NUM_K_TILES = D_IN // 16      # 4

REQUIRED_ARCH = 86


_AFFINE_TC_SNIPPET = r"""
    // ================================================================
    // Globals
    // ================================================================
    const wp::half* W_ptr    = W.data;
    const wp::half* absW_ptr = absW.data;
    const float*    b_ptr    = b.data;
    const float*    x_ptr    = x_slots.data;
    float*          out_ptr  = out.data;

    // strides in # of elements of each dtype
    const int x_slot_stride = x_slots.strides[0] / (int)sizeof(float);   // d_in * B
    const int x_row_stride  = x_slots.strides[1] / (int)sizeof(float);   // B
    const int out_slot_stride = out.strides[0] / (int)sizeof(float);     // d_out * B
    const int out_row_stride  = out.strides[1] / (int)sizeof(float);     // B

    // ================================================================
    // Shared memory
    //   smem_W, smem_absW:  64x64 fp16  (8 KB each)  — loaded once/block
    //   smem_bias:          64    fp32  (256 B)       — loaded once/block
    //   smem_x_per_warp:    4 warps × 64×8 fp16 (4 KB) — cycled per slot
    // ================================================================
    __shared__ __align__(16) wp::half smem_W[64 * 64];
    __shared__ __align__(16) wp::half smem_absW[64 * 64];
    __shared__ __align__(16) float    smem_bias[64];
    __shared__ __align__(16) wp::half smem_x[4 * 64 * 8];

    const int t       = threadIdx.x;
    const int warp_id = t / 32;
    const int lane    = t % 32;
    const int batch_base = blockIdx.x * 32 + warp_id * 8;

    // ---- Cooperative weight load (4096 elems / 128 threads = 32 per thread) ----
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
    // 16 independent affine passes.  Each pass:
    //   1. stages x_slots[slot_idx] into z_smem (fp32→fp16 cast on load)
    //   2. runs the 4 M-tiles × 4 K-tiles mma K-loop against
    //      W (slots 0..9) or absW (slots 10..15)
    //   3. writes the post-affine slot to out_ptr
    // Bias added only on slot 0 (the constant term).
    // ================================================================
    #pragma unroll 1
    for (int slot = 0; slot < 16; slot++) {
        const bool use_abs = (slot >= 10);
        const bool add_bias = (slot == 0);
        const wp::half* w_base = use_abs ? smem_absW : smem_W;
        const float* x_slot_ptr = x_ptr + slot * x_slot_stride;

        // ---- Stage this slot's (64 x 8) input tile into z_smem ----
        // With 32 lanes covering rows 0..31 per row-chunk, two chunks
        // cover all 64 rows.
        #pragma unroll
        for (int row_chunk = 0; row_chunk < 2; row_chunk++) {
            const int row = row_chunk * 32 + lane;
            #pragma unroll
            for (int col = 0; col < 8; col++) {
                const int batch_idx = batch_base + col;
                float v = 0.0f;
                if (batch_idx < batch_size) {
                    v = x_slot_ptr[row * x_row_stride + batch_idx];
                }
                z_smem[row * 8 + col] = wp::half(v);
            }
        }
        __syncwarp();

        // ---- Per-M-tile K-loop ----
        #pragma unroll
        for (int m_tile = 0; m_tile < 4; m_tile++) {
            const int m_base = m_tile * 16;

            float c0, c1, c2, c3;
            if (add_bias) {
                const float bv_r0 = smem_bias[m_base + lane / 4];
                const float bv_r1 = smem_bias[m_base + lane / 4 + 8];
                c0 = bv_r0; c1 = bv_r0;
                c2 = bv_r1; c3 = bv_r1;
            } else {
                c0 = 0.0f; c1 = 0.0f; c2 = 0.0f; c3 = 0.0f;
            }

            #pragma unroll
            for (int k_tile = 0; k_tile < 4; k_tile++) {

                uint32_t b0, b1;
                {
                    const int row = (lane & 15) + k_tile * 16;
                    const wp::half* p = z_smem + row * 8;
                    uint32_t p_s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 "
                        "{%0, %1}, [%2];\n"
                        : "=r"(b0), "=r"(b1)
                        : "r"(p_s));
                }

                uint32_t a0, a1, a2, a3;
                {
                    const int sub = lane / 8;
                    const int row_in_sub = lane % 8;
                    const int row_off = (sub & 1) * 8;
                    const int col_off = (sub / 2) * 8;
                    const wp::half* p = w_base
                        + (m_base + row_in_sub + row_off) * 64
                        + (k_tile * 16 + col_off);
                    uint32_t p_s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                        "{%0, %1, %2, %3}, [%4];\n"
                        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                        : "r"(p_s));
                }

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                    "{%0, %1, %2, %3};\n"
                    : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(b0), "r"(b1));
            }

            // ---- Write C fragment to out[slot, m_row, batch_col] ----
            const int r0 = m_base + lane / 4;
            const int r1 = r0 + 8;
            const int col0 = batch_base + 2 * (lane % 4);
            const int col1 = col0 + 1;
            float* out_slot_ptr = out_ptr + slot * out_slot_stride;
            if (col0 < batch_size) {
                out_slot_ptr[r0 * out_row_stride + col0] = c0;
                out_slot_ptr[r1 * out_row_stride + col0] = c2;
            }
            if (col1 < batch_size) {
                out_slot_ptr[r0 * out_row_stride + col1] = c1;
                out_slot_ptr[r1 * out_row_stride + col1] = c3;
            }
        }

        __syncwarp();  // all warps in the block re-use smem_x on next slot
    }
"""


@wp.func_native(_AFFINE_TC_SNIPPET)
def _affine_tc_native(
    W:       wp.array2d(dtype=wp.float16),
    absW:    wp.array2d(dtype=wp.float16),
    b:       wp.array1d(dtype=wp.float32),
    x_slots: wp.array3d(dtype=wp.float32),
    out:     wp.array3d(dtype=wp.float32),
    batch_size: int,
    tid: int,
):
    ...


@wp.kernel(enable_backward=False)
def k_b_prime_affine_d64_kernel(
    W:       wp.array2d(dtype=wp.float16),
    absW:    wp.array2d(dtype=wp.float16),
    b:       wp.array1d(dtype=wp.float32),
    x_slots: wp.array3d(dtype=wp.float32),
    out:     wp.array3d(dtype=wp.float32),
    batch_size: int,
):
    tid = wp.tid()
    _affine_tc_native(W, absW, b, x_slots, out, batch_size, tid)


def launch_k_b_prime_affine_d64(
    W: wp.array,
    absW: wp.array,
    b: wp.array,
    x_slots: wp.array,
    out: wp.array,
    batch_size: int,
):
    _check_arch()
    launch_dim = padded_launch_size(batch_size)
    wp.launch(
        k_b_prime_affine_d64_kernel,
        dim=[launch_dim],
        inputs=[W, absW, b, x_slots, out, batch_size],
        block_dim=BLOCK_DIM,
    )


def _check_arch() -> None:
    device = wp.get_device()
    if not device.is_cuda or device.arch != REQUIRED_ARCH:
        raise RuntimeError(
            f"k_b_prime_affine_d64 requires an sm_{REQUIRED_ARCH} CUDA device; "
            f"got device={device} arch=sm_{getattr(device, 'arch', 'cpu')}."
        )


def padded_launch_size(batch_size: int) -> int:
    return ((batch_size + BATCH_PER_BLOCK - 1) // BATCH_PER_BLOCK) * BLOCK_DIM
