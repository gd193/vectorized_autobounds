"""M1 smoke kernel: hand-written fp16 mma.sync affine at d_in=d_out=64.

One ``mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`` per M×K tile
pair. fp16 operands, fp32 accumulator. This is the matmul building
block for the tinyNN+TC prototype.

Launch:   grid = ceil(batch / 32), block_dim = 128 (4 warps).
Per warp: owns 8 batch columns; computes 4 M-tiles × 4 K-tiles = 16
          mma.sync calls to fill its 64×8 post-affine output.
Inputs:   W   fp16 (d_out=64, d_in=64), row-major
          x   fp32 (d_in=64,  batch), column-major (Warp 2D arrays are
                                                    row-major)
          b   fp32 (d_out=64,)
Output:   out fp32 (d_out=64, batch)

The input ``x`` is cast to fp16 once on the way into smem; bias and
accumulation stay in fp32.
"""

import warp as wp

# ── tile geometry ─────────────────────────────────────────────────
D_IN = 64
D_OUT = 64

BATCH_PER_WARP = 8                             # native N-tile of m16n8k16
WARPS_PER_BLOCK = 4
BLOCK_DIM = WARPS_PER_BLOCK * 32               # 128
BATCH_PER_BLOCK = WARPS_PER_BLOCK * BATCH_PER_WARP  # 32

# mma counts per warp per batch-slab
NUM_M_TILES = D_OUT // 16                       # 4
NUM_K_TILES = D_IN // 16                        # 4

REQUIRED_ARCH = 86


_MATMUL_TC_SNIPPET = r"""
    // ================================================================
    // Globals
    // ================================================================
    const wp::half* W_ptr = W.data;
    const float*    x_ptr = x.data;
    const float*    b_ptr = b.data;
    float*          out_ptr = out.data;

    const int x_row_stride   = x.strides[0]   / (int)sizeof(float);
    const int out_row_stride = out.strides[0] / (int)sizeof(float);

    // ================================================================
    // Shared memory
    //   smem_W:    64x64 fp16 (8 KB), loaded once per block
    //   smem_bias: 64     fp32 (256 B), loaded once per block
    //   smem_x:    4 warps x 64 rows x 8 cols fp16 (4 KB)
    // ================================================================
    __shared__ __align__(16) wp::half smem_W[64 * 64];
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
        smem_W[idx] = W_ptr[idx];
    }
    if (t < 64) smem_bias[t] = b_ptr[t];
    __syncthreads();

    // ---- Stage this warp's input tile into smem_x ------------------
    // Each warp stages 64 rows × 8 cols.  With 32 lanes we cover rows in
    // two row-chunks of 32.
    wp::half* z_smem = smem_x + warp_id * 64 * 8;
    #pragma unroll
    for (int row_chunk = 0; row_chunk < 2; row_chunk++) {
        const int row = row_chunk * 32 + lane;   // 0..63
        #pragma unroll
        for (int col = 0; col < 8; col++) {
            const int batch_idx = batch_base + col;
            float v_f32;
            if (batch_idx < batch_size) {
                v_f32 = x_ptr[row * x_row_stride + batch_idx];
            } else {
                v_f32 = 0.0f;
            }
            z_smem[row * 8 + col] = wp::half(v_f32);
        }
    }
    __syncwarp();

    // ================================================================
    // Affine: for each of 4 M-tiles, accumulate 4 K-tiles into fp32
    //          fragment (c0, c1, c2, c3), then write back to HBM.
    //
    // Fragment layout for m16n8k16 with f32 accumulator (per-thread):
    //   c0: (row = T/4,     col = 2*(T%4))
    //   c1: (row = T/4,     col = 2*(T%4) + 1)
    //   c2: (row = T/4 + 8, col = 2*(T%4))
    //   c3: (row = T/4 + 8, col = 2*(T%4) + 1)
    // ================================================================
    #pragma unroll
    for (int m_tile = 0; m_tile < 4; m_tile++) {
        const int m_base = m_tile * 16;

        // ---- bias-initialize C fragment ----
        const float bv_r0 = smem_bias[m_base + lane / 4];
        const float bv_r1 = smem_bias[m_base + lane / 4 + 8];
        float c0 = bv_r0;
        float c1 = bv_r0;
        float c2 = bv_r1;
        float c3 = bv_r1;

        // ---- K-loop ----
        #pragma unroll
        for (int k_tile = 0; k_tile < 4; k_tile++) {

            // Load B fragment (16x8 col-major) from z_smem ----------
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

            // Load A fragment (16x16 row-major) from smem_W ---------
            uint32_t a0, a1, a2, a3;
            {
                const int sub = lane / 8;
                const int row_in_sub = lane % 8;
                const int row_off = (sub & 1) * 8;
                const int col_off = (sub / 2) * 8;
                const wp::half* p = smem_W
                    + (m_base + row_in_sub + row_off) * 64
                    + (k_tile * 16 + col_off);
                uint32_t p_s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                    "{%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                    : "r"(p_s));
            }

            // mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 ------
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                "{%0, %1, %2, %3};\n"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                  "r"(b0), "r"(b1));
        }

        // ---- Write C fragment back to HBM ----
        const int r0 = m_base + lane / 4;
        const int r1 = r0 + 8;
        const int col0 = batch_base + 2 * (lane % 4);
        const int col1 = col0 + 1;
        if (col0 < batch_size) {
            out_ptr[r0 * out_row_stride + col0] = c0;
            out_ptr[r1 * out_row_stride + col0] = c2;
        }
        if (col1 < batch_size) {
            out_ptr[r0 * out_row_stride + col1] = c1;
            out_ptr[r1 * out_row_stride + col1] = c3;
        }
    }
"""


@wp.func_native(_MATMUL_TC_SNIPPET)
def _matmul_tc_native(
    W: wp.array2d(dtype=wp.float16),
    x: wp.array2d(dtype=wp.float32),
    b: wp.array1d(dtype=wp.float32),
    out: wp.array2d(dtype=wp.float32),
    batch_size: int,
    tid: int,
):
    ...


@wp.kernel(enable_backward=False)
def matmul_tc_d64_kernel(
    W: wp.array2d(dtype=wp.float16),
    x: wp.array2d(dtype=wp.float32),
    b: wp.array1d(dtype=wp.float32),
    out: wp.array2d(dtype=wp.float32),
    batch_size: int,
):
    tid = wp.tid()
    _matmul_tc_native(W, x, b, out, batch_size, tid)


def launch_matmul_tc_d64(
    W: wp.array,
    x: wp.array,
    b: wp.array,
    out: wp.array,
    batch_size: int,
):
    _check_arch()
    launch_dim = padded_launch_size(batch_size)
    wp.launch(
        matmul_tc_d64_kernel,
        dim=[launch_dim],
        inputs=[W, x, b, out, batch_size],
        block_dim=BLOCK_DIM,
    )


def _check_arch() -> None:
    device = wp.get_device()
    if not device.is_cuda or device.arch != REQUIRED_ARCH:
        raise RuntimeError(
            f"matmul_tc_d64 requires an sm_{REQUIRED_ARCH} CUDA device "
            f"(Ampere GA102: A40 / RTX 3090 / A10); got device={device} "
            f"arch=sm_{getattr(device, 'arch', 'cpu')}."
        )


def padded_launch_size(batch_size: int) -> int:
    return ((batch_size + BATCH_PER_BLOCK - 1) // BATCH_PER_BLOCK) * BLOCK_DIM
