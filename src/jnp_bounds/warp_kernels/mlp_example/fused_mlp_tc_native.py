"""Fused MLP forward kernel using tensor cores via @wp.func_native.

**Target architecture: sm_86** (Ampere GA102 — e.g. NVIDIA A40, RTX 3090,
RTX 3090 Ti, A10).  Developed and benchmarked on A40; verified to compile
for the same compute capability on other GA102 parts.  Launch raises if
the current CUDA device is not sm_86.

Uses PTX ``mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16`` with
``ldmatrix.sync`` to route activations through register fragments
between layers.  Parallel to ``fused_mlp_native.py`` (pure SIMT); the
SIMT variant remains the correctness oracle.

Architecture (matches the SIMT variant for apples-to-apples compare):
    NUM_FREQ = 8, DIM_IN=32, DIM_HID=32, DIM_OUT=3, float16 weights.

Block layout:
    block_dim = 128 = 4 warps.
    Each warp processes 8 batch elements (native N-tile of the mma).
    Per block: 32 batch elements.

Per warp, per hidden layer (3 × 32 × {mma count}):
    2 M-tiles (16-row output groups) × 2 K-steps (16-col accumulation)
    = 4 mma instructions.
    A (weight) fragments: loaded via ldmatrix.sync.x4 (one call per M-tile
    per K-step).
    B (activation) fragments: loaded via ldmatrix.sync.x2.trans from a
    per-warp shared-memory z-tile.
    C (output) fragments: bias-initialized in registers, written back to
    the z-tile manually (sm_86 lacks stmatrix) after ReLU.

The 3-neuron output layer is SIMT — mma.m16n8k{8,16} have M ≥ 8, padding
to match would waste >60% of the FLOPs.
"""

import math

import numpy as np
import warp as wp

# ── architecture constants (match tiled_images_mlp.py) ──────────────
NUM_FREQ = 8
DIM_IN = 4 * NUM_FREQ          # 32
DIM_HID = 32
DIM_OUT = 3
IMG_WIDTH = 512
IMG_HEIGHT = 512

BATCH_PER_WARP = 8             # native N-tile for mma.m16n8k16
WARPS_PER_BLOCK = 4
BLOCK_DIM = WARPS_PER_BLOCK * 32          # 128
BATCH_PER_BLOCK = WARPS_PER_BLOCK * BATCH_PER_WARP  # 32

# Required GPU architecture.  Everything we emit is sm_80+ in principle,
# but the kernel is only validated on sm_86 — fragment-layout assumptions
# are easy to get wrong across arch boundaries, so we gate explicitly.
REQUIRED_ARCH = 86

dtype = wp.float16


# ── native CUDA snippet (tensor-core path) ─────────────────────────
#
# Fragment-layout conventions (PTX 8.x spec, mma.sync.aligned.m16n8k16
# with .row.col.f16.f16.f16.f16):
#
#   A (16×16 row-major): per-thread 4 u32 regs {a0,a1,a2,a3}:
#       a0 halves: {row=T/4,           col=2*(T%4)},   {row=T/4,           col=2*(T%4)+1}
#       a1 halves: {row=T/4+8,         col=2*(T%4)},   {row=T/4+8,         col=2*(T%4)+1}
#       a2 halves: {row=T/4,           col=2*(T%4)+8}, {row=T/4,           col=2*(T%4)+9}
#       a3 halves: {row=T/4+8,         col=2*(T%4)+8}, {row=T/4+8,         col=2*(T%4)+9}
#     → produced directly by ldmatrix.sync.aligned.m8n8.x4.shared.b16 when each
#       lane T provides the row pointer for its (matrix=T/8, row=T%8) position
#       across the four 8×8 tiles that tile the 16×16 block.
#
#   B (16×8 col-major): per-thread 2 u32 regs {b0, b1}:
#       b0 halves: {row=2*(T%4),       col=T/4}, {row=2*(T%4)+1, col=T/4}
#       b1 halves: {row=2*(T%4)+8,     col=T/4}, {row=2*(T%4)+9, col=T/4}
#     → produced by ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 with lane T
#       (0..15) providing &z[T][0] from a row-major 16×8 source.
#
#   C/D (16×8): per-thread 2 u32 regs {c0, c1}:
#       c0 halves: {row=T/4,   col=2*(T%4)}, {row=T/4,   col=2*(T%4)+1}
#       c1 halves: {row=T/4+8, col=2*(T%4)}, {row=T/4+8, col=2*(T%4)+1}
#     → to write back to shared memory (no stmatrix on sm_86), each lane stores
#       its four halves at the explicit positions above.  A subsequent
#       ldmatrix.sync.aligned.m8n8.x2.trans reads that row-major tile back as
#       a B fragment for the next layer.

_FUSED_MLP_TC_SNIPPET = r"""
    // ================================================================
    // Globals: array pointers (wp::half is bit-compatible with __half)
    // ================================================================
    const wp::half* w0_ptr = w0.data;
    const wp::half* w1_ptr = w1.data;
    const wp::half* w2_ptr = w2.data;
    const wp::half* w3_ptr = w3.data;
    const wp::half* b0_ptr = b0.data;
    const wp::half* b1_ptr = b1.data;
    const wp::half* b2_ptr = b2.data;
    const wp::half* b3_ptr = b3.data;

    // ================================================================
    // Shared memory: weights + per-warp z staging
    //   Total: ~10 KB per block (well under the 48–100 KB per-SM limit).
    // ================================================================
    __shared__ __align__(16) wp::half smem_w0[32 * 32];
    __shared__ __align__(16) wp::half smem_w1[32 * 32];
    __shared__ __align__(16) wp::half smem_w2[32 * 32];
    __shared__ __align__(16) wp::half smem_w3[3 * 32];
    __shared__ __align__(16) wp::half smem_b0[32];
    __shared__ __align__(16) wp::half smem_b1[32];
    __shared__ __align__(16) wp::half smem_b2[32];
    __shared__ __align__(16) wp::half smem_b3[3];
    // Per-warp 32x8 activation tile (row-major).
    __shared__ __align__(16) wp::half smem_z[4 * 32 * 8];

    const int t = threadIdx.x;
    const int warp_id = t / 32;
    const int lane = t % 32;
    const int batch_base = blockIdx.x * 32 + warp_id * 8;

    // ================================================================
    // Cooperative weight load (1024 elems / 128 threads = 8 per thread)
    // ================================================================
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const int idx = i * 128 + t;
        smem_w0[idx] = w0_ptr[idx];
        smem_w1[idx] = w1_ptr[idx];
        smem_w2[idx] = w2_ptr[idx];
    }
    if (t < 96) smem_w3[t] = w3_ptr[t];
    if (t < 32) {
        smem_b0[t] = b0_ptr[t];
        smem_b1[t] = b1_ptr[t];
        smem_b2[t] = b2_ptr[t];
    }
    if (t < 3) smem_b3[t] = b3_ptr[t];
    __syncthreads();

    // ================================================================
    // Stage this warp's input encoding into smem_z (32x8 row-major)
    // ================================================================
    wp::half* z_smem = smem_z + warp_id * 32 * 8;
    const int enc_row_stride = encoding.strides[0] / (int)sizeof(wp::half);
    const wp::half* enc_ptr = encoding.data;
    {
        // Each lane L writes row L, all 8 cols.
        const int row = lane;
        #pragma unroll
        for (int col = 0; col < 8; col++) {
            const int batch_idx = batch_base + col;
            wp::half v;
            if (batch_idx < batch_size) {
                v = enc_ptr[row * enc_row_stride + batch_idx];
            } else {
                v.u = 0;
            }
            z_smem[row * 8 + col] = v;
        }
    }
    __syncwarp();

    // ================================================================
    // Helpers (C-level macros encoded as inline functions):
    //   - relu on an fp16x2 packed register
    //   - pack two halves into a u32
    //   - generic → shared pointer cast
    // ================================================================

    // ---- Hidden layers 0, 1, 2 ----------------------------------------
    // Important: we MUST finish all mma's for a layer before writing any
    // output back to z_smem.  Otherwise m_tile=1's B fragment (rows 0..15
    // of z_smem for k_tile=0) would read garbage written by m_tile=0's
    // output store.  So: hold C fragments in registers for both M-tiles
    // simultaneously, then store both at the end of the layer.
    #pragma unroll
    for (int layer = 0; layer < 3; layer++) {
        const wp::half* w_smem = (layer == 0) ? smem_w0
                               : (layer == 1) ? smem_w1 : smem_w2;
        const wp::half* b_smem = (layer == 0) ? smem_b0
                               : (layer == 1) ? smem_b1 : smem_b2;

        // C accumulators for both M-tiles held simultaneously.
        uint32_t c_m0_0, c_m0_1;   // M-tile 0 (rows 0..15)
        uint32_t c_m1_0, c_m1_1;   // M-tile 1 (rows 16..31)

        // ---- Initialize both C fragments with bias ----
        {
            const wp::half v0_m0 = b_smem[lane / 4];
            const wp::half v1_m0 = b_smem[lane / 4 + 8];
            c_m0_0 = ((uint32_t)v0_m0.u << 16) | (uint32_t)v0_m0.u;
            c_m0_1 = ((uint32_t)v1_m0.u << 16) | (uint32_t)v1_m0.u;
            const wp::half v0_m1 = b_smem[lane / 4 + 16];
            const wp::half v1_m1 = b_smem[lane / 4 + 24];
            c_m1_0 = ((uint32_t)v0_m1.u << 16) | (uint32_t)v0_m1.u;
            c_m1_1 = ((uint32_t)v1_m1.u << 16) | (uint32_t)v1_m1.u;
        }

        // ---- Accumulate K-steps 0 and 1 for BOTH M-tiles per K-step ----
        #pragma unroll
        for (int k_tile = 0; k_tile < 2; k_tile++) {

            // Load B fragment (16x8 col-major) once per K-step — shared by
            // both M-tiles (same B, different A).
            uint32_t b0, b1;
            {
                const int row = (lane & 15) + k_tile * 16;
                const wp::half* p = z_smem + row * 8;
                uint32_t p_s = static_cast<uint32_t>(
                    __cvta_generic_to_shared(p));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 "
                    "{%0, %1}, [%2];\n"
                    : "=r"(b0), "=r"(b1)
                    : "r"(p_s));
            }

            // --- M-tile 0 ---
            {
                uint32_t a0, a1, a2, a3;
                const int sub = lane / 8;
                const int row_in_sub = lane % 8;
                const int row_off = (sub & 1) * 8;
                const int col_off = (sub / 2) * 8;
                const wp::half* p = w_smem
                    + (0 + row_in_sub + row_off) * 32
                    + (k_tile * 16 + col_off);
                uint32_t p_s = static_cast<uint32_t>(
                    __cvta_generic_to_shared(p));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                    "{%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                    : "r"(p_s));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(c_m0_0), "+r"(c_m0_1)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(b0), "r"(b1));
            }

            // --- M-tile 1 ---
            {
                uint32_t a0, a1, a2, a3;
                const int sub = lane / 8;
                const int row_in_sub = lane % 8;
                const int row_off = (sub & 1) * 8;
                const int col_off = (sub / 2) * 8;
                const wp::half* p = w_smem
                    + (16 + row_in_sub + row_off) * 32
                    + (k_tile * 16 + col_off);
                uint32_t p_s = static_cast<uint32_t>(
                    __cvta_generic_to_shared(p));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                    "{%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                    : "r"(p_s));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(c_m1_0), "+r"(c_m1_1)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(b0), "r"(b1));
            }
        }

        // ---- ReLU in registers (f16x2 max) ----
        {
            uint32_t zero = 0u;
            asm("max.f16x2 %0, %1, %2;\n" : "=r"(c_m0_0) : "r"(c_m0_0), "r"(zero));
            asm("max.f16x2 %0, %1, %2;\n" : "=r"(c_m0_1) : "r"(c_m0_1), "r"(zero));
            asm("max.f16x2 %0, %1, %2;\n" : "=r"(c_m1_0) : "r"(c_m1_0), "r"(zero));
            asm("max.f16x2 %0, %1, %2;\n" : "=r"(c_m1_1) : "r"(c_m1_1), "r"(zero));
        }

        // ---- Store both M-tiles' C fragments to z_smem ----
        {
            const int col = 2 * (lane % 4);
            wp::half h_lo, h_hi;

            // M-tile 0: rows 0..7 (c_m0_0) and 8..15 (c_m0_1)
            const int r0_m0 = lane / 4;
            const int r1_m0 = r0_m0 + 8;
            h_lo.u = (unsigned short)(c_m0_0 & 0xFFFFu);
            h_hi.u = (unsigned short)(c_m0_0 >> 16);
            z_smem[r0_m0 * 8 + col]     = h_lo;
            z_smem[r0_m0 * 8 + col + 1] = h_hi;
            h_lo.u = (unsigned short)(c_m0_1 & 0xFFFFu);
            h_hi.u = (unsigned short)(c_m0_1 >> 16);
            z_smem[r1_m0 * 8 + col]     = h_lo;
            z_smem[r1_m0 * 8 + col + 1] = h_hi;

            // M-tile 1: rows 16..23 (c_m1_0) and 24..31 (c_m1_1)
            const int r0_m1 = 16 + lane / 4;
            const int r1_m1 = r0_m1 + 8;
            h_lo.u = (unsigned short)(c_m1_0 & 0xFFFFu);
            h_hi.u = (unsigned short)(c_m1_0 >> 16);
            z_smem[r0_m1 * 8 + col]     = h_lo;
            z_smem[r0_m1 * 8 + col + 1] = h_hi;
            h_lo.u = (unsigned short)(c_m1_1 & 0xFFFFu);
            h_hi.u = (unsigned short)(c_m1_1 >> 16);
            z_smem[r1_m1 * 8 + col]     = h_lo;
            z_smem[r1_m1 * 8 + col + 1] = h_hi;
        }

        __syncwarp();  // make writes visible before next layer reads z_smem
    }


    // ================================================================
    // Output layer (SIMT): W3 is 3×32, doesn't fit mma's M ≥ 8 without
    // wasteful padding.  Each lane L < 8 computes the 3 outputs for
    // batch element batch_base + L; lanes 8..31 are idle here.
    // ================================================================

    // Note: tid is the launch-grid thread id (up to 4× batch_size for the TC
    // variant), so we must NOT gate on tid — batch_idx gates the write.
    if (lane < 8) {
        const int batch_idx_in_warp = lane;             // 0..7
        const int batch_idx = batch_base + batch_idx_in_warp;
        if (batch_idx < batch_size) {
            // Read this lane's z column from smem_z (rows 0..31, col = lane).
            float z_reg[32];
            #pragma unroll
            for (int i = 0; i < 32; i++) {
                z_reg[i] = wp::half_to_float(z_smem[i * 8 + batch_idx_in_warp]);
            }
            const int out_row_stride = out.strides[0] / (int)sizeof(float);
            float* out_ptr = out.data;
            #pragma unroll
            for (int n = 0; n < 3; n++) {
                float acc = wp::half_to_float(smem_b3[n]);
                #pragma unroll
                for (int k = 0; k < 32; k++) {
                    acc += wp::half_to_float(smem_w3[n * 32 + k]) * z_reg[k];
                }
                out_ptr[n * out_row_stride + batch_idx] = fmaxf(acc, 0.0f);
            }
        }
    }
"""


@wp.func_native(_FUSED_MLP_TC_SNIPPET)
def _fused_mlp_tc_native(
    w0: wp.array2d(dtype=dtype), b0: wp.array2d(dtype=dtype),
    w1: wp.array2d(dtype=dtype), b1: wp.array2d(dtype=dtype),
    w2: wp.array2d(dtype=dtype), b2: wp.array2d(dtype=dtype),
    w3: wp.array2d(dtype=dtype), b3: wp.array2d(dtype=dtype),
    encoding: wp.array2d(dtype=dtype),
    out: wp.array2d(dtype=float),
    batch_size: int,
    tid: int,
):  # fmt: skip
    ...


# ── Warp kernel: positional encoding + fused MLP ───────────────────

@wp.kernel
def fused_mlp_tc_kernel(
    indices: wp.array(dtype=int),
    w0: wp.array2d(dtype=dtype), b0: wp.array2d(dtype=dtype),
    w1: wp.array2d(dtype=dtype), b1: wp.array2d(dtype=dtype),
    w2: wp.array2d(dtype=dtype), b2: wp.array2d(dtype=dtype),
    w3: wp.array2d(dtype=dtype), b3: wp.array2d(dtype=dtype),
    encoding_scratch: wp.array2d(dtype=dtype),
    out: wp.array2d(dtype=float),
    batch_size: int,
):
    # Launch geometry: block_dim=BLOCK_DIM (128), 32 batch elements per block.
    # Unlike the SIMT variant (1 thread per batch), the TC variant uses 4
    # threads per batch element, so the naive "tid == batch_idx" pattern
    # would split encoding writes across block boundaries and race with
    # reads inside the MLP snippet.  Fix: have threads 0..31 of *each*
    # block write that block's 32 encoding columns; remaining threads
    # (32..127) stay in-sync for cooperative weight loading only.
    tid = wp.tid()
    local_id = tid % BLOCK_DIM
    block_id = tid / BLOCK_DIM
    batch_base = block_id * BATCH_PER_BLOCK

    if local_id < BATCH_PER_BLOCK:
        batch_idx = batch_base + local_id
        if batch_idx < batch_size:
            linear = indices[batch_idx]
            row = linear / IMG_WIDTH
            col = linear % IMG_WIDTH
            x = (float(row) / float(IMG_WIDTH) - 0.5) * 2.0
            y = (float(col) / float(IMG_HEIGHT) - 0.5) * 2.0

            for s in range(NUM_FREQ):
                scale = wp.pow(2.0, float(s)) * wp.pi
                encoding_scratch[s * 4 + 0, batch_idx] = dtype(wp.sin(x * scale))
                encoding_scratch[s * 4 + 1, batch_idx] = dtype(wp.cos(x * scale))
                encoding_scratch[s * 4 + 2, batch_idx] = dtype(wp.sin(y * scale))
                encoding_scratch[s * 4 + 3, batch_idx] = dtype(wp.cos(y * scale))

    _fused_mlp_tc_native(
        w0, b0, w1, b1, w2, b2, w3, b3,
        encoding_scratch, out, batch_size, tid,
    )


# ── Python launch wrapper ──────────────────────────────────────────

def launch_fused_mlp_tc(
    indices: wp.array,
    weights: list,          # [w0, b0, w1, b1, w2, b2, w3, b3]
    encoding_scratch: wp.array,
    out: wp.array,
    batch_size: int,
):
    _check_arch()
    launch_dim = padded_launch_size(batch_size)
    wp.launch(
        fused_mlp_tc_kernel,
        dim=[launch_dim],
        inputs=[indices, *weights, encoding_scratch, out, batch_size],
        block_dim=BLOCK_DIM,
    )


def _check_arch() -> None:
    device = wp.get_device()
    if not device.is_cuda or device.arch != REQUIRED_ARCH:
        raise RuntimeError(
            f"fused_mlp_tc_native requires an sm_{REQUIRED_ARCH} CUDA device "
            f"(Ampere GA102: A40 / RTX 3090 / A10); got device={device} "
            f"arch=sm_{getattr(device, 'arch', 'cpu')}. The mma fragment layout "
            f"and ldmatrix variants used here are only validated on sm_"
            f"{REQUIRED_ARCH}."
        )


def padded_launch_size(batch_size: int) -> int:
    return ((batch_size + BATCH_PER_BLOCK - 1) // BATCH_PER_BLOCK) * BLOCK_DIM


# ── correctness check against NumPy ────────────────────────────────

def _numpy_reference(weights_np, encoding_np):
    w0, b0, w1, b1, w2, b2, w3, b3 = weights_np
    z = encoding_np.astype(np.float32)
    for w, b in [(w0, b0), (w1, b1), (w2, b2)]:
        z = np.maximum(w.astype(np.float32) @ z + b.astype(np.float32), 0.0)
    return np.maximum(w3.astype(np.float32) @ z + b3.astype(np.float32), 0.0)


def _numpy_positional_encoding(indices_np: np.ndarray) -> np.ndarray:
    row = (indices_np // IMG_WIDTH).astype(np.float32)
    col = (indices_np % IMG_WIDTH).astype(np.float32)
    x = (row / IMG_WIDTH - 0.5) * 2.0
    y = (col / IMG_HEIGHT - 0.5) * 2.0
    enc = np.zeros((DIM_IN, indices_np.size), dtype=np.float16)
    for s in range(NUM_FREQ):
        scale = (2.0 ** s) * math.pi
        enc[s * 4 + 0] = np.sin(x * scale)
        enc[s * 4 + 1] = np.cos(x * scale)
        enc[s * 4 + 2] = np.sin(y * scale)
        enc[s * 4 + 3] = np.cos(y * scale)
    return enc


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()

    wp.init()
    rng = np.random.default_rng(45)

    def _layer(dim_in, dim_out):
        bound = 1.0 / math.sqrt(dim_in)
        w = rng.uniform(-bound, bound, (dim_out, dim_in)).astype(np.float16)
        b = rng.uniform(-bound, bound, (dim_out, 1)).astype(np.float16)
        return wp.array(w, dtype=dtype), wp.array(b, dtype=dtype), w, b

    w0_wp, b0_wp, w0_np, b0_np = _layer(DIM_IN, DIM_HID)
    w1_wp, b1_wp, w1_np, b1_np = _layer(DIM_HID, DIM_HID)
    w2_wp, b2_wp, w2_np, b2_np = _layer(DIM_HID, DIM_HID)
    w3_wp, b3_wp, w3_np, b3_np = _layer(DIM_HID, DIM_OUT)

    indices_np = np.arange(args.batch_size, dtype=np.int32)
    indices = wp.array(indices_np)
    encoding_scratch = wp.zeros((DIM_IN, args.batch_size), dtype=dtype)
    out = wp.zeros((DIM_OUT, args.batch_size), dtype=float)

    launch_fused_mlp_tc(
        indices, [w0_wp, b0_wp, w1_wp, b1_wp, w2_wp, b2_wp, w3_wp, b3_wp],
        encoding_scratch, out, args.batch_size,
    )
    wp.synchronize()

    enc_np = _numpy_positional_encoding(indices_np)
    ref = _numpy_reference(
        [w0_np, b0_np, w1_np, b1_np, w2_np, b2_np, w3_np, b3_np],
        enc_np,
    )

    a = out.numpy()
    max_abs = float(np.max(np.abs(a - ref)))
    print(f"batch_size={args.batch_size}")
    print(f"max abs diff (vs numpy fp32 ref): {max_abs:.3e}")
    print(f"numpy ref[:, 0] = {ref[:, 0]}")
    print(f"fused-tc [:, 0] = {a[:, 0]}")
    # fp16 mma accumulator: tolerance set loose enough to absorb rounding
    assert max_abs < 5e-3, \
        f"Tensor-core fused kernel differs from reference: {max_abs}"
    print("OK")
