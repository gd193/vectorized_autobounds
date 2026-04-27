"""Fused multi-layer TinyNN kernel — entire D-layer MLP forward in one Warp kernel.

ISOLATION: this module is independent of tinynn_dense_single.py. The
existing per-layer FFI path stays untouched; this is an opt-in alternative
selected via `use_fused=True` on the public taylor_bounds_mlp entry.

Scope (intentionally narrow for first implementation):
  * d_hidden = 32 only (smem fits comfortably; broader widths planned later)
  * matmul_kind = "fp16_tc" only (Phase 1; bf16x9 in Phase 4)
  * activation = swish, max_degree = 2 (matches existing compose contract)

PHASES (each gated on bit-equality vs the per-layer pipeline):
  Phase 0 — scaffolding + dispatch (committed 5d10c76).
  Phase 1 (this commit) — single-layer dense kernel with smem-resident
              activations. Cooperative input load from global → smem,
              dense matmul reads/writes smem, cooperative output store
              smem → global. No multi-layer loop yet, no compose. Proves
              the smem-resident pattern works at d=32 fp16.
  Phase 2 — inline compose @wp.func reuse from compose_polynomials/.
  Phase 3 — multi-layer loop, weights streamed per layer.
  Phase 4 — bf16x9 path support.
"""
from __future__ import annotations

import uuid

import warp as wp
from warp._src.context import Module as _WarpModule


# Layout for the fused kernel. WARPS_PER_BLOCK_FUSED=2 keeps total smem
# at ~37 KB at bp=16, fitting sm_86's 48 KB cap. On Blackwell (100 KB)
# we could double bp to 32 for higher per-block batch density; deferred
# until needed. Mma fragment shape (m16n8k16, BATCH_PER_WARP=8) is fixed.
D_HIDDEN_FUSED = 32
NUM_REAL = 4
NUM_INTV = 6
BATCH_PER_WARP = 8
WARPS_PER_BLOCK_FUSED = 2
BLOCK_DIM_FUSED = WARPS_PER_BLOCK_FUSED * 32   # = 64
BATCH_PER_BLOCK_FUSED = WARPS_PER_BLOCK_FUSED * BATCH_PER_WARP  # = 16

# JAX FFI hardcodes block_dim=256 (per project memory: warp/_src/jax_
# experimental/ffi.py). We size launch_dims so CUDA grid covers all
# batches given the FFI's fixed block size, and idle warps return early.
FFI_BLOCK_DIM = 256

SUPPORTED_D_HIDDEN_FUSED = (D_HIDDEN_FUSED,)


def is_fused_supported(d_hidden: int, matmul_kind: str) -> bool:
    """Returns True if the fused kernel supports this (d_hidden, kind) combo.

    Phase 1: d_hidden=32 + matmul_kind='fp16_tc' only. Other configs fall
    back to the per-layer path inside tinynn_fused_pipeline.
    """
    return d_hidden == D_HIDDEN_FUSED and matmul_kind == "fp16_tc"


def padded_launch_size_fused(batch_size: int) -> int:
    num_blocks = (batch_size + BATCH_PER_BLOCK_FUSED - 1) // BATCH_PER_BLOCK_FUSED
    return num_blocks * FFI_BLOCK_DIM


# ─── PTX snippet ────────────────────────────────────────────────────
#
# Single-layer dense kernel with smem-resident activations.
#
# Smem layout (d=32, bp=16, fp16):
#   smem_z_real [4 × 16 × 32 fp32] =  8 KB    ← activations input/output
#   smem_z_lo   [6 × 16 × 32 fp32] = 12 KB
#   smem_z_hi   [6 × 16 × 32 fp32] = 12 KB
#   smem_W      [32 × 32 fp16]     =  2 KB
#   smem_absW   [32 × 32 fp16]     =  2 KB
#   smem_bias   [32 fp32]          =  0.125 KB
#   smem_x      [2 × 32 × 8 fp16]  =  1 KB    ← mma input staging
#                                  ─────
#   Total                          ≈ 37 KB    ✓ fits sm_86 (48 KB)

_FUSED_SNIPPET = r"""
    // Fused single-layer Dense for d_hidden=32, fp16 TC, bp=16, 2 working warps.
    // Activations resident in smem across input load → mma → output store.
    const wp::half* W_ptr    = W.data;
    const wp::half* absW_ptr = absW.data;
    const float*    b_ptr    = bias.data;
    float*          x_real_ptr = x_real.data;
    float*          x_lo_ptr   = x_lo.data;
    float*          x_hi_ptr   = x_hi.data;

    const int xr_slot_stride = x_real.strides[0] / (int)sizeof(float);
    const int xr_b_stride    = x_real.strides[1] / (int)sizeof(float);
    const int xi_slot_stride = x_lo.strides[0]   / (int)sizeof(float);
    const int xi_b_stride    = x_lo.strides[1]   / (int)sizeof(float);
    const int batch_size = x_real.shape[1];

    // Activation smem (NEW vs per-layer kernel) + weight smem + mma staging.
    __shared__ __align__(16) float    smem_z_real[4 * 16 * 32];
    __shared__ __align__(16) float    smem_z_lo  [6 * 16 * 32];
    __shared__ __align__(16) float    smem_z_hi  [6 * 16 * 32];
    __shared__ __align__(16) wp::half smem_W [32 * 32];
    __shared__ __align__(16) wp::half smem_absW[32 * 32];
    __shared__ __align__(16) float    smem_bias[32];
    __shared__ __align__(16) wp::half smem_x [2 * 32 * 8];

    const int t       = threadIdx.x;
    const int warp_id = t / 32;
    const int lane    = t % 32;
    const int batch_base_block = blockIdx.x * 16;            // first batch of this block
    const int batch_base       = batch_base_block + warp_id * 8;  // first batch of this warp

    wp::half* z_smem = smem_x + warp_id * 32 * 8;

    // ── Cooperative weight + bias load from global (gated for FFI block_dim=256).
    if (t < 64) {
        #pragma unroll
        for (int i = 0; i < (32 * 32 / 64); i++) {
            const int idx = i * 64 + t;
            smem_W[idx]    = W_ptr[idx];
            smem_absW[idx] = absW_ptr[idx];
        }
    }
    if (t < 32) smem_bias[t] = b_ptr[t];

    // ── Cooperative activation load from global to smem (NEW).
    // Real: 4 slots × 16 batches × 32 d_hidden = 2048 fp32. With 64 threads,
    // 32 elems per thread.
    if (t < 64) {
        #pragma unroll
        for (int i = 0; i < (4 * 16 * 32) / 64; i++) {
            const int idx = i * 64 + t;
            const int s   = idx / (16 * 32);
            const int b_in_block = (idx / 32) % 16;
            const int dim = idx % 32;
            const int b_global = batch_base_block + b_in_block;
            float v = 0.0f;
            if (b_global < batch_size) {
                v = x_real_ptr[s * xr_slot_stride + b_global * xr_b_stride + dim];
            }
            smem_z_real[s * 16 * 32 + b_in_block * 32 + dim] = v;
        }
        // Interval lo and hi: 6 × 16 × 32 = 3072 fp32 each. 48 elems/thread.
        #pragma unroll
        for (int i = 0; i < (6 * 16 * 32) / 64; i++) {
            const int idx = i * 64 + t;
            const int s   = idx / (16 * 32);
            const int b_in_block = (idx / 32) % 16;
            const int dim = idx % 32;
            const int b_global = batch_base_block + b_in_block;
            float v_lo = 0.0f, v_hi = 0.0f;
            if (b_global < batch_size) {
                v_lo = x_lo_ptr[s * xi_slot_stride + b_global * xi_b_stride + dim];
                v_hi = x_hi_ptr[s * xi_slot_stride + b_global * xi_b_stride + dim];
            }
            smem_z_lo[s * 16 * 32 + b_in_block * 32 + dim] = v_lo;
            smem_z_hi[s * 16 * 32 + b_in_block * 32 + dim] = v_hi;
        }
    }
    __syncthreads();
    if (warp_id >= 2) return;  // idle the 6 unused warps from FFI block_dim=256.

    // ── STAGE_SLOT: read 8 batches × 32 dims from smem_z_real into z_smem (mma staging).
    //    (b_in_block = batch_base - batch_base_block = warp_id * 8 + col)
    //    Source: smem_z_real layout (s, b_in_block, dim).
    #define STAGE_SLOT_SMEM(z_buf, s)                                           \
        do {                                                                    \
            const int row = lane;                                               \
            for (int col = 0; col < 8; col++) {                                 \
                const int b_in_blk = (warp_id * 8) + col;                       \
                const float v = (z_buf)[(s) * 16 * 32 + b_in_blk * 32 + row];   \
                z_smem[row * 8 + col] = wp::half(v);                            \
            }                                                                   \
            __syncwarp();                                                       \
        } while(0)

    // ── STAGE_INTERVAL_SMEM: combine lo/hi from smem activation buffers.
    #define STAGE_INTERVAL_SMEM(s, sign)                                        \
        do {                                                                    \
            const int row = lane;                                               \
            for (int col = 0; col < 8; col++) {                                 \
                const int b_in_blk = (warp_id * 8) + col;                       \
                const float lo_v = smem_z_lo[(s) * 16 * 32 + b_in_blk * 32 + row]; \
                const float hi_v = smem_z_hi[(s) * 16 * 32 + b_in_blk * 32 + row]; \
                const float v = (sign > 0 ? (lo_v + hi_v) : (hi_v - lo_v))      \
                                * 0.5f;                                         \
                z_smem[row * 8 + col] = wp::half(v);                            \
            }                                                                   \
            __syncwarp();                                                       \
        } while(0)

    // ── RUN_MMA_2x2: 2 m-tiles × 2 k-tiles for d_hidden=32 (M=K=2). Identical
    //    to the per-layer kernel's macro body — verbatim copy.
    #define RUN_MMA_2x2(c_out, w_base, add_bias_flag)                           \
        do {                                                                    \
            for (int m_tile = 0; m_tile < 2; m_tile++) {                        \
                const int m_base = m_tile * 16;                                 \
                float c0, c1, c2, c3;                                           \
                if (add_bias_flag) {                                            \
                    const float bv_r0 = smem_bias[m_base + lane / 4];           \
                    const float bv_r1 = smem_bias[m_base + lane / 4 + 8];       \
                    c0 = bv_r0; c1 = bv_r0; c2 = bv_r1; c3 = bv_r1;             \
                } else {                                                        \
                    c0 = 0.0f; c1 = 0.0f; c2 = 0.0f; c3 = 0.0f;                 \
                }                                                               \
                for (int k_tile = 0; k_tile < 2; k_tile++) {                    \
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
                            + (m_base + row_in_sub + row_off) * 32              \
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

    // ── WRITE_FRAG_SMEM: scatter 8 fp32 fragments back into smem activation buffer.
    //    Mirrors the existing WRITE_FRAG but writes smem instead of global.
    //    The mma output layout: lane (4 lanes per row chunk, 8 rows × 2 row halves
    //    per m_tile = 16 rows × 4 col groups). col0,col1 from (lane%4)*2, r0,r1 from m_base+lane/4.
    #define WRITE_FRAG_SMEM(z_buf, s, c_arr)                                    \
        do {                                                                    \
            for (int m_tile = 0; m_tile < 2; m_tile++) {                        \
                const int m_base = m_tile * 16;                                 \
                const int r0 = m_base + lane / 4;                               \
                const int r1 = r0 + 8;                                          \
                const int col0 = warp_id * 8 + 2 * (lane % 4);                  \
                const int col1 = col0 + 1;                                      \
                /* (z_buf) layout: (s, b_in_block, dim) → idx s*16*32 + b*32 + r. */ \
                (z_buf)[(s) * 16 * 32 + col0 * 32 + r0] = c_arr[m_tile*4 + 0];  \
                (z_buf)[(s) * 16 * 32 + col0 * 32 + r1] = c_arr[m_tile*4 + 2];  \
                (z_buf)[(s) * 16 * 32 + col1 * 32 + r0] = c_arr[m_tile*4 + 1];  \
                (z_buf)[(s) * 16 * 32 + col1 * 32 + r1] = c_arr[m_tile*4 + 3];  \
            }                                                                   \
        } while(0)

    // ── Real coefficients pass: smem → mma → smem (in-place safe, slot-by-slot).
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        STAGE_SLOT_SMEM(smem_z_real, s);
        float c_arr[8];
        const int ab = (s == 0) ? 1 : 0;
        RUN_MMA_2x2(c_arr, smem_W, ab);
        WRITE_FRAG_SMEM(smem_z_real, s, c_arr);
    }

    // ── Interval pass: c-pass + hw-pass + widen + write, slot by slot.
    #pragma unroll
    for (int s = 0; s < 6; s++) {
        STAGE_INTERVAL_SMEM(s, +1);
        float c_arr[8];
        RUN_MMA_2x2(c_arr, smem_W, 0);

        STAGE_INTERVAL_SMEM(s, -1);
        float hw_arr[8];
        RUN_MMA_2x2(hw_arr, smem_absW, 0);

        float lo_arr[8];
        float hi_arr[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const float c_v  = c_arr[i];
            const float hw_v = hw_arr[i];
            const float eps  = __EPS_WIDENING__f;
            const float hw_p = hw_v + (fabsf(c_v) + hw_v) * eps;
            lo_arr[i] = c_v - hw_p;
            hi_arr[i] = c_v + hw_p;
        }
        WRITE_FRAG_SMEM(smem_z_lo, s, lo_arr);
        WRITE_FRAG_SMEM(smem_z_hi, s, hi_arr);
    }

    __syncthreads();

    // ── Cooperative store activations from smem back to global.
    //    All 8 warps participate (only 2 wrote to smem; all 8 can read).
    // [warp_id >= 2 already returned early above; re-issue as full-block work]
    // We're past the early return so this runs only on warps 0-1 (64 threads).
    #pragma unroll
    for (int i = 0; i < (4 * 16 * 32) / 64; i++) {
        const int idx = i * 64 + t;
        const int s   = idx / (16 * 32);
        const int b_in_block = (idx / 32) % 16;
        const int dim = idx % 32;
        const int b_global = batch_base_block + b_in_block;
        if (b_global < batch_size) {
            x_real_ptr[s * xr_slot_stride + b_global * xr_b_stride + dim] =
                smem_z_real[s * 16 * 32 + b_in_block * 32 + dim];
        }
    }
    #pragma unroll
    for (int i = 0; i < (6 * 16 * 32) / 64; i++) {
        const int idx = i * 64 + t;
        const int s   = idx / (16 * 32);
        const int b_in_block = (idx / 32) % 16;
        const int dim = idx % 32;
        const int b_global = batch_base_block + b_in_block;
        if (b_global < batch_size) {
            x_lo_ptr[s * xi_slot_stride + b_global * xi_b_stride + dim] =
                smem_z_lo[s * 16 * 32 + b_in_block * 32 + dim];
            x_hi_ptr[s * xi_slot_stride + b_global * xi_b_stride + dim] =
                smem_z_hi[s * 16 * 32 + b_in_block * 32 + dim];
        }
    }

    #undef STAGE_SLOT_SMEM
    #undef STAGE_INTERVAL_SMEM
    #undef RUN_MMA_2x2
    #undef WRITE_FRAG_SMEM
"""


def build_tinynn_fused_dense_single(
    batch_size: int,
    eps_widening: float,
    return_jax_ffi_flag: bool = True,
):
    """Build the Phase 1 fused single-layer dense kernel.

    fp16 only, d_hidden=32 only. Bit-equality target: identical output
    to build_tinynn_dense_single() at depth=1 same input.
    """
    snippet = _FUSED_SNIPPET.replace(
        "__EPS_WIDENING__", repr(float(eps_widening))
    )
    module_name = (
        f"tinynn_fused_dense_b{batch_size}_d32_fp16_phase1_"
        f"{uuid.uuid4().hex[:6]}"
    )
    _module = _WarpModule(module_name)
    _module.options["enable_backward"] = False
    _module.options["block_dim"] = BLOCK_DIM_FUSED  # = 64

    @wp.func_native(snippet)
    def _native(
        W:      wp.array2d(dtype=wp.float16),
        absW:   wp.array2d(dtype=wp.float16),
        bias:   wp.array1d(dtype=wp.float32),
        x_real: wp.array3d(dtype=wp.float32),
        x_lo:   wp.array3d(dtype=wp.float32),
        x_hi:   wp.array3d(dtype=wp.float32),
        tid:    int,
    ):
        ...

    @wp.kernel(enable_backward=False, module=_module)
    def kernel(
        W:      wp.array2d(dtype=wp.float16),
        absW:   wp.array2d(dtype=wp.float16),
        bias:   wp.array1d(dtype=wp.float32),
        x_real: wp.array3d(dtype=wp.float32),
        x_lo:   wp.array3d(dtype=wp.float32),
        x_hi:   wp.array3d(dtype=wp.float32),
    ):
        tid = wp.tid()
        _native(W, absW, bias, x_real, x_lo, x_hi, tid)

    if not return_jax_ffi_flag:
        return kernel

    from warp.jax_experimental.ffi import jax_kernel
    return jax_kernel(
        kernel,
        launch_dims=(padded_launch_size_fused(batch_size),),
        vmap_method='broadcast_all',
        num_outputs=3,
        in_out_argnames=['x_real', 'x_lo', 'x_hi'],
        output_dims={
            'x_real': (NUM_REAL, batch_size, D_HIDDEN_FUSED),
            'x_lo':   (NUM_INTV, batch_size, D_HIDDEN_FUSED),
            'x_hi':   (NUM_INTV, batch_size, D_HIDDEN_FUSED),
        },
    )
