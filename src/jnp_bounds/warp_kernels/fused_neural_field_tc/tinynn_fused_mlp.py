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
import warp._src.codegen as _wp_codegen
from warp._src.context import Module as _WarpModule


# ── Per-thread "post-dense state" vec type for Phase 2 ─────────────────
# 16 slots × 8 frag positions per thread = 128 fp32. Warp's codegen
# resolves ``-> wp.vec128f`` by ``eval('vec128f')`` against the codegen
# module's globals, so we register it there (mirrors d=64 prototype's
# vec256f trick).
_POST_VEC_LEN_FUSED = 16 * 8
vec128f = wp.types.vector(length=_POST_VEC_LEN_FUSED, dtype=wp.float32)
if not hasattr(_wp_codegen, "vec128f"):
    _wp_codegen.vec128f = vec128f
if not hasattr(wp, "vec128f"):
    wp.vec128f = vec128f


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


# ─── Phase 2: dense + degree-2 compose in one kernel ───────────────────
#
# Architectural choice (deviates slightly from the inline-C++ pseudocode
# in the spec): the compose math is inherently Python-driven Warp DSL —
# task tables, multinomial coefficients, and exponent unrolls all use
# wp.static() against tables built from `build_grouped_tasks`. Re-coding
# that as raw C++ would duplicate ~200 lines of metadata-driven control
# flow per-build, with no ability to reuse the proven SIMT compose body.
#
# Instead we mirror the existing _fused_k_b_prime_tc_single_d64.py
# design: native dense returns a per-thread ``wp::vec_t<128, float>`` of
# fragment-packed fp32 (16 slots × 8 frag positions/thread). Warp DSL
# then runs the compose math, reading from that register vec and writing
# directly into the output arrays. Activations live in registers across
# the dense→compose boundary — strictly tighter than the smem-resident
# pattern (no smem write/read at all between dense and compose).
#
# Smem inside native (~25 KB):
#   smem_W   [32 × 32 fp16] =  2 KB
#   smem_absW[32 × 32 fp16] =  2 KB
#   smem_bias[32 fp32]      =  0.125 KB
#   smem_x   [2 × 32 × 8 fp16] = 1 KB (mma input staging, per warp)
#   smem_z_real / smem_z_lo / smem_z_hi — KEPT from Phase 1 to feed
#     dense (~32 KB total), since each warp needs to read activations
#     from neighboring warps' batch slices during STAGE_INTERVAL.
#

_FUSED_DENSE_COMPOSE_NATIVE_SNIPPET = r"""
    // Phase 2 native: dense for d_hidden=32, fp16 TC, bp=16, 2 working warps.
    // Returns per-thread wp::vec_t<128, float> packed as
    //   post[s * 8 + frag_pos]  for s in 0..15, frag_pos in 0..7
    //   slots:  0..3   = real coeffs
    //           4..9   = interval lo
    //           10..15 = interval hi
    const wp::half* W_ptr    = W.data;
    const wp::half* absW_ptr = absW.data;
    const float*    b_ptr    = bias.data;
    const float*    x_real_ptr = x_real.data;
    const float*    x_lo_ptr   = x_lo.data;
    const float*    x_hi_ptr   = x_hi.data;

    const int xr_slot_stride = x_real.strides[0] / (int)sizeof(float);
    const int xr_b_stride    = x_real.strides[1] / (int)sizeof(float);
    const int xi_slot_stride = x_lo.strides[0]   / (int)sizeof(float);
    const int xi_b_stride    = x_lo.strides[1]   / (int)sizeof(float);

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
    const int batch_base_block = blockIdx.x * 16;

    wp::half* z_smem = smem_x + warp_id * 32 * 8;

    // Per-thread fragment store. Layout matches the receive end in the
    // Warp DSL compose loop: post[s*8 + frag_pos].
    wp::vec_t<128, wp::float32> post;

    // ── Cooperative weight + bias load.
    if (t < 64) {
        #pragma unroll
        for (int i = 0; i < (32 * 32 / 64); i++) {
            const int idx = i * 64 + t;
            smem_W[idx]    = W_ptr[idx];
            smem_absW[idx] = absW_ptr[idx];
        }
    }
    if (t < 32) smem_bias[t] = b_ptr[t];

    // ── Cooperative activation load to smem.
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
    // Note: cannot early-return here because warps 2..7 still need to
    // execute the compose pass in Warp DSL after this native function
    // returns. Idle warps in this native body just skip the mma work
    // by gating on warp_id < 2; they get a zero `post` vec which the
    // DSL side will not write because b_idx_cur >= batch_size.

    if (warp_id < 2) {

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

    // Real coefficients pass: write directly into post[slot * 8 + ..].
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        STAGE_SLOT_SMEM(smem_z_real, s);
        float c_arr[8];
        const int ab = (s == 0) ? 1 : 0;
        RUN_MMA_2x2(c_arr, smem_W, ab);
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            post[s * 8 + i] = c_arr[i];
        }
    }

    // Interval pass: c-pass, hw-pass, widen, store as lo/hi into post.
    //   slots 4..9  → lo
    //   slots 10..15 → hi
    #pragma unroll
    for (int s = 0; s < 6; s++) {
        STAGE_INTERVAL_SMEM(s, +1);
        float c_arr[8];
        RUN_MMA_2x2(c_arr, smem_W, 0);

        STAGE_INTERVAL_SMEM(s, -1);
        float hw_arr[8];
        RUN_MMA_2x2(hw_arr, smem_absW, 0);

        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const float c_v  = c_arr[i];
            const float hw_v = hw_arr[i];
            const float eps  = __EPS_WIDENING__f;
            const float hw_p = hw_v + (fabsf(c_v) + hw_v) * eps;
            post[(4 + s) * 8 + i]  = c_v - hw_p;     // lo
            post[(10 + s) * 8 + i] = c_v + hw_p;     // hi
        }
    }

    #undef STAGE_SLOT_SMEM
    #undef STAGE_INTERVAL_SMEM
    #undef RUN_MMA_2x2

    } // end if (warp_id < 2)

    return post;
"""


def build_tinynn_fused_dense_compose_single(
    batch_size: int,
    eps_widening: float,
    return_jax_ffi_flag: bool = True,
):
    """Phase 2: dense + degree-2 compose in ONE Warp kernel launch.

    Hardcoded: d_hidden=32, dim=3, max_degree=2, swish, fp16 TC.

    Output is bit-equal to ``build_tinynn_dense_single`` followed by
    ``kernel_fused_elementwise_compose_degree2`` on the same input.

    Architecture: native dense returns a per-thread ``wp.vec128f`` of
    fp32 fragment values (16 slots × 8 frag positions/thread). The Warp
    DSL kernel body then runs the same compose math used by the
    standalone compose kernel, reading from that register vec and
    writing the final composed coefficients into ``x_real / x_lo /
    x_hi`` (in-place via aliasing). Activations live in registers
    across the dense→compose boundary — no smem write/read between the
    two stages.
    """
    import jax.numpy as jnp
    from jnp_bounds.elementwise_functions import FUNCTION_NAME_MAP
    from jnp_bounds.utils.degree_reduction import degree_reduction_cache
    from jnp_bounds.utils.dim_degree_coefficients import (
        dim_degree_to_coeff_len_cache, dim_degree_to_exponents_cache,
    )
    from jnp_bounds.utils.integer_power import integer_power_helper_cache
    from jnp_bounds.warp_kernels.interval_arithmetic import IntervalArithmetic
    from jnp_bounds.warp_kernels.utils.task_metadata import build_grouped_tasks
    from jnp_bounds.warp_kernels.utils.types import dtype_to_vec2_map
    from jnp_bounds.warp_kernels.enclosures.elementwise_enclosures import (
        get_elementwise_enclosures,
    )

    # ── Hardcoded compose parameters (matches pipeline contract) ──
    DIM = 3
    DEGREE = 2
    function_index = FUNCTION_NAME_MAP["swish"]
    wp_dtype = wp.float32  # polynomial layer fp32; fp16 is internal to dense
    interval_t = dtype_to_vec2_map[wp_dtype]

    num_real_inner = dim_degree_to_coeff_len_cache[(DIM, 1)]   # = 4
    num_total_inner = dim_degree_to_coeff_len_cache[(DIM, DEGREE)]  # = 10
    num_intv_inner = num_total_inner - num_real_inner          # = 6
    assert (num_real_inner, num_intv_inner) == (NUM_REAL, NUM_INTV), (
        f"dim/degree mismatch: got ({num_real_inner}, {num_intv_inner})"
    )

    # ── Task metadata (same source as fused_elementwise_compose_degree2)
    k_vec_all, _, inv_idx, mc_all = integer_power_helper_cache.static[(DIM, DEGREE, DEGREE)]
    _, factored_rules = degree_reduction_cache.static[(DIM, 4, DEGREE)]
    py_cast = float
    (task_target_indices, task_tr_exponents_flat, task_multinomial_coeffs,
     task_inner_exponents_flat, task_start_offsets,
     ) = build_grouped_tasks(
        k_vec_all, inv_idx, mc_all, factored_rules,
        num_real_inner, num_total_inner, DIM, py_cast,
    )
    NUM_TASKS = len(task_target_indices)
    INNER_COEFF_LEN_MINUS_1 = num_total_inner - 1

    real_vec_t = wp.types.vector(length=num_real_inner, dtype=wp_dtype)
    intv_vec_t = wp.types.vector(length=num_intv_inner * 2, dtype=wp_dtype)
    tr_vector_t = wp.types.vector(length=2 * DIM, dtype=wp_dtype)

    ia = IntervalArithmetic(wp_dtype)
    interval_mul_si = ia.mul_si
    interval_mul_ii = ia.mul_ii
    interval_square_i = ia.square_i

    exponents_raw = dim_degree_to_exponents_cache.static[(DIM, DEGREE)][0]
    deg2_exponents = exponents_raw[num_real_inner:]

    enclosure_registry = get_elementwise_enclosures(wp_dtype, degree=DEGREE)
    if function_index not in enclosure_registry:
        raise ValueError(f"Unsupported function index: {function_index}")
    target_fn = enclosure_registry[function_index]

    # Substitute eps_widening into the native snippet.
    snippet = _FUSED_DENSE_COMPOSE_NATIVE_SNIPPET.replace(
        "__EPS_WIDENING__", repr(float(eps_widening))
    )
    module_name = (
        f"tinynn_fused_dense_compose_b{batch_size}_d32_fp16_phase2_"
        f"{uuid.uuid4().hex[:6]}"
    )
    _module = _WarpModule(module_name)
    _module.options["enable_backward"] = False
    _module.options["block_dim"] = BLOCK_DIM_FUSED  # = 64

    @wp.func_native(snippet)
    def _native_dense(
        W:      wp.array2d(dtype=wp.float16),
        absW:   wp.array2d(dtype=wp.float16),
        bias:   wp.array1d(dtype=wp.float32),
        x_real: wp.array3d(dtype=wp.float32),
        x_lo:   wp.array3d(dtype=wp.float32),
        x_hi:   wp.array3d(dtype=wp.float32),
        batch_size: int,
        tid:    int,
    ) -> wp.vec128f:
        ...

    # ── Warp DSL compose helper (mirrors fused_elementwise_compose_degree2)
    # NB: this module uses ``from __future__ import annotations``, so the
    # type hints below are stringified at function-def time. We assign
    # ``__annotations__`` manually below so Warp's codegen sees the
    # actual type objects, not strings.
    def _eval_inner_poly_tr(
        tr_bases,
        inner_coeffs_real,
        inner_coeffs_intv,
    ):
        acc_l = inner_coeffs_real[0]
        acc_u = inner_coeffs_real[0]
        for d in range(wp.static(DIM)):
            c = inner_coeffs_real[wp.static(d + 1)]
            z_l = tr_bases[wp.static(2 * d)]
            z_u = tr_bases[wp.static(2 * d + 1)]
            v1, v2 = c * z_l, c * z_u
            acc_l += wp.min(v1, v2)
            acc_u += wp.max(v1, v2)
        for i in range(wp.static(num_intv_inner)):
            c_l = inner_coeffs_intv[wp.static(2 * i)]
            c_u = inner_coeffs_intv[wp.static(2 * i + 1)]
            c_intv = interval_t(c_l, c_u)
            term_val = interval_t(wp_dtype(1), wp_dtype(1))
            for d in range(wp.static(DIM)):
                exp = wp.static(int(deg2_exponents[i][d]))
                if wp.static(exp == 1):
                    z_intv = interval_t(
                        tr_bases[wp.static(2 * d)], tr_bases[wp.static(2 * d + 1)]
                    )
                    term_val = interval_mul_ii(term_val, z_intv)
                elif wp.static(exp == 2):
                    z_intv = interval_t(
                        tr_bases[wp.static(2 * d)], tr_bases[wp.static(2 * d + 1)]
                    )
                    term_val = interval_mul_ii(term_val, interval_square_i(z_intv))
            prod = interval_mul_ii(c_intv, term_val)
            acc_l += prod[0]
            acc_u += prod[1]
        return wp.vec2(acc_l, acc_u)

    # Inject real annotations + decorate as wp.func.
    _eval_inner_poly_tr.__annotations__ = {
        "tr_bases": tr_vector_t,
        "inner_coeffs_real": real_vec_t,
        "inner_coeffs_intv": intv_vec_t,
        "return": wp.vec2,
    }
    eval_inner_poly_tr = wp.func(_eval_inner_poly_tr)

    # Likewise for the kernel below: define plain function, set
    # annotations, decorate.
    def _kernel(
        W,
        absW,
        bias,
        tr_lower,
        tr_upper,
        x_real,
        x_lo,
        x_hi,
        batch_size,
    ):
        tid = wp.tid()

        # Recover (lane, warp_id, block_id) from tid. FFI launch geometry:
        # grid = padded_launch_size_fused(batch) / FFI_BLOCK_DIM blocks,
        # each block has FFI_BLOCK_DIM=256 threads but only the first
        # BLOCK_DIM_FUSED=64 do useful work.
        block_id = tid / wp.static(FFI_BLOCK_DIM)
        t_in_block = tid % wp.static(FFI_BLOCK_DIM)
        warp_id = t_in_block / wp.static(32)
        lane = t_in_block % wp.static(32)
        batch_base_block = block_id * wp.static(BATCH_PER_BLOCK_FUSED)

        # Native dense: returns per-thread vec128f of fragment values.
        post = _native_dense(W, absW, bias, x_real, x_lo, x_hi, batch_size, tid)

        # Idle warps (warp_id >= 2) and threads that map to no batch are
        # filtered by the per-fragment b_idx_cur < batch_size guard below.

        # Build trust region vector once.
        tr_bases = tr_vector_t()
        for d in range(wp.static(DIM)):
            tr_bases[wp.static(2 * d)] = tr_lower[wp.static(d)]
            tr_bases[wp.static(2 * d + 1)] = tr_upper[wp.static(d)]

        # ── Compose loop: 8 frag positions per thread (2 m_tiles × 4
        #    fragment cells). Maps to (b_idx, dim) using the same layout
        #    the native dense's WRITE-FRAG step uses:
        #        r0 = m_base + lane/4
        #        r1 = r0 + 8
        #        col0 = warp_id*8 + 2*(lane%4)
        #        col1 = col0 + 1
        #    frag_pos: 0=(col0,r0) 1=(col1,r0) 2=(col0,r1) 3=(col1,r1)
        if warp_id < wp.static(2):
            for m_tile in range(wp.static(2)):
                m_base = m_tile * wp.static(16)
                r0 = m_base + lane / wp.static(4)
                r1 = r0 + wp.static(8)
                col0_local = warp_id * wp.static(8) + wp.static(2) * (lane % wp.static(4))
                col1_local = col0_local + wp.static(1)
                b0 = batch_base_block + col0_local
                b1 = batch_base_block + col1_local

                for local_pos in range(wp.static(4)):
                    frag_pos = m_tile * wp.static(4) + local_pos
                    if local_pos == wp.static(0) or local_pos == wp.static(2):
                        b_idx_cur = b0
                    else:
                        b_idx_cur = b1
                    if local_pos == wp.static(0) or local_pos == wp.static(1):
                        j_cur = r0
                    else:
                        j_cur = r1

                    if b_idx_cur < batch_size:
                        # Gather inner coeffs for this (b, d) cell.
                        inner_real = real_vec_t()
                        for s in range(wp.static(NUM_REAL)):
                            inner_real[wp.static(s)] = post[wp.static(s) * wp.static(8) + frag_pos]

                        inner_intv = intv_vec_t()
                        for s in range(wp.static(NUM_INTV)):
                            lo_v = post[wp.static(NUM_REAL + s) * wp.static(8) + frag_pos]
                            hi_v = post[wp.static(NUM_REAL + NUM_INTV + s) * wp.static(8) + frag_pos]
                            inner_intv[wp.static(2 * s)]     = lo_v
                            inner_intv[wp.static(2 * s + 1)] = hi_v

                        arg_range_intv = eval_inner_poly_tr(
                            tr_bases, inner_real, inner_intv,
                        )
                        arg_l = arg_range_intv[0]
                        arg_u = arg_range_intv[1]
                        x0 = inner_real[0]

                        enc = target_fn(x0, arg_l, arg_u)
                        p0_outer = enc.p0
                        p1_outer = enc.p1
                        p2_outer = interval_t(enc.p2_l, enc.p2_u)

                        inner_real[0] = wp_dtype(0)

                        result_real = real_vec_t()
                        result_real[0] = p0_outer
                        for i in range(wp.static(1), wp.static(NUM_REAL)):
                            result_real[wp.static(i)] = p1_outer * inner_real[wp.static(i)]

                        result_intv = intv_vec_t()
                        for i in range(wp.static(NUM_INTV)):
                            l = inner_intv[wp.static(2 * i)]
                            u = inner_intv[wp.static(2 * i + 1)]
                            v1, v2 = p1_outer * l, p1_outer * u
                            result_intv[wp.static(2 * i)]     = wp.min(v1, v2)
                            result_intv[wp.static(2 * i + 1)] = wp.max(v1, v2)

                        for t_ in range(wp.static(NUM_TASKS)):
                            acc_l, acc_u = wp_dtype(0), wp_dtype(0)
                            for term_idx in range(
                                wp.static(task_start_offsets[t_]),
                                wp.static(task_start_offsets[t_ + 1]),
                            ):
                                mult_coeff = wp_dtype(wp.static(task_multinomial_coeffs[term_idx]))
                                prod_enclosure = interval_t(wp_dtype(1), wp_dtype(1))
                                for jj in range(wp.static(INNER_COEFF_LEN_MINUS_1)):
                                    exp = wp.static(
                                        task_inner_exponents_flat[
                                            term_idx * INNER_COEFF_LEN_MINUS_1 + jj
                                        ]
                                    )
                                    if wp.static(exp > 0):
                                        base_idx = wp.static(jj + 1)
                                        if wp.static(base_idx < num_real_inner):
                                            val_real = inner_real[wp.static(base_idx)]
                                            prod_enclosure = interval_mul_si(
                                                val_real if wp.static(exp == 1)
                                                else val_real * val_real,
                                                prod_enclosure,
                                            )
                                        else:
                                            mapped_idx = wp.static(base_idx - num_real_inner)
                                            val_intv = interval_t(
                                                inner_intv[wp.static(2 * mapped_idx)],
                                                inner_intv[wp.static(2 * mapped_idx + 1)],
                                            )
                                            prod_enclosure = interval_mul_ii(
                                                prod_enclosure,
                                                val_intv if wp.static(exp == 1)
                                                else interval_square_i(val_intv),
                                            )
                                if wp.static(task_multinomial_coeffs[term_idx] >= 0.0):
                                    acc_l += prod_enclosure[0] * mult_coeff
                                    acc_u += prod_enclosure[1] * mult_coeff
                                else:
                                    acc_l += prod_enclosure[1] * mult_coeff
                                    acc_u += prod_enclosure[0] * mult_coeff

                            task_total = interval_t(acc_l, acc_u)
                            task_enclosure = interval_mul_ii(p2_outer, task_total)

                            for d in range(wp.static(DIM)):
                                z_exp = wp.static(task_tr_exponents_flat[t_ * DIM + d])
                                if wp.static(z_exp == 1):
                                    task_enclosure = interval_mul_ii(
                                        task_enclosure,
                                        interval_t(
                                            tr_bases[wp.static(2 * d)],
                                            tr_bases[wp.static(2 * d + 1)],
                                        ),
                                    )
                                elif wp.static(z_exp == 2):
                                    z_intv = interval_t(
                                        tr_bases[wp.static(2 * d)],
                                        tr_bases[wp.static(2 * d + 1)],
                                    )
                                    task_enclosure = interval_mul_ii(
                                        task_enclosure, interval_square_i(z_intv),
                                    )

                            target_idx = wp.static(task_target_indices[t_])
                            result_intv[wp.static(2 * target_idx)]     += task_enclosure[0]
                            result_intv[wp.static(2 * target_idx + 1)] += task_enclosure[1]

                        for k in range(wp.static(NUM_REAL)):
                            x_real[wp.static(k), b_idx_cur, j_cur] = result_real[wp.static(k)]
                        for k in range(wp.static(NUM_INTV)):
                            x_lo[wp.static(k), b_idx_cur, j_cur] = result_intv[wp.static(2 * k)]
                            x_hi[wp.static(k), b_idx_cur, j_cur] = result_intv[wp.static(2 * k + 1)]

    _kernel.__annotations__ = {
        "W":        wp.array2d(dtype=wp.float16),
        "absW":     wp.array2d(dtype=wp.float16),
        "bias":     wp.array1d(dtype=wp.float32),
        "tr_lower": wp.array1d(dtype=wp.float32),
        "tr_upper": wp.array1d(dtype=wp.float32),
        "x_real":   wp.array3d(dtype=wp.float32),
        "x_lo":     wp.array3d(dtype=wp.float32),
        "x_hi":     wp.array3d(dtype=wp.float32),
        "batch_size": int,
    }
    kernel = wp.kernel(enable_backward=False, module=_module)(_kernel)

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


# ─── Phase 3: multi-layer fused MLP (dense + compose) × num_middle ────
#
# Architecture (chosen for tractability + bit-equality):
#   * Each layer in num_middle is one (native dense → DSL compose) step.
#   * Layer loop is a Python `for` that Warp DSL unrolls at codegen time;
#     `depth` (and therefore num_middle) is a build-time constant baked
#     into the factory + module-name so cache keys are unique per depth.
#   * Activations stay register-resident between dense and compose
#     within a layer (Phase 2's ``wp.vec128f`` design — unchanged).
#   * Across layer boundaries, activations spill to global ``x_real /
#     x_lo / x_hi`` (in-place via aliasing). The native dense loads them
#     to smem at the start of every layer; DSL compose writes them back
#     to global at the end of every layer.
#
# Why activations don't stay smem-resident across the layer boundary:
#   `__shared__` declarations inside two distinct ``@wp.func_native``
#   bodies become two *distinct* static smem allocations even when the
#   variable name matches — CUDA's per-function static-storage rule. A
#   Phase 2-style native that returns ``vec128f`` cannot share its smem
#   activation buffer with a sibling helper that would write composed
#   values back. The clean workaround would be to inline both dense AND
#   compose inside one big native (smem persists across the *layer
#   loop* but stays inside the same native call), but that requires
#   porting the metadata-driven Warp-DSL compose body (~200 LoC + the
#   1300-line swish enclosure) to C++. That trades known-good DSL code
#   for a high-risk port and breaks the bit-equality contract on first
#   error.
#
# Performance impact: this Phase 3 still pays one global R/W per
# activation per layer (same as the per-layer FFI chain), but cuts:
#   * (num_middle - 1) kernel launches → 1 launch
#   * (num_middle - 1) host-side FFI marshal/unmarshal calls
#   * trust-region vector + tr-exponent metadata is built once instead
#     of per-layer
# A future Phase 3.5 that ports compose to C++ can keep activations in
# smem across layers for further memory-traffic savings.

# Per-layer ``__syncthreads()`` at the start of each dense iteration is
# necessary: the previous iter's DSL compose writes to GLOBAL memory at
# (b_idx_cur, j_cur) cells, but the cooperative load distributes (s, b,
# dim) cells across threads in a different pattern. Without an
# inter-iter barrier, thread T1's load may race with thread T2's
# previous-iter compose write to the same cell.

_FUSED_MLP_NATIVE_SNIPPET = r"""
    // Phase 3 native: per-layer dense for d_hidden=32, fp16 TC, bp=16,
    // 2 working warps. Reads Wh[layer], absWh[layer], bh[layer] from
    // stacked arrays; loads activations from x_real/x_lo/x_hi; runs
    // 2x2 mma; returns wp::vec_t<128, float> per-thread (Phase 2 layout).
    //
    // The leading __syncthreads() ensures the previous iter's DSL
    // compose writes to global x_* are visible before this iter loads.
    // On layer 0 it is harmless (no prior writes that must be observed).
    __syncthreads();

    const wp::half* Wh_ptr    = Wh.data;
    const wp::half* absWh_ptr = absWh.data;
    const float*    bh_ptr    = bh.data;
    const float*    x_real_ptr = x_real.data;
    const float*    x_lo_ptr   = x_lo.data;
    const float*    x_hi_ptr   = x_hi.data;

    // Stacked-array layer strides (in element units).
    const int Wh_layer_stride    = Wh.strides[0]    / (int)sizeof(wp::half);
    const int absWh_layer_stride = absWh.strides[0] / (int)sizeof(wp::half);
    const int bh_layer_stride    = bh.strides[0]    / (int)sizeof(float);

    // Per-layer pointers into the stacked slab.
    const wp::half* W_ptr    = Wh_ptr    + layer * Wh_layer_stride;
    const wp::half* absW_ptr = absWh_ptr + layer * absWh_layer_stride;
    const float*    b_ptr    = bh_ptr    + layer * bh_layer_stride;

    const int xr_slot_stride = x_real.strides[0] / (int)sizeof(float);
    const int xr_b_stride    = x_real.strides[1] / (int)sizeof(float);
    const int xi_slot_stride = x_lo.strides[0]   / (int)sizeof(float);
    const int xi_b_stride    = x_lo.strides[1]   / (int)sizeof(float);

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
    const int batch_base_block = blockIdx.x * 16;

    wp::half* z_smem = smem_x + warp_id * 32 * 8;

    wp::vec_t<128, wp::float32> post;

    // ── Cooperative weight + bias load (per-layer slab).
    if (t < 64) {
        #pragma unroll
        for (int i = 0; i < (32 * 32 / 64); i++) {
            const int idx = i * 64 + t;
            smem_W[idx]    = W_ptr[idx];
            smem_absW[idx] = absW_ptr[idx];
        }
    }
    if (t < 32) smem_bias[t] = b_ptr[t];

    // ── Cooperative activation load to smem (reads in-place x_*).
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

    if (warp_id < 2) {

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

    // Real coefficients pass.
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        STAGE_SLOT_SMEM(smem_z_real, s);
        float c_arr[8];
        const int ab = (s == 0) ? 1 : 0;
        RUN_MMA_2x2(c_arr, smem_W, ab);
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            post[s * 8 + i] = c_arr[i];
        }
    }

    // Interval pass.
    #pragma unroll
    for (int s = 0; s < 6; s++) {
        STAGE_INTERVAL_SMEM(s, +1);
        float c_arr[8];
        RUN_MMA_2x2(c_arr, smem_W, 0);

        STAGE_INTERVAL_SMEM(s, -1);
        float hw_arr[8];
        RUN_MMA_2x2(hw_arr, smem_absW, 0);

        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const float c_v  = c_arr[i];
            const float hw_v = hw_arr[i];
            const float eps  = __EPS_WIDENING__f;
            const float hw_p = hw_v + (fabsf(c_v) + hw_v) * eps;
            post[(4 + s) * 8 + i]  = c_v - hw_p;
            post[(10 + s) * 8 + i] = c_v + hw_p;
        }
    }

    #undef STAGE_SLOT_SMEM
    #undef STAGE_INTERVAL_SMEM
    #undef RUN_MMA_2x2

    } // end if (warp_id < 2)

    return post;
"""


def build_tinynn_fused_mlp(
    batch_size: int,
    depth: int,
    eps_widening: float,
    return_jax_ffi_flag: bool = True,
):
    """Phase 3: multi-layer fused MLP — (dense + degree-2 compose) × (depth - 2)
    in ONE Warp kernel launch.

    Hardcoded: d_hidden=32, dim=3, max_degree=2, swish, fp16 TC.

    Output is bit-equal to ``[dense_FFI, compose_b_FFI] × num_middle`` on
    the same input, where ``num_middle = depth - 2``.

    Architecture: per-layer dense returns a ``wp.vec128f`` in registers
    (Phase 2 design); DSL compose reads that vec, computes composed
    coefficients per (b, dim) cell, writes to ``x_real / x_lo / x_hi``
    in-place. The Python loop ``for layer_py in range(num_middle)``
    unrolls at Warp codegen time (num_middle is a build-time constant).
    Across layer boundaries, activations spill to global ``x_*`` (in
    place via aliasing).
    """
    from jnp_bounds.elementwise_functions import FUNCTION_NAME_MAP
    from jnp_bounds.utils.degree_reduction import degree_reduction_cache
    from jnp_bounds.utils.dim_degree_coefficients import (
        dim_degree_to_coeff_len_cache, dim_degree_to_exponents_cache,
    )
    from jnp_bounds.utils.integer_power import integer_power_helper_cache
    from jnp_bounds.warp_kernels.interval_arithmetic import IntervalArithmetic
    from jnp_bounds.warp_kernels.utils.task_metadata import build_grouped_tasks
    from jnp_bounds.warp_kernels.utils.types import dtype_to_vec2_map
    from jnp_bounds.warp_kernels.enclosures.elementwise_enclosures import (
        get_elementwise_enclosures,
    )

    assert depth >= 3, f"Phase 3 requires depth >= 3, got {depth}"
    num_middle = depth - 2

    # Hardcoded compose params (matches Phase 2).
    DIM = 3
    DEGREE = 2
    function_index = FUNCTION_NAME_MAP["swish"]
    wp_dtype = wp.float32
    interval_t = dtype_to_vec2_map[wp_dtype]

    num_real_inner = dim_degree_to_coeff_len_cache[(DIM, 1)]
    num_total_inner = dim_degree_to_coeff_len_cache[(DIM, DEGREE)]
    num_intv_inner = num_total_inner - num_real_inner
    assert (num_real_inner, num_intv_inner) == (NUM_REAL, NUM_INTV)

    k_vec_all, _, inv_idx, mc_all = integer_power_helper_cache.static[(DIM, DEGREE, DEGREE)]
    _, factored_rules = degree_reduction_cache.static[(DIM, 4, DEGREE)]
    py_cast = float
    (task_target_indices, task_tr_exponents_flat, task_multinomial_coeffs,
     task_inner_exponents_flat, task_start_offsets,
     ) = build_grouped_tasks(
        k_vec_all, inv_idx, mc_all, factored_rules,
        num_real_inner, num_total_inner, DIM, py_cast,
    )
    NUM_TASKS = len(task_target_indices)
    INNER_COEFF_LEN_MINUS_1 = num_total_inner - 1

    real_vec_t = wp.types.vector(length=num_real_inner, dtype=wp_dtype)
    intv_vec_t = wp.types.vector(length=num_intv_inner * 2, dtype=wp_dtype)
    tr_vector_t = wp.types.vector(length=2 * DIM, dtype=wp_dtype)

    ia = IntervalArithmetic(wp_dtype)
    interval_mul_si = ia.mul_si
    interval_mul_ii = ia.mul_ii
    interval_square_i = ia.square_i

    exponents_raw = dim_degree_to_exponents_cache.static[(DIM, DEGREE)][0]
    deg2_exponents = exponents_raw[num_real_inner:]

    enclosure_registry = get_elementwise_enclosures(wp_dtype, degree=DEGREE)
    if function_index not in enclosure_registry:
        raise ValueError(f"Unsupported function index: {function_index}")
    target_fn = enclosure_registry[function_index]

    snippet = _FUSED_MLP_NATIVE_SNIPPET.replace(
        "__EPS_WIDENING__", repr(float(eps_widening))
    )
    module_name = (
        f"tinynn_fused_mlp_b{batch_size}_d32_D{depth}_fp16_phase3_"
        f"{uuid.uuid4().hex[:6]}"
    )
    _module = _WarpModule(module_name)
    _module.options["enable_backward"] = False
    _module.options["block_dim"] = BLOCK_DIM_FUSED  # = 64

    @wp.func_native(snippet)
    def _native_dense_layer(
        Wh:     wp.array3d(dtype=wp.float16),
        absWh:  wp.array3d(dtype=wp.float16),
        bh:     wp.array2d(dtype=wp.float32),
        x_real: wp.array3d(dtype=wp.float32),
        x_lo:   wp.array3d(dtype=wp.float32),
        x_hi:   wp.array3d(dtype=wp.float32),
        batch_size: int,
        layer:  int,
        tid:    int,
    ) -> wp.vec128f:
        ...

    def _eval_inner_poly_tr(
        tr_bases,
        inner_coeffs_real,
        inner_coeffs_intv,
    ):
        acc_l = inner_coeffs_real[0]
        acc_u = inner_coeffs_real[0]
        for d in range(wp.static(DIM)):
            c = inner_coeffs_real[wp.static(d + 1)]
            z_l = tr_bases[wp.static(2 * d)]
            z_u = tr_bases[wp.static(2 * d + 1)]
            v1, v2 = c * z_l, c * z_u
            acc_l += wp.min(v1, v2)
            acc_u += wp.max(v1, v2)
        for i in range(wp.static(num_intv_inner)):
            c_l = inner_coeffs_intv[wp.static(2 * i)]
            c_u = inner_coeffs_intv[wp.static(2 * i + 1)]
            c_intv = interval_t(c_l, c_u)
            term_val = interval_t(wp_dtype(1), wp_dtype(1))
            for d in range(wp.static(DIM)):
                exp = wp.static(int(deg2_exponents[i][d]))
                if wp.static(exp == 1):
                    z_intv = interval_t(
                        tr_bases[wp.static(2 * d)], tr_bases[wp.static(2 * d + 1)]
                    )
                    term_val = interval_mul_ii(term_val, z_intv)
                elif wp.static(exp == 2):
                    z_intv = interval_t(
                        tr_bases[wp.static(2 * d)], tr_bases[wp.static(2 * d + 1)]
                    )
                    term_val = interval_mul_ii(term_val, interval_square_i(z_intv))
            prod = interval_mul_ii(c_intv, term_val)
            acc_l += prod[0]
            acc_u += prod[1]
        return wp.vec2(acc_l, acc_u)

    _eval_inner_poly_tr.__annotations__ = {
        "tr_bases": tr_vector_t,
        "inner_coeffs_real": real_vec_t,
        "inner_coeffs_intv": intv_vec_t,
        "return": wp.vec2,
    }
    eval_inner_poly_tr = wp.func(_eval_inner_poly_tr)

    def _kernel(
        Wh,
        absWh,
        bh,
        tr_lower,
        tr_upper,
        x_real,
        x_lo,
        x_hi,
        batch_size,
    ):
        tid = wp.tid()

        block_id = tid / wp.static(FFI_BLOCK_DIM)
        t_in_block = tid % wp.static(FFI_BLOCK_DIM)
        warp_id = t_in_block / wp.static(32)
        lane = t_in_block % wp.static(32)
        batch_base_block = block_id * wp.static(BATCH_PER_BLOCK_FUSED)

        # Build trust region vector once (shared across all layers).
        tr_bases = tr_vector_t()
        for d in range(wp.static(DIM)):
            tr_bases[wp.static(2 * d)] = tr_lower[wp.static(d)]
            tr_bases[wp.static(2 * d + 1)] = tr_upper[wp.static(d)]

        # ── Layer loop (Python-unrolled at codegen time). ──────────
        for layer_py in range(wp.static(num_middle)):
            # Native dense for this layer.
            post = _native_dense_layer(
                Wh, absWh, bh, x_real, x_lo, x_hi,
                batch_size, wp.static(layer_py), tid,
            )

            # DSL compose: vec128f → write to x_*.
            if warp_id < wp.static(2):
                for m_tile in range(wp.static(2)):
                    m_base = m_tile * wp.static(16)
                    r0 = m_base + lane / wp.static(4)
                    r1 = r0 + wp.static(8)
                    col0_local = warp_id * wp.static(8) + wp.static(2) * (lane % wp.static(4))
                    col1_local = col0_local + wp.static(1)
                    b0 = batch_base_block + col0_local
                    b1 = batch_base_block + col1_local

                    for local_pos in range(wp.static(4)):
                        frag_pos = m_tile * wp.static(4) + local_pos
                        if local_pos == wp.static(0) or local_pos == wp.static(2):
                            b_idx_cur = b0
                        else:
                            b_idx_cur = b1
                        if local_pos == wp.static(0) or local_pos == wp.static(1):
                            j_cur = r0
                        else:
                            j_cur = r1

                        if b_idx_cur < batch_size:
                            inner_real = real_vec_t()
                            for s in range(wp.static(NUM_REAL)):
                                inner_real[wp.static(s)] = post[wp.static(s) * wp.static(8) + frag_pos]

                            inner_intv = intv_vec_t()
                            for s in range(wp.static(NUM_INTV)):
                                lo_v = post[wp.static(NUM_REAL + s) * wp.static(8) + frag_pos]
                                hi_v = post[wp.static(NUM_REAL + NUM_INTV + s) * wp.static(8) + frag_pos]
                                inner_intv[wp.static(2 * s)]     = lo_v
                                inner_intv[wp.static(2 * s + 1)] = hi_v

                            arg_range_intv = eval_inner_poly_tr(
                                tr_bases, inner_real, inner_intv,
                            )
                            arg_l = arg_range_intv[0]
                            arg_u = arg_range_intv[1]
                            x0 = inner_real[0]

                            enc = target_fn(x0, arg_l, arg_u)
                            p0_outer = enc.p0
                            p1_outer = enc.p1
                            p2_outer = interval_t(enc.p2_l, enc.p2_u)

                            inner_real[0] = wp_dtype(0)

                            result_real = real_vec_t()
                            result_real[0] = p0_outer
                            for i in range(wp.static(1), wp.static(NUM_REAL)):
                                result_real[wp.static(i)] = p1_outer * inner_real[wp.static(i)]

                            result_intv = intv_vec_t()
                            for i in range(wp.static(NUM_INTV)):
                                l = inner_intv[wp.static(2 * i)]
                                u = inner_intv[wp.static(2 * i + 1)]
                                v1, v2 = p1_outer * l, p1_outer * u
                                result_intv[wp.static(2 * i)]     = wp.min(v1, v2)
                                result_intv[wp.static(2 * i + 1)] = wp.max(v1, v2)

                            for t_ in range(wp.static(NUM_TASKS)):
                                acc_l, acc_u = wp_dtype(0), wp_dtype(0)
                                for term_idx in range(
                                    wp.static(task_start_offsets[t_]),
                                    wp.static(task_start_offsets[t_ + 1]),
                                ):
                                    mult_coeff = wp_dtype(wp.static(task_multinomial_coeffs[term_idx]))
                                    prod_enclosure = interval_t(wp_dtype(1), wp_dtype(1))
                                    for jj in range(wp.static(INNER_COEFF_LEN_MINUS_1)):
                                        exp = wp.static(
                                            task_inner_exponents_flat[
                                                term_idx * INNER_COEFF_LEN_MINUS_1 + jj
                                            ]
                                        )
                                        if wp.static(exp > 0):
                                            base_idx = wp.static(jj + 1)
                                            if wp.static(base_idx < num_real_inner):
                                                val_real = inner_real[wp.static(base_idx)]
                                                prod_enclosure = interval_mul_si(
                                                    val_real if wp.static(exp == 1)
                                                    else val_real * val_real,
                                                    prod_enclosure,
                                                )
                                            else:
                                                mapped_idx = wp.static(base_idx - num_real_inner)
                                                val_intv = interval_t(
                                                    inner_intv[wp.static(2 * mapped_idx)],
                                                    inner_intv[wp.static(2 * mapped_idx + 1)],
                                                )
                                                prod_enclosure = interval_mul_ii(
                                                    prod_enclosure,
                                                    val_intv if wp.static(exp == 1)
                                                    else interval_square_i(val_intv),
                                                )
                                    if wp.static(task_multinomial_coeffs[term_idx] >= 0.0):
                                        acc_l += prod_enclosure[0] * mult_coeff
                                        acc_u += prod_enclosure[1] * mult_coeff
                                    else:
                                        acc_l += prod_enclosure[1] * mult_coeff
                                        acc_u += prod_enclosure[0] * mult_coeff

                                task_total = interval_t(acc_l, acc_u)
                                task_enclosure = interval_mul_ii(p2_outer, task_total)

                                for d in range(wp.static(DIM)):
                                    z_exp = wp.static(task_tr_exponents_flat[t_ * DIM + d])
                                    if wp.static(z_exp == 1):
                                        task_enclosure = interval_mul_ii(
                                            task_enclosure,
                                            interval_t(
                                                tr_bases[wp.static(2 * d)],
                                                tr_bases[wp.static(2 * d + 1)],
                                            ),
                                        )
                                    elif wp.static(z_exp == 2):
                                        z_intv = interval_t(
                                            tr_bases[wp.static(2 * d)],
                                            tr_bases[wp.static(2 * d + 1)],
                                        )
                                        task_enclosure = interval_mul_ii(
                                            task_enclosure, interval_square_i(z_intv),
                                        )

                                target_idx = wp.static(task_target_indices[t_])
                                result_intv[wp.static(2 * target_idx)]     += task_enclosure[0]
                                result_intv[wp.static(2 * target_idx + 1)] += task_enclosure[1]

                            for k in range(wp.static(NUM_REAL)):
                                x_real[wp.static(k), b_idx_cur, j_cur] = result_real[wp.static(k)]
                            for k in range(wp.static(NUM_INTV)):
                                x_lo[wp.static(k), b_idx_cur, j_cur] = result_intv[wp.static(2 * k)]
                                x_hi[wp.static(k), b_idx_cur, j_cur] = result_intv[wp.static(2 * k + 1)]

    _kernel.__annotations__ = {
        "Wh":       wp.array3d(dtype=wp.float16),
        "absWh":    wp.array3d(dtype=wp.float16),
        "bh":       wp.array2d(dtype=wp.float32),
        "tr_lower": wp.array1d(dtype=wp.float32),
        "tr_upper": wp.array1d(dtype=wp.float32),
        "x_real":   wp.array3d(dtype=wp.float32),
        "x_lo":     wp.array3d(dtype=wp.float32),
        "x_hi":     wp.array3d(dtype=wp.float32),
        "batch_size": int,
    }
    kernel = wp.kernel(enable_backward=False, module=_module)(_kernel)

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
