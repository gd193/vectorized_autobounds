"""Multi-layer TinyNN fused K_B'/K_B (affine + optional compose) via raw
PTX mma.sync. Extends the ``_k_b_prime_tc_d64.py`` pattern to d_hidden=32
and adds a ``depth`` outer loop that runs all layers in one FFI launch.

Current scope: **A2-stage-1** — multi-layer *Dense* stack only. Each
layer's activation is IDENTITY; swish compose is added in A2-stage-2.

Flow per layer i:
    1. Cooperative load W[i], |W[i]|, bias[i] into smem.
    2. 2x2 real-slot matmuls against W → real_fragments (bias on slot 0).
    3. 6x center/half-width matmuls against W, |W| → interval fragments.
    4. Apply eps_widening to half-widths; reconstruct lo/hi.
    5. Write fragments to scratch (inter-layer) or to final output.

Inter-layer state lives in two global scratch buffers (ping-pong):
    scratch_A_{real,lo,hi} and scratch_B_{real,lo,hi}, each same shape as
    input. This avoids the complex register-resident inter-layer state
    approach; launch cost is one FFI call + D-1 global round-trips of
    (num_coef × batch × d_hidden × 4B) values each. For d_hidden=32,
    batch=1024, num_coef=16: ~0.5 MB per round-trip, trivial at TC speed.

Swap-readiness: the per-layer MMA macros (RUN_MMA_2x2) are the Phase-B
swap point. Phase B replaces these with Ozaki-II int8 sequences; the
outer control flow and widening logic stay put.
"""

import uuid

import warp as wp
from warp._src.context import Module as _WarpModule


# Layout constants (mirrors _k_b_prime_tc_d64.py, scaled to d_hidden=32)
D_HIDDEN = 32
NUM_REAL = 4    # deg-1 input: 4 real coefs for dim=3
NUM_INTV = 6    # deg-2 interval: 6 intv coefs for dim=3
BATCH_PER_WARP = 8
WARPS_PER_BLOCK = 4
BLOCK_DIM = WARPS_PER_BLOCK * 32
BATCH_PER_BLOCK = WARPS_PER_BLOCK * BATCH_PER_WARP


def _make_snippet(depth: int, eps_widening: float) -> str:
    """Emit the C++/PTX snippet body for a ``depth``-layer fused forward."""
    # Note: this snippet uses DEPTH and EPS_WIDENING as Python-expanded
    # constants, so the full loop unrolls at compile time and nvcc
    # can size the smem allocations.
    return rf"""
    // ================================================================
    // Multi-layer fused TinyNN TC kernel (A2-stage-1: identity activation).
    //   DEPTH = {depth}
    //   D_HIDDEN = {D_HIDDEN}
    //   NUM_REAL = {NUM_REAL}
    //   NUM_INTV = {NUM_INTV}
    //   EPS_WIDENING = {eps_widening}f
    // Shapes:
    //   W_all    : (DEPTH, D_HIDDEN, D_HIDDEN)  fp16
    //   absW_all : (DEPTH, D_HIDDEN, D_HIDDEN)  fp16
    //   bias_all : (DEPTH, D_HIDDEN)            fp32
    //   x_real_in : (NUM_REAL, batch, D_HIDDEN) fp32
    //   x_lo_in   : (NUM_INTV, batch, D_HIDDEN) fp32
    //   x_hi_in   : (NUM_INTV, batch, D_HIDDEN) fp32
    //   scratch_A_real : same as x_real_in
    //   scratch_A_lo, hi : same as x_lo_in/hi_in
    //   scratch_B_* : same shape as scratch_A_*
    //   out_real/lo/hi : same shape as x_real_in/lo_in/hi_in
    // ================================================================
    const wp::half* W_all_ptr    = W_all.data;
    const wp::half* absW_all_ptr = absW_all.data;
    const float*    b_all_ptr    = bias_all.data;
    const float*    x_real_ptr   = x_real.data;
    const float*    x_lo_ptr     = x_lo.data;
    const float*    x_hi_ptr     = x_hi.data;
    float*          scratchA_real = scratch_A_real.data;
    float*          scratchA_lo   = scratch_A_lo.data;
    float*          scratchA_hi   = scratch_A_hi.data;
    float*          scratchB_real = scratch_B_real.data;
    float*          scratchB_lo   = scratch_B_lo.data;
    float*          scratchB_hi   = scratch_B_hi.data;
    float*          out_real_ptr  = out_real.data;
    float*          out_lo_ptr    = out_lo.data;
    float*          out_hi_ptr    = out_hi.data;

    const int xr_slot_stride = x_real.strides[0] / (int)sizeof(float);
    const int xr_b_stride    = x_real.strides[1] / (int)sizeof(float);
    const int xi_slot_stride = x_lo.strides[0]   / (int)sizeof(float);
    const int xi_b_stride    = x_lo.strides[1]   / (int)sizeof(float);

    const int W_layer_stride = W_all.strides[0]  / (int)sizeof(wp::half);
    const int b_layer_stride = bias_all.strides[0] / (int)sizeof(float);

    // ================================================================
    // Shared memory
    // ================================================================
    __shared__ __align__(16) wp::half smem_W[{D_HIDDEN} * {D_HIDDEN}];
    __shared__ __align__(16) wp::half smem_absW[{D_HIDDEN} * {D_HIDDEN}];
    __shared__ __align__(16) float    smem_bias[{D_HIDDEN}];
    __shared__ __align__(16) wp::half smem_x[4 * {D_HIDDEN} * 8];  // one tile per warp

    const int t       = threadIdx.x;
    const int warp_id = t / 32;
    const int lane    = t % 32;
    const int batch_base = blockIdx.x * 32 + warp_id * 8;

    wp::half* z_smem = smem_x + warp_id * {D_HIDDEN} * 8;

    // ================================================================
    // Macros
    // ================================================================

    // STAGE_SLOT: copy a (d_hidden=32, B=8) slot from the given fp32 source
    // into z_smem, casting to fp16. For d_hidden=32, one iteration covers
    // all 32 rows with 32 threads.
    #define STAGE_SLOT(xsp, b_str)                                              \
        do {{                                                                   \
            const int row = lane;                                               \
            for (int col = 0; col < 8; col++) {{                                \
                const int b_idx = batch_base + col;                             \
                float v = 0.0f;                                                 \
                if (b_idx < batch_size) {{                                      \
                    v = (xsp)[b_idx * (b_str) + row];                           \
                }}                                                              \
                z_smem[row * 8 + col] = wp::half(v);                            \
            }}                                                                  \
            __syncwarp();                                                       \
        }} while(0)

    // RUN_MMA_2x2: 2 M-tiles × 2 K-tiles for d_hidden=32, one warp-output
    // of (32 rows × 8 cols) = 2x1 mma.sync tiles in M × 1 tile in N.
    // Produces 8 fp32 fragments per thread: c_out[m_tile*4 + {{0..3}}].
    //   c_out[0..3] : M-tile 0 fragments
    //   c_out[4..7] : M-tile 1 fragments
    #define RUN_MMA_2x2(c_out, w_base, add_bias_flag)                           \
        do {{                                                                   \
            for (int m_tile = 0; m_tile < 2; m_tile++) {{                       \
                const int m_base = m_tile * 16;                                 \
                float c0, c1, c2, c3;                                           \
                if (add_bias_flag) {{                                           \
                    const float bv_r0 = smem_bias[m_base + lane / 4];           \
                    const float bv_r1 = smem_bias[m_base + lane / 4 + 8];       \
                    c0 = bv_r0; c1 = bv_r0; c2 = bv_r1; c3 = bv_r1;             \
                }} else {{                                                      \
                    c0 = 0.0f; c1 = 0.0f; c2 = 0.0f; c3 = 0.0f;                 \
                }}                                                              \
                for (int k_tile = 0; k_tile < 2; k_tile++) {{                   \
                    uint32_t b0, b1;                                            \
                    {{                                                          \
                        const int row = (lane & 15) + k_tile * 16;              \
                        const wp::half* p = z_smem + row * 8;                   \
                        uint32_t p_s = static_cast<uint32_t>(                   \
                            __cvta_generic_to_shared(p));                       \
                        asm volatile(                                           \
                            "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 "   \
                            "{{%0, %1}}, [%2];\n"                               \
                            : "=r"(b0), "=r"(b1)                                \
                            : "r"(p_s));                                        \
                    }}                                                          \
                    uint32_t a0, a1, a2, a3;                                    \
                    {{                                                          \
                        const int sub = lane / 8;                               \
                        const int row_in_sub = lane % 8;                        \
                        const int row_off = (sub & 1) * 8;                      \
                        const int col_off = (sub / 2) * 8;                      \
                        const wp::half* p = (w_base)                            \
                            + (m_base + row_in_sub + row_off) * {D_HIDDEN}      \
                            + (k_tile * 16 + col_off);                          \
                        uint32_t p_s = static_cast<uint32_t>(                   \
                            __cvta_generic_to_shared(p));                       \
                        asm volatile(                                           \
                            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "         \
                            "{{%0, %1, %2, %3}}, [%4];\n"                       \
                            : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)            \
                            : "r"(p_s));                                        \
                    }}                                                          \
                    asm volatile(                                               \
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "    \
                        "{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, " \
                        "{{%0, %1, %2, %3}};\n"                                 \
                        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)                \
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),                   \
                          "r"(b0), "r"(b1));                                    \
                }}                                                              \
                c_out[m_tile*4 + 0] = c0;                                       \
                c_out[m_tile*4 + 1] = c1;                                       \
                c_out[m_tile*4 + 2] = c2;                                       \
                c_out[m_tile*4 + 3] = c3;                                       \
            }}                                                                  \
        }} while(0)

    // WRITE_FRAG: write an 8-frag array (2 M-tiles × 4 per thread) to
    // out[b_idx, j] using the standard m16n8k16 lane layout.
    #define WRITE_FRAG(out_base, b_str, c_arr)                                  \
        do {{                                                                   \
            for (int m_tile = 0; m_tile < 2; m_tile++) {{                       \
                const int m_base = m_tile * 16;                                 \
                const int r0 = m_base + lane / 4;                               \
                const int r1 = r0 + 8;                                          \
                const int col0 = batch_base + 2 * (lane % 4);                   \
                const int col1 = col0 + 1;                                      \
                if (col0 < batch_size) {{                                       \
                    (out_base)[col0 * (b_str) + r0] = c_arr[m_tile*4 + 0];      \
                    (out_base)[col0 * (b_str) + r1] = c_arr[m_tile*4 + 2];      \
                }}                                                              \
                if (col1 < batch_size) {{                                       \
                    (out_base)[col1 * (b_str) + r0] = c_arr[m_tile*4 + 1];      \
                    (out_base)[col1 * (b_str) + r1] = c_arr[m_tile*4 + 3];      \
                }}                                                              \
            }}                                                                  \
        }} while(0)

    // ================================================================
    // Outer layer loop.
    // For each layer:
    //   - source pointers = (layer 0 ? inputs : scratch[prev])
    //   - target pointers = (layer DEPTH-1 ? outputs : scratch[cur])
    // Scratch ping-pong: even layers write to B (consumed by odd layer),
    // odd layers write to A.
    // ================================================================
    #pragma unroll
    for (int layer = 0; layer < {depth}; layer++) {{
        // Pick source pointers
        const float* src_real = (layer == 0) ? x_real_ptr
                              : ((layer % 2 == 1) ? scratchB_real : scratchA_real);
        const float* src_lo   = (layer == 0) ? x_lo_ptr
                              : ((layer % 2 == 1) ? scratchB_lo   : scratchA_lo);
        const float* src_hi   = (layer == 0) ? x_hi_ptr
                              : ((layer % 2 == 1) ? scratchB_hi   : scratchA_hi);
        // Pick target pointers
        float* dst_real = (layer == {depth} - 1) ? out_real_ptr
                        : ((layer % 2 == 0) ? scratchB_real : scratchA_real);
        float* dst_lo   = (layer == {depth} - 1) ? out_lo_ptr
                        : ((layer % 2 == 0) ? scratchB_lo   : scratchA_lo);
        float* dst_hi   = (layer == {depth} - 1) ? out_hi_ptr
                        : ((layer % 2 == 0) ? scratchB_hi   : scratchA_hi);

        // --- Cooperative weight / bias load for this layer ---
        const wp::half* W_src    = W_all_ptr    + layer * W_layer_stride;
        const wp::half* absW_src = absW_all_ptr + layer * W_layer_stride;
        const float*    b_src    = b_all_ptr    + layer * b_layer_stride;

        // W layer is (d_hidden × d_hidden) = 1024 elements, 128 threads -> 8 each.
        #pragma unroll
        for (int i = 0; i < ({D_HIDDEN} * {D_HIDDEN} / 128); i++) {{
            const int idx = i * 128 + t;
            smem_W[idx]    = W_src[idx];
            smem_absW[idx] = absW_src[idx];
        }}
        if (t < {D_HIDDEN}) smem_bias[t] = b_src[t];
        __syncthreads();

        // --- Real slots ---
        #pragma unroll
        for (int s = 0; s < {NUM_REAL}; s++) {{
            const float* xsp = src_real + s * xr_slot_stride;
            STAGE_SLOT(xsp, xr_b_stride);
            float c_arr[8];
            const int ab = (s == 0) ? 1 : 0;
            RUN_MMA_2x2(c_arr, smem_W, ab);
            float* out_base = dst_real + s * xr_slot_stride;
            WRITE_FRAG(out_base, xr_b_stride, c_arr);
        }}

        // --- Interval slots ---
        #pragma unroll
        for (int s = 0; s < {NUM_INTV}; s++) {{
            const float* xlo_sp = src_lo + s * xi_slot_stride;
            const float* xhi_sp = src_hi + s * xi_slot_stride;

            // c-pass: stage (lo + hi) / 2 into z_smem
            {{
                const int row = lane;
                for (int col = 0; col < 8; col++) {{
                    const int b_idx = batch_base + col;
                    float lo_v = 0.0f, hi_v = 0.0f;
                    if (b_idx < batch_size) {{
                        lo_v = xlo_sp[b_idx * xi_b_stride + row];
                        hi_v = xhi_sp[b_idx * xi_b_stride + row];
                    }}
                    z_smem[row * 8 + col] = wp::half((lo_v + hi_v) * 0.5f);
                }}
                __syncwarp();
            }}
            float c_arr[8];
            RUN_MMA_2x2(c_arr, smem_W, 0);

            // hw-pass: stage (hi - lo) / 2 into z_smem
            {{
                const int row = lane;
                for (int col = 0; col < 8; col++) {{
                    const int b_idx = batch_base + col;
                    float lo_v = 0.0f, hi_v = 0.0f;
                    if (b_idx < batch_size) {{
                        lo_v = xlo_sp[b_idx * xi_b_stride + row];
                        hi_v = xhi_sp[b_idx * xi_b_stride + row];
                    }}
                    z_smem[row * 8 + col] = wp::half((hi_v - lo_v) * 0.5f);
                }}
                __syncwarp();
            }}
            float hw_arr[8];
            RUN_MMA_2x2(hw_arr, smem_absW, 0);

            // Reconstruct lo = c - hw', hi = c + hw' with widening hw'.
            float lo_arr[8];
            float hi_arr[8];
            #pragma unroll
            for (int i = 0; i < 8; i++) {{
                const float c_v  = c_arr[i];
                const float hw_v = hw_arr[i];
                const float eps  = {eps_widening}f;
                const float hw_p = hw_v + (fabsf(c_v) + hw_v) * eps;
                lo_arr[i] = c_v - hw_p;
                hi_arr[i] = c_v + hw_p;
            }}
            float* olo_base = dst_lo + s * xi_slot_stride;
            float* ohi_base = dst_hi + s * xi_slot_stride;
            WRITE_FRAG(olo_base, xi_b_stride, lo_arr);
            WRITE_FRAG(ohi_base, xi_b_stride, hi_arr);
        }}

        // Ensure writes from this layer are visible before next layer reads.
        __syncthreads();
    }}

    #undef STAGE_SLOT
    #undef RUN_MMA_2x2
    #undef WRITE_FRAG
"""


def build_tinynn_multilayer_tc_raw(
    depth: int,
    eps_widening: float,
    return_jax_ffi_flag: bool = True,
):
    """Build a fused multi-layer TinyNN kernel (A2-stage-1: identity activation).

    Args:
        depth: number of Dense layers to fuse in one launch.
        eps_widening: per-layer widening applied to interval radius.
        return_jax_ffi_flag: wrap as a JAX FFI callable.

    FFI signature:
        W_all:    (depth, D_HIDDEN, D_HIDDEN) fp16
        absW_all: (depth, D_HIDDEN, D_HIDDEN) fp16
        bias_all: (depth, D_HIDDEN) fp32
        x_real:   (NUM_REAL, batch, D_HIDDEN) fp32
        x_lo:     (NUM_INTV, batch, D_HIDDEN) fp32
        x_hi:     (NUM_INTV, batch, D_HIDDEN) fp32
        scratch_A_*, scratch_B_*: same as x_* (in/out aliased)
        out_real: (NUM_REAL, batch, D_HIDDEN) fp32
        out_lo:   (NUM_INTV, batch, D_HIDDEN) fp32
        out_hi:   (NUM_INTV, batch, D_HIDDEN) fp32
    """
    module_name = f"tinynn_ml_tc_raw_d{depth}_{uuid.uuid4().hex[:6]}"
    _module = _WarpModule(module_name)
    _module.options["enable_backward"] = False

    snippet = _make_snippet(depth, float(eps_widening))

    @wp.func_native(snippet)
    def _native(
        W_all:          wp.array3d(dtype=wp.float16),
        absW_all:       wp.array3d(dtype=wp.float16),
        bias_all:       wp.array2d(dtype=wp.float32),
        x_real:         wp.array3d(dtype=wp.float32),
        x_lo:           wp.array3d(dtype=wp.float32),
        x_hi:           wp.array3d(dtype=wp.float32),
        scratch_A_real: wp.array3d(dtype=wp.float32),
        scratch_A_lo:   wp.array3d(dtype=wp.float32),
        scratch_A_hi:   wp.array3d(dtype=wp.float32),
        scratch_B_real: wp.array3d(dtype=wp.float32),
        scratch_B_lo:   wp.array3d(dtype=wp.float32),
        scratch_B_hi:   wp.array3d(dtype=wp.float32),
        out_real:       wp.array3d(dtype=wp.float32),
        out_lo:         wp.array3d(dtype=wp.float32),
        out_hi:         wp.array3d(dtype=wp.float32),
        batch_size:     int,
        tid:            int,
    ):
        ...

    @wp.kernel(enable_backward=False, module=_module)
    def kernel(
        W_all:          wp.array3d(dtype=wp.float16),
        absW_all:       wp.array3d(dtype=wp.float16),
        bias_all:       wp.array2d(dtype=wp.float32),
        x_real:         wp.array3d(dtype=wp.float32),
        x_lo:           wp.array3d(dtype=wp.float32),
        x_hi:           wp.array3d(dtype=wp.float32),
        scratch_A_real: wp.array3d(dtype=wp.float32),
        scratch_A_lo:   wp.array3d(dtype=wp.float32),
        scratch_A_hi:   wp.array3d(dtype=wp.float32),
        scratch_B_real: wp.array3d(dtype=wp.float32),
        scratch_B_lo:   wp.array3d(dtype=wp.float32),
        scratch_B_hi:   wp.array3d(dtype=wp.float32),
        out_real:       wp.array3d(dtype=wp.float32),
        out_lo:         wp.array3d(dtype=wp.float32),
        out_hi:         wp.array3d(dtype=wp.float32),
        batch_size:     int,
    ):
        tid = wp.tid()
        _native(W_all, absW_all, bias_all,
                x_real, x_lo, x_hi,
                scratch_A_real, scratch_A_lo, scratch_A_hi,
                scratch_B_real, scratch_B_lo, scratch_B_hi,
                out_real, out_lo, out_hi,
                batch_size, tid)

    if not return_jax_ffi_flag:
        return kernel

    # JAX FFI wrapper: the scratch buffers are in-place-aliased I/O so
    # the caller passes them as inputs; outputs include them + (real, lo, hi).
    from warp.jax_experimental.ffi import jax_kernel

    return jax_kernel(
        kernel,
        launch_dims=None,  # inferred from batch_size at call site
        vmap_method='broadcast_all',
        num_outputs=9,
        in_out_argnames=[
            'scratch_A_real', 'scratch_A_lo', 'scratch_A_hi',
            'scratch_B_real', 'scratch_B_lo', 'scratch_B_hi',
            'out_real',       'out_lo',       'out_hi',
        ],
    )


def padded_launch_size(batch_size: int) -> int:
    return ((batch_size + BATCH_PER_BLOCK - 1) // BATCH_PER_BLOCK) * BLOCK_DIM
