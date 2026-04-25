"""Dedicated single-layer fp16 TC Dense kernel for in-jit dispatch.

Designed to plug into a `@jax.jit`'d pipeline alongside the existing
Warp compose kernels. Avoids the integration pitfalls hit by reusing
the multi-layer kernel at depth=1:

  * No `batch_size` int arg (inferred from input shape inside the
    PTX snippet).
  * No scratch buffer arg (single layer doesn't need inter-layer
    state).
  * `launch_dims` baked into the FFI at build time, keyed by
    (batch_size, eps_widening_bits) via lru_cache.
  * Output buffers passed in by the caller via `in_out_argnames` —
    JAX allocates them inside the jit envelope, kernel writes
    in-place.

Math is identical to ``_k_b_prime_tc_d64.py`` and the multi-layer
kernel: fp16 mma.sync.aligned.m16n8k16 with mean/half-width
formulation for interval coefficients, plus per-layer eps_widening
on the radius output.

FFI signature (all per-sample shapes; vmap collapses leading axis):
    Inputs:
        W      : (D_HIDDEN, D_HIDDEN)  fp16  [pre-cast on host]
        absW   : (D_HIDDEN, D_HIDDEN)  fp16  [pre-cast on host]
        bias   : (D_HIDDEN,)           fp32
        x_real : (NUM_REAL, batch, D_HIDDEN) fp32  [in_out aliased]
        x_lo   : (NUM_INTV, batch, D_HIDDEN) fp32  [in_out aliased]
        x_hi   : (NUM_INTV, batch, D_HIDDEN) fp32  [in_out aliased]
    Outputs (returned via in_out aliasing of x_*):
        out_real, out_lo, out_hi : same shapes as x_*

    The kernel writes into the aliased x_* buffers, returning them as
    "out_*". This is in-place: caller must pass distinct buffers if
    they need the original x_* values preserved (use `jnp.copy` if so,
    but inside a jit envelope XLA will elide unnecessary copies).
"""

import uuid

import warp as wp
from warp._src.context import Module as _WarpModule


# Layout (mirrors the multi-layer kernel)
D_HIDDEN = 32
NUM_REAL = 4
NUM_INTV = 6
BATCH_PER_WARP = 8
WARPS_PER_BLOCK = 4
BLOCK_DIM = WARPS_PER_BLOCK * 32
BATCH_PER_BLOCK = WARPS_PER_BLOCK * BATCH_PER_WARP


def padded_launch_size(batch_size: int) -> int:
    return ((batch_size + BATCH_PER_BLOCK - 1) // BATCH_PER_BLOCK) * BLOCK_DIM


def _make_snippet(eps_widening: float) -> str:
    """Single-layer body. Reads from x_*, writes back into x_* in-place."""
    return rf"""
    // Single-layer fp16 TC Dense for d_hidden={D_HIDDEN}.
    // EPS_WIDENING = {eps_widening}f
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

    __shared__ __align__(16) wp::half smem_W[{D_HIDDEN} * {D_HIDDEN}];
    __shared__ __align__(16) wp::half smem_absW[{D_HIDDEN} * {D_HIDDEN}];
    __shared__ __align__(16) float    smem_bias[{D_HIDDEN}];
    __shared__ __align__(16) wp::half smem_x[4 * {D_HIDDEN} * 8];

    const int t       = threadIdx.x;
    const int warp_id = t / 32;
    const int lane    = t % 32;
    const int batch_base = blockIdx.x * 32 + warp_id * 8;

    wp::half* z_smem = smem_x + warp_id * {D_HIDDEN} * 8;

    // Cooperative weight load (32*32 = 1024 elems / 128 threads = 8 each).
    // JAX FFI hardcodes block_dim=256; gate the loop on t<128 so the extra
    // warps don't write OOB into smem_W/smem_absW.
    if (t < 128) {{
        #pragma unroll
        for (int i = 0; i < ({D_HIDDEN} * {D_HIDDEN} / 128); i++) {{
            const int idx = i * 128 + t;
            smem_W[idx]    = W_ptr[idx];
            smem_absW[idx] = absW_ptr[idx];
        }}
    }}
    if (t < {D_HIDDEN}) smem_bias[t] = b_ptr[t];
    __syncthreads();
    // Extra warps (warp_id >= 4) must idle: their batch_base offsets and
    // z_smem pointers would alias into other warps' staging space.
    if (warp_id >= {WARPS_PER_BLOCK}) return;

    // STAGE_SLOT (d_hidden=32 → one row per lane)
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

    // RUN_MMA_2x2: 2 M-tiles × 2 K-tiles for d_hidden=32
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

    // Real coefficients: matmul against W; bias on slot 0 only.
    // Read all real slots into local fp32 arrays first (so we can write
    // results back in-place safely).
    float r_save[NUM_REAL_C * 8];  // {NUM_REAL} slots × 8 frags per slot
    #pragma unroll
    for (int s = 0; s < NUM_REAL_C; s++) {{
        const float* xsp = x_real_ptr + s * xr_slot_stride;
        STAGE_SLOT(xsp, xr_b_stride);
        float c_arr[8];
        const int ab = (s == 0) ? 1 : 0;
        RUN_MMA_2x2(c_arr, smem_W, ab);
        #pragma unroll
        for (int j = 0; j < 8; j++) r_save[s*8 + j] = c_arr[j];
    }}
    // Write all real outputs back (in-place)
    #pragma unroll
    for (int s = 0; s < NUM_REAL_C; s++) {{
        float* out_base = x_real_ptr + s * xr_slot_stride;
        float c_arr[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) c_arr[j] = r_save[s*8 + j];
        WRITE_FRAG(out_base, xr_b_stride, c_arr);
    }}

    // Interval coefficients: per-slot c-pass + hw-pass + widen + write.
    // Process slot-at-a-time and write back in-place; OK because we don't
    // touch slot s' > s data.
    #pragma unroll
    for (int s = 0; s < NUM_INTV_C; s++) {{
        const float* xlo_sp = x_lo_ptr + s * xi_slot_stride;
        const float* xhi_sp = x_hi_ptr + s * xi_slot_stride;

        // c-pass: stage (lo + hi)/2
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

        // hw-pass: stage (hi - lo)/2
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

        // Reconstruct lo/hi with widening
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

        float* olo_base = x_lo_ptr + s * xi_slot_stride;
        float* ohi_base = x_hi_ptr + s * xi_slot_stride;
        WRITE_FRAG(olo_base, xi_b_stride, lo_arr);
        WRITE_FRAG(ohi_base, xi_b_stride, hi_arr);
    }}

    #undef STAGE_SLOT
    #undef RUN_MMA_2x2
    #undef WRITE_FRAG
""".replace("NUM_REAL_C", str(NUM_REAL)).replace("NUM_INTV_C", str(NUM_INTV))


def build_tinynn_dense_single(
    batch_size: int,
    eps_widening: float,
    return_jax_ffi_flag: bool = True,
):
    """Build the single-layer fp16 TC Dense kernel with launch_dims baked.

    Cache-key the FFI on (batch_size, eps_widening) for reuse across
    multiple calls to the same shape.
    """
    module_name = f"tinynn_dense_single_b{batch_size}_{uuid.uuid4().hex[:6]}"
    _module = _WarpModule(module_name)
    _module.options["enable_backward"] = False
    _module.options["block_dim"] = BLOCK_DIM  # 128 (4 warps), matches PTX smem layout

    snippet = _make_snippet(float(eps_widening))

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
    # Use in_out aliasing only with batch_size known at FFI build time.
    # The PTX writes to the input buffer in-place (safe: per-slot reads
    # precede per-slot writes within the kernel body).
    return jax_kernel(
        kernel,
        launch_dims=(padded_launch_size(batch_size),),
        vmap_method='broadcast_all',
        num_outputs=3,
        in_out_argnames=['x_real', 'x_lo', 'x_hi'],
        output_dims={
            'x_real': (NUM_REAL, batch_size, D_HIDDEN),
            'x_lo':   (NUM_INTV, batch_size, D_HIDDEN),
            'x_hi':   (NUM_INTV, batch_size, D_HIDDEN),
        },
    )
