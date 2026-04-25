"""Dedicated single-layer Dense kernel for in-jit dispatch.

Designed to plug into a `@jax.jit`'d pipeline alongside the existing
Warp compose kernels. Avoids the integration pitfalls hit by reusing
the multi-layer kernel at depth=1:

  * No `batch_size` int arg (inferred from input shape inside the
    PTX snippet).
  * No scratch buffer arg (single layer doesn't need inter-layer
    state).
  * `launch_dims` baked into the FFI at build time, keyed by
    (batch_size, eps_widening, matmul_kind) via lru_cache.
  * Output buffers passed in by the caller via `in_out_argnames` —
    JAX allocates them inside the jit envelope, kernel writes
    in-place.

The matmul primitive is pluggable via ``matmul_kind`` (Phase A:
``"fp16_tc"`` only; Phase B will add ``"bf16x9_ozaki"``). The kernel
shell, per-slot loop, real vs interval pass, and eps_widening logic
are kind-agnostic — only the smem layout, weight load, and
``RUN_MMA_2x2`` macro change. See ``_mma_primitives.py``.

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

from jnp_bounds.warp_kernels.fused_neural_field_tc._mma_primitives import (
    render_smem_decls, render_weight_load, render_mma_macros, MMA_KINDS,
)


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


# Plain-text template; placeholders substituted via .replace() so that
# the C/C++ braces in the rendered MMA macros don't collide with the
# Python f-string / .format() escape syntax.
_SNIPPET_TEMPLATE = r"""
    // Single-layer Dense (matmul_kind=__KIND__) for d_hidden=__D_HIDDEN__.
    // EPS_WIDENING = __EPS_WIDENING__f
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
__SMEM_DECLS__
    const int t       = threadIdx.x;
    const int warp_id = t / 32;
    const int lane    = t % 32;
    const int batch_base = blockIdx.x * 32 + warp_id * 8;

    wp::half* z_smem = smem_x + warp_id * __D_HIDDEN__ * 8;
__WEIGHT_LOAD__
    // Extra warps (warp_id >= __WARPS_PER_BLOCK__) must idle: their
    // batch_base offsets and z_smem pointers would alias into other
    // warps' staging space.
    if (warp_id >= __WARPS_PER_BLOCK__) return;
__MMA_MACROS__
    // Real coefficients: matmul against W; bias on slot 0 only.
    // Read all real slots into local fp32 arrays first (so we can write
    // results back in-place safely).
    float r_save[__NUM_REAL__ * 8];
    #pragma unroll
    for (int s = 0; s < __NUM_REAL__; s++) {
        const float* xsp = x_real_ptr + s * xr_slot_stride;
        STAGE_SLOT(xsp, xr_b_stride);
        float c_arr[8];
        const int ab = (s == 0) ? 1 : 0;
        RUN_MMA_2x2(c_arr, smem_W, ab);
        #pragma unroll
        for (int j = 0; j < 8; j++) r_save[s*8 + j] = c_arr[j];
    }
    // Write all real outputs back (in-place)
    #pragma unroll
    for (int s = 0; s < __NUM_REAL__; s++) {
        float* out_base = x_real_ptr + s * xr_slot_stride;
        float c_arr[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) c_arr[j] = r_save[s*8 + j];
        WRITE_FRAG(out_base, xr_b_stride, c_arr);
    }

    // Interval coefficients: per-slot c-pass + hw-pass + widen + write.
    // Process slot-at-a-time and write back in-place; OK because we don't
    // touch slot s' > s data.
    #pragma unroll
    for (int s = 0; s < __NUM_INTV__; s++) {
        const float* xlo_sp = x_lo_ptr + s * xi_slot_stride;
        const float* xhi_sp = x_hi_ptr + s * xi_slot_stride;

        // c-pass: stage (lo + hi)/2
        {
            const int row = lane;
            for (int col = 0; col < 8; col++) {
                const int b_idx = batch_base + col;
                float lo_v = 0.0f, hi_v = 0.0f;
                if (b_idx < batch_size) {
                    lo_v = xlo_sp[b_idx * xi_b_stride + row];
                    hi_v = xhi_sp[b_idx * xi_b_stride + row];
                }
                z_smem[row * 8 + col] = wp::half((lo_v + hi_v) * 0.5f);
            }
            __syncwarp();
        }
        float c_arr[8];
        RUN_MMA_2x2(c_arr, smem_W, 0);

        // hw-pass: stage (hi - lo)/2
        {
            const int row = lane;
            for (int col = 0; col < 8; col++) {
                const int b_idx = batch_base + col;
                float lo_v = 0.0f, hi_v = 0.0f;
                if (b_idx < batch_size) {
                    lo_v = xlo_sp[b_idx * xi_b_stride + row];
                    hi_v = xhi_sp[b_idx * xi_b_stride + row];
                }
                z_smem[row * 8 + col] = wp::half((hi_v - lo_v) * 0.5f);
            }
            __syncwarp();
        }
        float hw_arr[8];
        RUN_MMA_2x2(hw_arr, smem_absW, 0);

        // Reconstruct lo/hi with widening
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

        float* olo_base = x_lo_ptr + s * xi_slot_stride;
        float* ohi_base = x_hi_ptr + s * xi_slot_stride;
        WRITE_FRAG(olo_base, xi_b_stride, lo_arr);
        WRITE_FRAG(ohi_base, xi_b_stride, hi_arr);
    }

    #undef STAGE_SLOT
    #undef RUN_MMA_2x2
    #undef WRITE_FRAG
"""


def _make_snippet(eps_widening: float, matmul_kind: str) -> str:
    if matmul_kind not in MMA_KINDS:
        raise ValueError(
            f"matmul_kind={matmul_kind!r} not in {MMA_KINDS}"
        )
    smem_decls = render_smem_decls(matmul_kind, D_HIDDEN, WARPS_PER_BLOCK)
    weight_load = render_weight_load(matmul_kind, D_HIDDEN, BLOCK_DIM)
    mma_macros = render_mma_macros(matmul_kind, D_HIDDEN)
    return (
        _SNIPPET_TEMPLATE
        .replace("__SMEM_DECLS__", smem_decls)
        .replace("__WEIGHT_LOAD__", weight_load)
        .replace("__MMA_MACROS__", mma_macros)
        .replace("__D_HIDDEN__", str(D_HIDDEN))
        .replace("__WARPS_PER_BLOCK__", str(WARPS_PER_BLOCK))
        .replace("__NUM_REAL__", str(NUM_REAL))
        .replace("__NUM_INTV__", str(NUM_INTV))
        .replace("__EPS_WIDENING__", repr(float(eps_widening)))
        .replace("__KIND__", matmul_kind)
    )


def build_tinynn_dense_single(
    batch_size: int,
    eps_widening: float,
    return_jax_ffi_flag: bool = True,
    matmul_kind: str = "fp16_tc",
):
    """Build the single-layer Dense kernel with launch_dims baked.

    Cache-key the FFI on (batch_size, eps_widening, matmul_kind) for
    reuse across multiple calls to the same shape.
    """
    module_name = (
        f"tinynn_dense_single_b{batch_size}_{matmul_kind}_"
        f"{uuid.uuid4().hex[:6]}"
    )
    _module = _WarpModule(module_name)
    _module.options["enable_backward"] = False
    _module.options["block_dim"] = BLOCK_DIM  # 128 (4 warps), matches PTX smem layout

    snippet = _make_snippet(float(eps_widening), matmul_kind)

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
