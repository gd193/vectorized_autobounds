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
    required_smem_bytes,
)


# Blackwell sm_120 per-block static smem limit. Higher than this needs
# dynamic smem (extern __shared__ + cudaFuncSetAttribute). Out of scope
# in the current PTX kernel — fail loud at build time so callers get a
# clear "use a different kind/width" message instead of an opaque PTX
# load error.
_STATIC_SMEM_LIMIT_BYTES = 100 * 1024  # 100 KB; matches sm_120 default


# Layout
# D_HIDDEN: default for callers that don't pass d_hidden explicitly. The
# kernel itself is parameterized — supports d_hidden ∈ {32, 64, 128}, all
# multiples of 16 (the m16n8k16 mma tile size). Larger widths exceed
# Blackwell's 228 KB smem budget for bf16x9 and belong to cuBLAS.
D_HIDDEN = 32
SUPPORTED_D_HIDDEN = (32, 64, 128)
NUM_REAL = 4
NUM_INTV = 6
BATCH_PER_WARP = 8
WARPS_PER_BLOCK = 4
BLOCK_DIM = WARPS_PER_BLOCK * 32  # 128 — number of WORKING threads per block
BATCH_PER_BLOCK = WARPS_PER_BLOCK * BATCH_PER_WARP

# JAX FFI launches with hardcoded block_dim=256 (warp/_src/jax_experimental/
# ffi.py:451) regardless of module.options["block_dim"]. Sizing the launch
# dim with this value is critical: padded_launch_size / FFI_BLOCK_DIM must
# equal the number of blocks the kernel needs to cover all batches.
# Using BLOCK_DIM=128 here would cause CUDA to spawn HALF the needed
# blocks at multi-block batch sizes, silently leaving the upper batches
# unwritten (in_out aliasing → those batches retain stale values).
FFI_BLOCK_DIM = 256


def padded_launch_size(batch_size: int) -> int:
    num_blocks = (batch_size + BATCH_PER_BLOCK - 1) // BATCH_PER_BLOCK
    return num_blocks * FFI_BLOCK_DIM


# Plain-text template; placeholders substituted via .replace() so that
# the C/C++ braces in the rendered MMA macros don't collide with the
# Python f-string / .format() escape syntax.
_SNIPPET_TEMPLATE = r"""
    // Single-layer Dense (matmul_kind=__KIND__) for d_hidden=__D_HIDDEN__.
    // EPS_WIDENING = __EPS_WIDENING__f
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
__WEIGHT_LOAD__
    // Extra warps (warp_id >= __WARPS_PER_BLOCK__) must idle: their
    // batch_base offsets and z_smem pointers would alias into other
    // warps' staging space.
    if (warp_id >= __WARPS_PER_BLOCK__) return;
__MMA_MACROS__
    // FRAGS_PER_SLOT = M_TILES * 4 = d_hidden / 4. Per-lane fp32 outputs
    // per slot (8 at d_hidden=32, 16 at 64, 32 at 128).
    // Real coefficients: matmul against W; bias on slot 0 only.
    // Slot-by-slot in-place: per-slot read precedes per-slot write within
    // the same iteration, and slot s+1's read is independent of slot s's
    // write (different memory region). Same pattern the interval pass
    // uses below — no buffering needed.
    #pragma unroll
    for (int s = 0; s < __NUM_REAL__; s++) {
        const float* xsp = x_real_ptr + s * xr_slot_stride;
        STAGE_SLOT(xsp, xr_b_stride);
        float c_arr[__FRAGS_PER_SLOT__];
        const int ab = (s == 0) ? 1 : 0;
        __REAL_MMA_CALL__;
        float* out_base = x_real_ptr + s * xr_slot_stride;
        WRITE_FRAG(out_base, xr_b_stride, c_arr);
    }

    // Interval coefficients: per-slot c-pass + hw-pass + widen + write.
    // Process slot-at-a-time and write back in-place; OK because we don't
    // touch slot s' > s data. STAGE_INTERVAL is kind-specific (handles
    // either fp16 or bf16x3 staging).
    #pragma unroll
    for (int s = 0; s < __NUM_INTV__; s++) {
        const float* xlo_sp = x_lo_ptr + s * xi_slot_stride;
        const float* xhi_sp = x_hi_ptr + s * xi_slot_stride;

        STAGE_INTERVAL(xlo_sp, xhi_sp, xi_b_stride, +1);
        float c_arr[__FRAGS_PER_SLOT__];
        __C_MMA_CALL__;

        STAGE_INTERVAL(xlo_sp, xhi_sp, xi_b_stride, -1);
        float hw_arr[__FRAGS_PER_SLOT__];
        __HW_MMA_CALL__;

        // Reconstruct lo/hi with widening
        float lo_arr[__FRAGS_PER_SLOT__];
        float hi_arr[__FRAGS_PER_SLOT__];
        #pragma unroll
        for (int i = 0; i < __FRAGS_PER_SLOT__; i++) {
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
    #undef STAGE_INTERVAL
    #undef RUN_MMA_2x2
    #undef WRITE_FRAG
"""


def _make_snippet(
    eps_widening: float, matmul_kind: str, d_hidden: int,
    absW_in_smem: bool = True, W_in_smem: bool = True,
) -> str:
    if matmul_kind not in MMA_KINDS:
        raise ValueError(
            f"matmul_kind={matmul_kind!r} not in {MMA_KINDS}"
        )
    if d_hidden not in SUPPORTED_D_HIDDEN:
        raise ValueError(
            f"d_hidden={d_hidden} not in supported set {SUPPORTED_D_HIDDEN}"
        )
    if (not absW_in_smem or not W_in_smem) and matmul_kind != "bf16x9_ozaki":
        raise ValueError(
            f"{{absW,W}}_in_smem=False is only supported for bf16x9_ozaki "
            f"(got matmul_kind={matmul_kind!r}); fp16_tc smem footprint "
            f"is small enough that the trade-off doesn't apply."
        )
    smem_decls = render_smem_decls(
        matmul_kind, d_hidden, WARPS_PER_BLOCK, absW_in_smem, W_in_smem,
    )
    weight_load = render_weight_load(
        matmul_kind, d_hidden, BLOCK_DIM, absW_in_smem, W_in_smem,
    )
    mma_macros = render_mma_macros(
        matmul_kind, d_hidden, absW_in_smem, W_in_smem,
    )
    # Real and c (interval-mean) passes both use W. hw pass uses |W|.
    if W_in_smem:
        real_call = "RUN_MMA_2x2(c_arr, smem_W, ab)"
        c_call = "RUN_MMA_2x2(c_arr, smem_W, 0)"
    else:
        real_call = "RUN_MMA_2x2_GLOBAL(c_arr, W_data, W_th, W_tm, W_tl, ab)"
        c_call = "RUN_MMA_2x2_GLOBAL(c_arr, W_data, W_th, W_tm, W_tl, 0)"
    if absW_in_smem:
        hw_call = "RUN_MMA_2x2(hw_arr, smem_absW, 0)"
    else:
        hw_call = "RUN_MMA_2x2_GLOBAL(hw_arr, absW_data, absW_th, absW_tm, absW_tl, 0)"
    return (
        _SNIPPET_TEMPLATE
        .replace("__SMEM_DECLS__", smem_decls)
        .replace("__WEIGHT_LOAD__", weight_load)
        .replace("__MMA_MACROS__", mma_macros)
        .replace("__REAL_MMA_CALL__", real_call)
        .replace("__C_MMA_CALL__", c_call)
        .replace("__HW_MMA_CALL__", hw_call)
        .replace("__D_HIDDEN__", str(d_hidden))
        .replace("__FRAGS_PER_SLOT__", str(d_hidden // 4))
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
    matmul_kind: str = "bf16x9_ozaki",
    d_hidden: int = D_HIDDEN,
    absW_in_smem: bool = True,
    W_in_smem: bool = True,
):
    """Build the single-layer Dense kernel with launch_dims baked.

    Cache-key the FFI on (batch_size, eps_widening, matmul_kind, d_hidden,
    absW_in_smem, W_in_smem) for reuse across multiple calls to the
    same shape.

    `absW_in_smem=False` and/or `W_in_smem=False` (bf16x9 only): drop the
    corresponding 3 bf16-split arrays from smem and fetch from global per
    mma iter. L1 absorbs the global reads. Trade ~96 KB smem each at
    d_hidden=128 for ~5-15% kernel cost. Both False is the d_hidden=128
    unblock path: static smem drops from 222 KB → ~40 KB.
    """
    if d_hidden not in SUPPORTED_D_HIDDEN:
        raise ValueError(
            f"d_hidden={d_hidden} not in supported set {SUPPORTED_D_HIDDEN}"
        )
    needed = required_smem_bytes(
        matmul_kind, d_hidden, WARPS_PER_BLOCK, absW_in_smem, W_in_smem,
    )
    if needed > _STATIC_SMEM_LIMIT_BYTES:
        hints = []
        if matmul_kind == "bf16x9_ozaki" and absW_in_smem:
            hints.append("absW_in_smem=False")
        if matmul_kind == "bf16x9_ozaki" and W_in_smem:
            hints.append("W_in_smem=False")
        hint = ""
        if hints:
            hint = (
                f" Try {' AND '.join(hints)} to fetch from L1-cached global "
                f"instead (saves ~3·d_hidden² bytes per dropped array)."
            )
        raise ValueError(
            f"matmul_kind={matmul_kind!r} at d_hidden={d_hidden} "
            f"(absW_in_smem={absW_in_smem}, W_in_smem={W_in_smem}) needs "
            f"{needed} bytes of static smem, exceeds Blackwell's "
            f"{_STATIC_SMEM_LIMIT_BYTES} B per-block limit.{hint}"
        )
    absw_tag = "smemA" if absW_in_smem else "globA"
    w_tag = "smemW" if W_in_smem else "globW"
    module_name = (
        f"tinynn_dense_single_b{batch_size}_d{d_hidden}_{matmul_kind}_"
        f"{w_tag}_{absw_tag}_{uuid.uuid4().hex[:6]}"
    )
    _module = _WarpModule(module_name)
    _module.options["enable_backward"] = False
    _module.options["block_dim"] = BLOCK_DIM  # 128 (4 warps), matches PTX smem layout

    snippet = _make_snippet(
        float(eps_widening), matmul_kind, d_hidden, absW_in_smem, W_in_smem,
    )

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

    # __launch_bounds__(maxThreadsPerBlock=256, minBlocksPerMultiprocessor=2)
    # caps regs/thread so 2 blocks fit per SM. Profiling showed bf16x9
    # paths were memory-bound (76-82% mem throughput, 14% compute) with
    # achieved occupancy = 8.4% (1 block × 4 working warps per SM) due to
    # register pressure (255 regs/thread, the hard cap at d=128). Forcing
    # 2 blocks/SM doubles occupancy and gives 5-12% wall-clock at d=64/128.
    #
    # NOT applied to fp16_tc: that path was less memory-bound (61% mem),
    # so the register-cap-induced spills cost more than the occupancy
    # gain — empirically a 32% regression at d=64 fp16 with launch_bounds.
    # bf16x9: always benefits from launch_bounds (memory-bound, register-pressured).
    # fp16_tc d_hidden ≤ 32: 137 regs natural, fits 2 blocks/SM cap cleanly,
    #   memory-bound at 76% — gets the occupancy win.
    # fp16_tc d_hidden ≥ 64: 192 regs natural, register cap forces spills
    #   that cost more than the occupancy gain (empirical 32% regression).
    use_lb = (matmul_kind == "bf16x9_ozaki") or \
             (matmul_kind == "fp16_tc" and d_hidden <= 32)
    if use_lb:
        kernel_decorator = wp.kernel(
            enable_backward=False, module=_module, launch_bounds=(256, 2),
        )
    else:
        kernel_decorator = wp.kernel(enable_backward=False, module=_module)

    @kernel_decorator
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
            'x_real': (NUM_REAL, batch_size, d_hidden),
            'x_lo':   (NUM_INTV, batch_size, d_hidden),
            'x_hi':   (NUM_INTV, batch_size, d_hidden),
        },
    )
