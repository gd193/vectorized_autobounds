"""[DEPRECATED — SINGLE-BLOCK-BATCH ONLY]

TinyNN multi-layer fused K_B' using fp16 tensor cores via Warp tile ops.

Phase A1 kept as a reference implementation. Validated the swappable-mma-
primitive architecture and the ``eps_widening`` plumbing, but has a
multi-block-batch correctness bug (see test_tinynn_multilayer.py — only
single-block cases PASS). Do NOT use in production.

Superseded by ``tinynn_multilayer_tc_raw.py``, which uses raw-PTX
mma.sync and handles multi-block batches correctly via the proven
``_k_b_prime_tc_d64.py`` launch pattern. That file also supports
multi-layer fusion and gets 3-5× speedup over cuBLAS SGEMM.

Original Phase A1 docstring follows:
---
Phase A (single layer at d_hidden=32, depth=1) of the plan to collapse
the full MLP forward into one FFI launch. The matmul primitive is
isolated as a single ``@wp.func`` so Phase B can swap it for an
Ozaki-II FP32-equivalent version without touching the surrounding
kernel, compose logic, or tests.

Inputs/outputs are all fp32 — fp16 lives only inside the matmul
primitive. ``eps_widening`` is a factory parameter controlling the
radius padding applied after each interval matmul. Phase A sets
it to ``γ_k = K·2^-11`` (the conservative FP16 accumulation bound).
Phase B sets it to FP32 ulp scale (~2^-23) or zero.

Launch pattern (matches _k_b_prime_tc_d64.py's outer structure):
- 1D launch; each block handles BLOCK_M×BLOCK_N output-tile.
- K-loop inside the block (tile-per-chunk) keeps smem bounded.
- Per-sample (d_out,) output computed per block.

Depth=1 here; A2 extends to D>1 by looping over pre-uploaded (W_i,
|W_i|, bias_i) per layer and inlining swish compose between them.
"""

import uuid
from typing import Tuple

import jax.numpy as jnp
import warp as wp
from warp._src.context import Module as _WarpModule


# ---------------------------------------------------------------------
# Swap interface: matmul primitive.
# Phase A implementation uses wp.tile_matmul with fp16 tiles.
# Phase B will replace with an Ozaki-II (BF16xN or INT8+CRT) variant.
# Signature and contract unchanged across swaps.
# ---------------------------------------------------------------------

def _build_matmul_primitive(BLOCK_M: int, BLOCK_N: int, BLOCK_K: int, NUM_K: int):
    """Emits a Warp @func that computes C = A @ B + bias via fp16 TC.

    A: (BLOCK_M, K) fp16 loaded from smem tile
    B: (K, BLOCK_N) fp16 loaded from smem tile
    Returns a (BLOCK_M, BLOCK_N) fp32 tile (accumulator precision).

    The caller handles: K-loop over chunks, widening, bias addition.
    """
    # Kept here as a closure for parametric block sizes; the factory
    # re-materializes the matmul func per (BLOCK_M, BLOCK_N, BLOCK_K).

    @wp.func
    def _matmul_k_chunk(
        w_tile: wp.tile(dtype=wp.float16, shape=(BLOCK_M, BLOCK_K)),
        x_tile: wp.tile(dtype=wp.float16, shape=(BLOCK_K, BLOCK_N)),
    ):
        # Phase A: single fp16 tile_matmul.
        # The output tile has fp32 accumulator precision per mathdx/cuBLASDx.
        return wp.tile_matmul(w_tile, x_tile)

    return _matmul_k_chunk


# ---------------------------------------------------------------------
# Public factory.
# ---------------------------------------------------------------------

def build_tinynn_single_layer_fp16(
    d_hidden: int,
    d_out: int,
    num_real: int,
    num_intv: int,
    batch_size: int,
    eps_widening: float,
    block_m: int | None = None,
    block_n: int = 32,
    block_k: int | None = None,
    return_jax_ffi_flag: bool = True,
):
    """Build a single-layer K_B' kernel using fp16 TC.

    Args:
        d_hidden: input feature dim (K of the matmul).
        d_out: output feature dim (M of the matmul).
        num_real: number of real coefficients in the input enclosure.
        num_intv: number of interval coefficients.
        batch_size: vmap batch size (N of the matmul). Must be divisible
            by ``block_n``.
        eps_widening: per-layer widening factor applied to interval
            radius — ``radius_padded = radius + (|mean| + radius) *
            eps_widening``. For Phase A, pass
            ``d_hidden * 2**-11`` (the γ_k FP16 accumulation bound).
            For Phase B (Ozaki), pass ~2**-23 or 0.
        block_m: tile row count. Default d_out. Must divide d_out.
        block_n: tile col (batch) count. Default 32.
        block_k: K-chunk size. Default d_hidden (single K-loop iter).
        return_jax_ffi_flag: wrap as JAX FFI callable.

    FFI signature (per-sample):
        Inputs:
            x_real   : (num_real, d_hidden) fp32
            x_lo     : (num_intv, d_hidden) fp32
            x_hi     : (num_intv, d_hidden) fp32
            W_fp16   : (d_out, d_hidden) fp16       [pre-cast]
            absW_fp16: (d_out, d_hidden) fp16       [pre-cast]
            bias     : (d_out,) fp32
        Outputs:
            out_real : (num_real, d_out) fp32
            out_lo   : (num_intv, d_out) fp32
            out_hi   : (num_intv, d_out) fp32
    """
    if block_m is None:
        block_m = d_out
    if block_k is None:
        block_k = d_hidden

    assert d_out % block_m == 0, f"d_out={d_out} not divisible by block_m={block_m}"
    assert batch_size % block_n == 0, f"batch={batch_size} not divisible by block_n={block_n}"
    assert d_hidden % block_k == 0, f"d_hidden={d_hidden} not divisible by block_k={block_k}"

    BLOCK_M = int(block_m)
    BLOCK_N = int(block_n)
    BLOCK_K = int(block_k)
    D_HID = int(d_hidden)
    D_OUT = int(d_out)
    N_REAL = int(num_real)
    N_INTV = int(num_intv)
    BATCH = int(batch_size)
    NUM_K_CHUNKS = D_HID // BLOCK_K
    NUM_M_CHUNKS = D_OUT // BLOCK_M
    NUM_B_CHUNKS = BATCH // BLOCK_N
    EPS = float(eps_widening)

    # Create a uniquely-named module with the right block_dim set BEFORE
    # the kernel body is parsed. Setting module.options after @wp.kernel
    # is too late; codegen reads block_dim at parse time.
    _tinynn_module = _WarpModule(
        f"tinynn_fp16_d{D_HID}_o{D_OUT}_b{BLOCK_N}_{uuid.uuid4().hex[:6]}"
    )
    _tinynn_module.options["block_dim"] = BLOCK_N
    _tinynn_module.options["enable_backward"] = False
    # Prevent Python-loop unrolling so tile temporaries reuse smem
    # across slot iterations. Without this, Warp unrolls range() loops
    # over small constants and allocates distinct smem per iteration,
    # blowing past the 100 KB default cap.
    _tinynn_module.options["max_unroll"] = 1

    # Helper @wp.func: elementwise mean/halfwidth (for interval input)
    @wp.func(module=_tinynn_module)
    def _mean_fn(lo: wp.float32, hi: wp.float32) -> wp.float32:
        return wp.float32(0.5) * (lo + hi)

    @wp.func(module=_tinynn_module)
    def _halfwidth_fn(lo: wp.float32, hi: wp.float32) -> wp.float32:
        return wp.float32(0.5) * (hi - lo)

    # ---------------------------------------------------------------------
    # Kernel body.
    # ---------------------------------------------------------------------
    @wp.kernel(enable_backward=False, module=_tinynn_module)
    def kernel(
        W_fp16:    wp.array2d(dtype=wp.float16),   # (d_out, d_hidden)
        absW_fp16: wp.array2d(dtype=wp.float16),   # (d_out, d_hidden)
        bias:      wp.array1d(dtype=wp.float32),   # (d_out,)
        x_real:    wp.array3d(dtype=wp.float32),   # (num_real, batch, d_hidden)
        x_lo:      wp.array3d(dtype=wp.float32),   # (num_intv, batch, d_hidden)
        x_hi:      wp.array3d(dtype=wp.float32),   # (num_intv, batch, d_hidden)
        out_real:  wp.array3d(dtype=wp.float32),   # (num_real, batch, d_out)
        out_lo:    wp.array3d(dtype=wp.float32),   # (num_intv, batch, d_out)
        out_hi:    wp.array3d(dtype=wp.float32),   # (num_intv, batch, d_out)
    ):
        # 1D launch: each block covers one (m_chunk, b_chunk) output tile
        # for one "mode" (real or interval slot). We dispatch mode+slot
        # via blockIdx; here we enumerate them statically in a single
        # kernel by outer Python loops within the @wp.kernel body.

        tid = wp.tid()
        block_idx = tid / wp.static(BLOCK_N)
        m_blk = block_idx / wp.static(NUM_B_CHUNKS)
        b_blk = block_idx % wp.static(NUM_B_CHUNKS)
        m_base = m_blk * wp.static(BLOCK_M)
        b_base = b_blk * wp.static(BLOCK_N)
        lane = tid % wp.static(BLOCK_N)

        # -------- Load W tile(s) once per block --------
        # For single-layer with block_k = d_hidden there's only one K-chunk.
        # Still using a K-loop for generality / future multi-chunk case.

        # ---- Real coefficients ----
        for s_real in range(N_REAL):
            # Accumulate into fp32 tile via tile_matmul's out= form.
            acc_real = wp.tile_zeros(
                shape=(wp.static(BLOCK_M), wp.static(BLOCK_N)),
                dtype=wp.float32,
            )
            for k_chunk in range(wp.static(NUM_K_CHUNKS)):
                k_base = k_chunk * wp.static(BLOCK_K)
                w_tile = wp.tile_load(
                    W_fp16,
                    shape=(wp.static(BLOCK_M), wp.static(BLOCK_K)),
                    offset=(m_base, k_base),
                )
                x_tile_fp32 = wp.tile_load(
                    x_real[s_real],
                    shape=(wp.static(BLOCK_N), wp.static(BLOCK_K)),
                    offset=(b_base, k_base),
                )
                x_tile_tp = wp.tile_transpose(x_tile_fp32)
                x_tile_fp16 = wp.tile_astype(x_tile_tp, wp.float16)
                # Accumulating form: acc += W @ x_fp16
                wp.tile_matmul(w_tile, x_tile_fp16, acc_real)
            y_vec = wp.untile(acc_real)
            b_out_col = b_base + lane
            if wp.static(s_real == 0):
                for i in range(wp.static(BLOCK_M)):
                    out_real[s_real, b_out_col, m_base + i] = y_vec[i] + bias[m_base + i]
            else:
                for i in range(wp.static(BLOCK_M)):
                    out_real[s_real, b_out_col, m_base + i] = y_vec[i]

        # ---- Interval coefficients ----
        for s_intv in range(N_INTV):
            acc_c = wp.tile_zeros(
                shape=(wp.static(BLOCK_M), wp.static(BLOCK_N)),
                dtype=wp.float32,
            )
            acc_hw = wp.tile_zeros(
                shape=(wp.static(BLOCK_M), wp.static(BLOCK_N)),
                dtype=wp.float32,
            )
            for k_chunk in range(wp.static(NUM_K_CHUNKS)):
                k_base = k_chunk * wp.static(BLOCK_K)
                w_tile = wp.tile_load(
                    W_fp16,
                    shape=(wp.static(BLOCK_M), wp.static(BLOCK_K)),
                    offset=(m_base, k_base),
                )
                absw_tile = wp.tile_load(
                    absW_fp16,
                    shape=(wp.static(BLOCK_M), wp.static(BLOCK_K)),
                    offset=(m_base, k_base),
                )
                x_lo_tile = wp.tile_load(
                    x_lo[s_intv],
                    shape=(wp.static(BLOCK_N), wp.static(BLOCK_K)),
                    offset=(b_base, k_base),
                )
                x_hi_tile = wp.tile_load(
                    x_hi[s_intv],
                    shape=(wp.static(BLOCK_N), wp.static(BLOCK_K)),
                    offset=(b_base, k_base),
                )
                mean_tile = wp.tile_map(_mean_fn, x_lo_tile, x_hi_tile)
                hw_tile = wp.tile_map(_halfwidth_fn, x_lo_tile, x_hi_tile)
                mean_tp = wp.tile_transpose(mean_tile)
                hw_tp = wp.tile_transpose(hw_tile)
                mean_fp16 = wp.tile_astype(mean_tp, wp.float16)
                hw_fp16 = wp.tile_astype(hw_tp, wp.float16)
                wp.tile_matmul(w_tile, mean_fp16, acc_c)
                wp.tile_matmul(absw_tile, hw_fp16, acc_hw)
            c_vec = wp.untile(acc_c)
            hw_vec = wp.untile(acc_hw)
            b_out_col = b_base + lane
            for i in range(wp.static(BLOCK_M)):
                c_v = c_vec[i]
                hw_v = hw_vec[i]
                hw_padded = hw_v + (wp.abs(c_v) + hw_v) * wp.float32(wp.static(EPS))
                out_lo[s_intv, b_out_col, m_base + i] = c_v - hw_padded
                out_hi[s_intv, b_out_col, m_base + i] = c_v + hw_padded


    if not return_jax_ffi_flag:
        return kernel

    from warp.jax_experimental.ffi import jax_kernel

    return jax_kernel(
        kernel,
        launch_dims=(NUM_M_CHUNKS * NUM_B_CHUNKS * BLOCK_N,),
        vmap_method='broadcast_all',
        num_outputs=3,
        output_dims={
            'out_real': (N_REAL, BATCH, D_OUT),
            'out_lo':   (N_INTV, BATCH, D_OUT),
            'out_hi':   (N_INTV, BATCH, D_OUT),
        },
    )
