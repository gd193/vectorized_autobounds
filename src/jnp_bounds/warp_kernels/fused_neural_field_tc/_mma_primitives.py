"""Matmul primitives for the fused TinyNN Dense kernel.

A primitive is a set of inline macros + smem declarations + weight-load
sequence consumed by ``tinynn_dense_single.py``. Each primitive exposes
the SAME macro signatures so the surrounding kernel body (per-slot
loop, real vs interval pass, eps_widening) stays identical:

    STAGE_SLOT(xsp, b_str)            // stage one (8,d_hidden) input tile
    RUN_MMA_2x2(c_out, w_kind, ab)    // matmul z·W (or z·|W|) → 8 fp32 frags
    WRITE_FRAG(out_base, b_str, c)    // write 8 frags back to global

`w_kind` is "W" or "absW" — the macro selects the right smem source.

Two kinds today:
  * "fp16_tc"     — fp16 tensor-core mma.sync, single launch per slot.
                    Bounds widened by eps_widening = γ_k = d_hidden·2^-bits.
  * "bf16x9_ozaki"— bf16 mantissa-split (3 bf16 components per operand,
                    9 mma.sync calls per slot). Residual error ~2^-24 so
                    eps_widening ≈ 2^-23 yields FP32-ulp accurate bounds.
                    [Phase B — to be added.]

The ``host_prep_weights(kind, W_fp32)`` helper returns the per-kind
weight tensors the FFI expects. The pipeline_jit module calls it once
per layer at weight prep time.
"""
from __future__ import annotations

import numpy as np

MMA_KINDS = ("fp16_tc", "bf16x9_ozaki")

# bf16x9 Ozaki splits each fp32 value into 3 bf16 components scaled by
# 2^-8 between them. Reconstruction:  v ≈ v_hi + v_mid·SCALE + v_lo·SCALE^2
# where SCALE = 2^-_BF16X9_SCALE_LOG2.  8 fits the bf16 mantissa-gap exactly
# (bf16 has 7 bits of mantissa; 8 covers the gap with 1 bit of overlap for
# round-off slack).
_BF16X9_SCALE_LOG2 = 8


def default_eps_widening(kind: str, d_hidden: int) -> float:
    """Per-layer widening that yields valid bounds at depth ≥ 9."""
    if kind == "fp16_tc":
        # γ_k = d_hidden · 2^-eps_widening_bits. Default bits=5 → 32·2^-5 = 1.0.
        # That's k=1 in the original notation; valid at D=9 in practice.
        return float(d_hidden * 2 ** -5)
    if kind == "bf16x9_ozaki":
        # Residual after 3 bf16 splits is ~2^-24 per matmul.  Note
        # eps_widening only widens INTERVAL coefficients in this kernel,
        # NOT the real-coefficient bf16x9 ulp error, which compounds
        # through the inter-layer Taylor compose (~D-many polynomial
        # multiplications).  Empirically the compounded real-coefficient
        # error reaches ~1e-4 at D=3 worst case.  Inflating eps to
        # 2^-12 ≈ 2.4e-4 absorbs that into the radius bound while still
        # being ~600× tighter than fp16+γ=1.0.
        return 2.0 ** -12
    raise ValueError(f"unknown matmul kind {kind!r}")


def required_smem_bytes(
    kind: str, d_hidden: int, warps_per_block: int,
    absW_in_smem: bool = True, W_in_smem: bool = True,
) -> int:
    """Compile-time sanity check; Blackwell's static smem cap is ~100 KB.

    `absW_in_smem=False` and/or `W_in_smem=False` (bf16x9 only) drop the
    3-split arrays from smem and stage 16×16 tiles from global per mma
    iter into per-warp scratch. Each saves 3·d_hidden² ≈ 96 KB at
    d_hidden=128. Both False is the d_hidden=128 unblock path.
    """
    if kind == "fp16_tc":
        smem_W = d_hidden * d_hidden * 2          # fp16 W
        smem_absW = d_hidden * d_hidden * 2       # fp16 |W|
        smem_bias = d_hidden * 4                  # fp32 bias
        smem_x = warps_per_block * d_hidden * 8 * 2  # fp16 staging
        return smem_W + smem_absW + smem_bias + smem_x
    if kind == "bf16x9_ozaki":
        if W_in_smem:
            W_cost = 3 * d_hidden * d_hidden * 2          # 3 bf16 splits of W
        else:
            W_cost = warps_per_block * 3 * 16 * 16 * 2    # per-warp tile scratch
        if absW_in_smem:
            absW_cost = 3 * d_hidden * d_hidden * 2       # 3 bf16 splits of |W|
        else:
            absW_cost = warps_per_block * 3 * 16 * 16 * 2  # per-warp tile scratch
        smem_bias = d_hidden * 4                            # fp32 bias
        smem_x = 3 * warps_per_block * d_hidden * 8 * 2     # 3 bf16 staging buffers
        return W_cost + absW_cost + smem_bias + smem_x
    raise ValueError(f"unknown matmul kind {kind!r}")


# ─── Host-side weight prep ──────────────────────────────────────────

def host_prep_weights(kind: str, W_fp32: np.ndarray) -> dict:
    """Pre-cast W and |W| to the per-kind storage format.

    Returns a dict with keys the FFI builder uses to reference smem
    sources (e.g. {"W": ..., "absW": ...} for fp16_tc).
    """
    if kind == "fp16_tc":
        W_f16 = W_fp32.astype(np.float16)
        absW_f16 = np.abs(W_fp32).astype(np.float16)
        return {"W": W_f16, "absW": absW_f16}
    if kind == "bf16x9_ozaki":
        # Split W and |W| each into 3 bf16 components, packed contiguously
        # as a 2-D (3*d_hidden, d_hidden) fp16-typed array. The FFI signature
        # stays wp.array2d(dtype=fp16); the kernel reads W.data as a flat
        # pointer and indexes by slab offset (= d_hidden^2). Reinterpreted
        # as fp16 storage but contains raw bf16 bits.
        W_pack = _split_bf16x3(W_fp32).reshape(3 * W_fp32.shape[0], W_fp32.shape[1])
        aW_pack = _split_bf16x3(np.abs(W_fp32)).reshape(3 * W_fp32.shape[0], W_fp32.shape[1])
        return {"W": W_pack, "absW": aW_pack}
    raise ValueError(f"unknown matmul kind {kind!r}")


def host_prep_weights_jax(kind: str, W_fp32):
    """JAX-traceable equivalent of ``host_prep_weights``.

    Operates on jnp arrays so the prep can sit inside a ``jax.jit``
    envelope alongside the rest of the TinyNN forward — runtime params
    can be lifted to bound_fn arguments without paying a host-side
    bit-twiddling cost per call.

    Bit-for-bit identical to the numpy path (same RTZ bf16 truncation
    via uint32 bitcast).
    """
    import jax
    import jax.numpy as jnp
    if kind == "fp16_tc":
        W_f32 = W_fp32.astype(jnp.float32)
        return {"W": W_f32.astype(jnp.float16),
                "absW": jnp.abs(W_f32).astype(jnp.float16)}
    if kind == "bf16x9_ozaki":
        W_pack = _split_bf16x3_jax(W_fp32).reshape(
            3 * W_fp32.shape[0], W_fp32.shape[1])
        aW_pack = _split_bf16x3_jax(jnp.abs(W_fp32)).reshape(
            3 * W_fp32.shape[0], W_fp32.shape[1])
        return {"W": W_pack, "absW": aW_pack}
    raise ValueError(f"unknown matmul kind {kind!r}")


def _split_bf16x3_jax(v_fp32):
    """JAX-traceable equivalent of ``_split_bf16x3``.

    Returns shape ``(3, *v.shape)``, dtype ``jnp.float16`` storage but
    containing raw bf16 bit patterns. Truncation is round-toward-zero
    (matches the host numpy path)."""
    import jax
    import jax.numpy as jnp
    v32 = v_fp32.astype(jnp.float32)
    scale_up = jnp.float32(2 ** _BF16X9_SCALE_LOG2)

    def _bf16_trunc(x32):
        bits = jax.lax.bitcast_convert_type(x32, jnp.uint32)
        return (bits >> 16).astype(jnp.uint16)

    def _bf16_to_fp32(b16):
        bits = b16.astype(jnp.uint32) << jnp.uint32(16)
        return jax.lax.bitcast_convert_type(bits, jnp.float32)

    hi = _bf16_trunc(v32)
    r1 = (v32 - _bf16_to_fp32(hi)) * scale_up
    mid = _bf16_trunc(r1)
    r2 = (r1 - _bf16_to_fp32(mid)) * scale_up
    lo = _bf16_trunc(r2)

    pack = jnp.stack([hi, mid, lo], axis=0)
    return jax.lax.bitcast_convert_type(pack, jnp.float16)


def _split_bf16x3(v_fp32: np.ndarray) -> np.ndarray:
    """Split fp32 array into 3 stacked bf16 components.

    Returns shape (3, *v.shape), dtype np.float16 storage but containing
    raw bf16 bit patterns. Reconstruction:
        v ≈ bf16(splits[0]) + bf16(splits[1])*2^-S + bf16(splits[2])*2^-2S
    where S = _BF16X9_SCALE_LOG2 = 8.
    """
    v32 = np.ascontiguousarray(v_fp32, dtype=np.float32)
    scale_up = np.float32(2 ** _BF16X9_SCALE_LOG2)

    def _bf16_trunc(x32: np.ndarray) -> np.ndarray:
        # Round-to-nearest-even bf16 cast: add (0x8000) to the low half
        # then truncate.  For NaN preservation we'd need extra masking
        # but our inputs are finite weights so a straight RTNE works.
        bits = x32.view(np.uint32)
        # Round-to-nearest-even by adding rounding bias = (low 16 bits >> 1) | (low 16 bits & 1)
        # For simplicity, use truncation here (matches nvidia bf16 round-to-zero default).
        # Empirically this gives slightly looser bounds but stays within widening.
        return (bits >> 16).astype(np.uint16)

    def _bf16_to_fp32(b16: np.ndarray) -> np.ndarray:
        return (b16.astype(np.uint32) << 16).view(np.float32)

    hi = _bf16_trunc(v32)
    r1 = (v32 - _bf16_to_fp32(hi)) * scale_up
    mid = _bf16_trunc(r1)
    r2 = (r1 - _bf16_to_fp32(mid)) * scale_up
    lo = _bf16_trunc(r2)

    pack = np.stack([hi, mid, lo], axis=0)  # (3, *v.shape) uint16
    # Reinterpret as fp16 storage so the FFI dtype matches.
    return pack.view(np.float16)


# ─── PTX macro rendering ────────────────────────────────────────────

# fp16 templates were extracted verbatim from the original
# tinynn_dense_single.py; semantics are byte-for-byte identical so the
# refactor is a no-op for the existing fp16 path.

def render_smem_decls(
    kind: str, d_hidden: int, warps_per_block: int,
    absW_in_smem: bool = True, W_in_smem: bool = True,
) -> str:
    """Per-kind __shared__ declarations placed at the top of the kernel."""
    if kind == "fp16_tc":
        return f"""
    __shared__ __align__(16) wp::half smem_W[{d_hidden} * {d_hidden}];
    __shared__ __align__(16) wp::half smem_absW[{d_hidden} * {d_hidden}];
    __shared__ __align__(16) float    smem_bias[{d_hidden}];
    __shared__ __align__(16) wp::half smem_x[{warps_per_block} * {d_hidden} * 8];
"""
    if kind == "bf16x9_ozaki":
        # 3 bf16 splits each for W and |W|, contiguous so RUN_MMA_2x2 can
        # derive the mid/lo bases from the hi base via a constant offset
        # of `_slab = d_hidden^2`. Same trick for the per-warp staging
        # buffer (3 splits × warps_per_block × 8 × d_hidden bf16).
        if W_in_smem:
            W_decl = f"""\
    __shared__ __align__(16) unsigned short smem_W   [3 * {d_hidden} * {d_hidden}];
"""
        else:
            # Per-warp tile scratch: 3 splits × 16×16 bf16 = 1.5 KB / warp.
            # Refilled per (m_tile, k_tile) iter from global (L1-cached).
            W_decl = f"""\
    __shared__ __align__(16) unsigned short W_tile   [{warps_per_block} * 3 * 16 * 16];
"""
        if absW_in_smem:
            absW_decl = f"""\
    __shared__ __align__(16) unsigned short smem_absW[3 * {d_hidden} * {d_hidden}];
"""
        else:
            absW_decl = f"""\
    __shared__ __align__(16) unsigned short absW_tile[{warps_per_block} * 3 * 16 * 16];
"""
        return f"""
{W_decl}\
{absW_decl}\
    __shared__ __align__(16) float          smem_bias[{d_hidden}];
    __shared__ __align__(16) unsigned short smem_x   [3 * {warps_per_block} * {d_hidden} * 8];
"""
    raise ValueError(f"unknown matmul kind {kind!r}")


def render_weight_load(
    kind: str, d_hidden: int, block_dim: int,
    absW_in_smem: bool = True, W_in_smem: bool = True,
) -> str:
    """Per-kind: set up global W/absW pointers + cooperative smem load.

    Gated on `if (t < {block_dim})` because JAX FFI launches with
    block_dim=256 regardless of the module's block_dim setting; extra
    threads must idle to avoid OOB writes (see project memory:
    JAX FFI hardcodes block_dim=256).
    """
    if kind == "fp16_tc":
        return f"""
    const wp::half* W_ptr    = W.data;
    const wp::half* absW_ptr = absW.data;
    wp::half* z_smem = smem_x + warp_id * {d_hidden} * 8;

    if (t < {block_dim}) {{
        #pragma unroll
        for (int i = 0; i < ({d_hidden} * {d_hidden} / {block_dim}); i++) {{
            const int idx = i * {block_dim} + t;
            smem_W[idx]    = W_ptr[idx];
            smem_absW[idx] = absW_ptr[idx];
        }}
    }}
    if (t < {d_hidden}) smem_bias[t] = b_ptr[t];
    __syncthreads();
"""
    if kind == "bf16x9_ozaki":
        # W is shape (3, d_hidden, d_hidden) typed fp16 storage; raw data is
        # 3 contiguous slabs.  Smem allocates one contiguous 3*slab buffer
        # so the RUN_MMA_2x2 macro can index hi/mid/lo by constant offset.
        # W_data and absW_data global pointers are always set up;
        # whether ALSO staged into smem at load time depends on flags.
        W_load = ""
        if W_in_smem:
            W_load = """\
            smem_W   [idx] = W_data[idx];
"""
        absW_load = ""
        if absW_in_smem:
            absW_load = """\
            smem_absW[idx] = absW_data[idx];
"""
        # Per-warp scratch pointers for the global-fetch path: 3 contiguous
        # 16×16 bf16 tiles per (warp, kind), refilled per (m_tile, k_tile)
        # iter inside RUN_MMA_2x2_GLOBAL. Skip if both kinds are in smem.
        tile_ptrs = ""
        if not W_in_smem:
            tile_ptrs += """\
    unsigned short* W_th = W_tile + (warp_id * 3 + 0) * 256;
    unsigned short* W_tm = W_tile + (warp_id * 3 + 1) * 256;
    unsigned short* W_tl = W_tile + (warp_id * 3 + 2) * 256;
"""
        if not absW_in_smem:
            tile_ptrs += """\
    unsigned short* absW_th = absW_tile + (warp_id * 3 + 0) * 256;
    unsigned short* absW_tm = absW_tile + (warp_id * 3 + 1) * 256;
    unsigned short* absW_tl = absW_tile + (warp_id * 3 + 2) * 256;
"""
        # The cooperative load loop is only needed if at least one kind
        # is in smem. Skip it entirely otherwise.
        coop_load = ""
        if W_in_smem or absW_in_smem:
            coop_load = f"""\
    if (t < {block_dim}) {{
        #pragma unroll
        for (int i = 0; i < (3 * _slab / {block_dim}); i++) {{
            const int idx = i * {block_dim} + t;
{W_load}{absW_load}\
        }}
    }}
"""
        return f"""
    const unsigned short* W_data    = reinterpret_cast<const unsigned short*>(W.data);
    const unsigned short* absW_data = reinterpret_cast<const unsigned short*>(absW.data);
    const int _slab = {d_hidden} * {d_hidden};
    const int _stage = {d_hidden} * 8;
    unsigned short* z_smem_hi  = smem_x + (warp_id * 3 + 0) * _stage;
    unsigned short* z_smem_mid = smem_x + (warp_id * 3 + 1) * _stage;
    unsigned short* z_smem_lo  = smem_x + (warp_id * 3 + 2) * _stage;
{tile_ptrs}\

{coop_load}\
    if (t < {d_hidden}) smem_bias[t] = b_ptr[t];
    __syncthreads();
"""
    raise ValueError(f"unknown matmul kind {kind!r}")


def render_mma_macros(
    kind: str, d_hidden: int,
    absW_in_smem: bool = True, W_in_smem: bool = True,
) -> str:
    """STAGE_SLOT, RUN_MMA_2x2, WRITE_FRAG macro bodies for `kind`.

    All kinds expose the same macro signatures so the kernel body
    surrounding them is identical.

    If either `absW_in_smem` or `W_in_smem` is False (bf16x9 only),
    additionally emits the helper macros + the parameterized
    RUN_MMA_2x2_GLOBAL variant that stages tiles from global per
    (m, k) iter into per-warp scratch (named via macro args). The
    kernel template selects between RUN_MMA_2x2 (smem source) and
    RUN_MMA_2x2_GLOBAL (global source) for each pass via the
    __REAL_MMA_CALL__ / __C_MMA_CALL__ / __HW_MMA_CALL__ placeholders.
    """
    if kind == "fp16_tc":
        # General case: M_TILES = K_TILES = d_hidden / 16. Per-lane row
        # staging fills d_hidden/32 rows each (one row per lane at d=32,
        # two at d=64, four at d=128).
        M_TILES = d_hidden // 16
        return f"""
    // STAGE_SLOT (d_hidden={d_hidden} → {d_hidden // 32} rows per lane)
    #define STAGE_SLOT(xsp, b_str)                                              \\
        do {{                                                                   \\
            for (int row = lane; row < {d_hidden}; row += 32) {{                \\
                for (int col = 0; col < 8; col++) {{                            \\
                    const int b_idx = batch_base + col;                         \\
                    float v = 0.0f;                                             \\
                    if (b_idx < batch_size) {{                                  \\
                        v = (xsp)[b_idx * (b_str) + row];                       \\
                    }}                                                          \\
                    z_smem[row * 8 + col] = wp::half(v);                        \\
                }}                                                              \\
            }}                                                                  \\
            __syncwarp();                                                       \\
        }} while(0)

    // STAGE_INTERVAL: combine lo/hi from two slot pointers, scale.
    #define STAGE_INTERVAL(lo_sp, hi_sp, b_str, sign)                           \\
        do {{                                                                   \\
            for (int row = lane; row < {d_hidden}; row += 32) {{                \\
                for (int col = 0; col < 8; col++) {{                            \\
                    const int b_idx = batch_base + col;                         \\
                    float lo_v = 0.0f, hi_v = 0.0f;                             \\
                    if (b_idx < batch_size) {{                                  \\
                        lo_v = (lo_sp)[b_idx * (b_str) + row];                  \\
                        hi_v = (hi_sp)[b_idx * (b_str) + row];                  \\
                    }}                                                          \\
                    const float v = (sign > 0 ? (lo_v + hi_v) : (hi_v - lo_v))  \\
                                    * 0.5f;                                     \\
                    z_smem[row * 8 + col] = wp::half(v);                        \\
                }}                                                              \\
            }}                                                                  \\
            __syncwarp();                                                       \\
        }} while(0)

    // RUN_MMA_2x2: M × K mma tiles for d_hidden={d_hidden} (M=K={M_TILES}).
    // Macro name kept "2x2" for backward compatibility — the loop bounds
    // below are general (= d_hidden / 16).
    #define RUN_MMA_2x2(c_out, w_base, add_bias_flag)                           \\
        do {{                                                                   \\
            _Pragma("unroll")                                                   \\
            for (int m_tile = 0; m_tile < {M_TILES}; m_tile++) {{               \\
                const int m_base = m_tile * 16;                                 \\
                float c0, c1, c2, c3;                                           \\
                if (add_bias_flag) {{                                           \\
                    const float bv_r0 = smem_bias[m_base + lane / 4];           \\
                    const float bv_r1 = smem_bias[m_base + lane / 4 + 8];       \\
                    c0 = bv_r0; c1 = bv_r0; c2 = bv_r1; c3 = bv_r1;             \\
                }} else {{                                                      \\
                    c0 = 0.0f; c1 = 0.0f; c2 = 0.0f; c3 = 0.0f;                 \\
                }}                                                              \\
                _Pragma("unroll")                                               \\
                for (int k_tile = 0; k_tile < {M_TILES}; k_tile++) {{           \\
                    uint32_t b0, b1;                                            \\
                    {{                                                          \\
                        const int row = (lane & 15) + k_tile * 16;              \\
                        const wp::half* p = z_smem + row * 8;                   \\
                        uint32_t p_s = static_cast<uint32_t>(                   \\
                            __cvta_generic_to_shared(p));                       \\
                        asm volatile(                                           \\
                            "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 "   \\
                            "{{%0, %1}}, [%2];\\n"                              \\
                            : "=r"(b0), "=r"(b1)                                \\
                            : "r"(p_s));                                        \\
                    }}                                                          \\
                    uint32_t a0, a1, a2, a3;                                    \\
                    {{                                                          \\
                        const int sub = lane / 8;                               \\
                        const int row_in_sub = lane % 8;                        \\
                        const int row_off = (sub & 1) * 8;                      \\
                        const int col_off = (sub / 2) * 8;                      \\
                        const wp::half* p = (w_base)                            \\
                            + (m_base + row_in_sub + row_off) * {d_hidden}      \\
                            + (k_tile * 16 + col_off);                          \\
                        uint32_t p_s = static_cast<uint32_t>(                   \\
                            __cvta_generic_to_shared(p));                       \\
                        asm volatile(                                           \\
                            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "         \\
                            "{{%0, %1, %2, %3}}, [%4];\\n"                      \\
                            : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)            \\
                            : "r"(p_s));                                        \\
                    }}                                                          \\
                    asm volatile(                                               \\
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "    \\
                        "{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, " \\
                        "{{%0, %1, %2, %3}};\\n"                                \\
                        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)                \\
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),                   \\
                          "r"(b0), "r"(b1));                                    \\
                }}                                                              \\
                c_out[m_tile*4 + 0] = c0;                                       \\
                c_out[m_tile*4 + 1] = c1;                                       \\
                c_out[m_tile*4 + 2] = c2;                                       \\
                c_out[m_tile*4 + 3] = c3;                                       \\
            }}                                                                  \\
        }} while(0)

    #define WRITE_FRAG(out_base, b_str, c_arr)                                  \\
        do {{                                                                   \\
            _Pragma("unroll")                                                   \\
            for (int m_tile = 0; m_tile < {M_TILES}; m_tile++) {{               \\
                const int m_base = m_tile * 16;                                 \\
                const int r0 = m_base + lane / 4;                               \\
                const int r1 = r0 + 8;                                          \\
                const int col0 = batch_base + 2 * (lane % 4);                   \\
                const int col1 = col0 + 1;                                      \\
                if (col0 < batch_size) {{                                       \\
                    (out_base)[col0 * (b_str) + r0] = c_arr[m_tile*4 + 0];      \\
                    (out_base)[col0 * (b_str) + r1] = c_arr[m_tile*4 + 2];      \\
                }}                                                              \\
                if (col1 < batch_size) {{                                       \\
                    (out_base)[col1 * (b_str) + r0] = c_arr[m_tile*4 + 1];      \\
                    (out_base)[col1 * (b_str) + r1] = c_arr[m_tile*4 + 3];      \\
                }}                                                              \\
            }}                                                                  \\
        }} while(0)
"""
    if kind == "bf16x9_ozaki":
        # Split fp32 → 3 bf16 components inside STAGE_SLOT. RUN_MMA_2x2
        # picks the right smem source (W_hi/mid/lo or absW_hi/mid/lo) via
        # the `w_kind` dispatch macro. Folds 9 cross-products by
        # k=i+j ∈ {0..4} into 5 fp32 accumulators per m-tile, then
        # combines as C = Σ_k accum_k · 2^-(8k).
        #
        # PTX op: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
        # (same operand-register layout as the fp16 version; bf16 dtype
        # only changes how the TC unit interprets the bits.)
        #
        # General case: M_TILES = K_TILES = d_hidden / 16. Per-lane row
        # staging fills d_hidden/32 rows each (Ozaki accumulator-fold is
        # independent of d_hidden — same 5 accumulators per m_tile).
        M_TILES = d_hidden // 16
        return f"""
    // _SPLIT_BF16X3: helper macro that splits fp32 v into 3 bf16 components
    // (v_hi, v_mid, v_lo).  Reconstruction:
    //   v ≈ bf16(hi) + bf16(mid)·2^-8 + bf16(lo)·2^-16
    #define _SPLIT_BF16X3(v, v_hi, v_mid, v_lo)                                 \\
        do {{                                                                   \\
            unsigned int _vb = __float_as_uint(v);                              \\
            v_hi = (unsigned short)(_vb >> 16);                                 \\
            float _vhf = __uint_as_float(((unsigned int)v_hi) << 16);           \\
            float _r1 = ((v) - _vhf) * 256.0f;                                  \\
            unsigned int _r1b = __float_as_uint(_r1);                           \\
            v_mid = (unsigned short)(_r1b >> 16);                               \\
            float _vmf = __uint_as_float(((unsigned int)v_mid) << 16);          \\
            float _r2 = (_r1 - _vmf) * 256.0f;                                  \\
            unsigned int _r2b = __float_as_uint(_r2);                           \\
            v_lo = (unsigned short)(_r2b >> 16);                                \\
        }} while(0)

    // STAGE_SLOT: load fp32 z, split, store into 3 staging bufs.
    #define STAGE_SLOT(xsp, b_str)                                              \\
        do {{                                                                   \\
            for (int row = lane; row < {d_hidden}; row += 32) {{                \\
                for (int col = 0; col < 8; col++) {{                            \\
                    const int b_idx = batch_base + col;                         \\
                    float v = 0.0f;                                             \\
                    if (b_idx < batch_size) {{                                  \\
                        v = (xsp)[b_idx * (b_str) + row];                       \\
                    }}                                                          \\
                    unsigned short vh, vm, vl;                                  \\
                    _SPLIT_BF16X3(v, vh, vm, vl);                               \\
                    z_smem_hi [row * 8 + col] = vh;                             \\
                    z_smem_mid[row * 8 + col] = vm;                             \\
                    z_smem_lo [row * 8 + col] = vl;                             \\
                }}                                                              \\
            }}                                                                  \\
            __syncwarp();                                                       \\
        }} while(0)

    // STAGE_INTERVAL: combine lo/hi from two slot pointers, scale, split.
    #define STAGE_INTERVAL(lo_sp, hi_sp, b_str, sign)                           \\
        do {{                                                                   \\
            for (int row = lane; row < {d_hidden}; row += 32) {{                \\
                for (int col = 0; col < 8; col++) {{                            \\
                    const int b_idx = batch_base + col;                         \\
                    float lo_v = 0.0f, hi_v = 0.0f;                             \\
                    if (b_idx < batch_size) {{                                  \\
                        lo_v = (lo_sp)[b_idx * (b_str) + row];                  \\
                        hi_v = (hi_sp)[b_idx * (b_str) + row];                  \\
                    }}                                                          \\
                    const float v = (sign > 0 ? (lo_v + hi_v) : (hi_v - lo_v))  \\
                                    * 0.5f;                                     \\
                    unsigned short vh, vm, vl;                                  \\
                    _SPLIT_BF16X3(v, vh, vm, vl);                               \\
                    z_smem_hi [row * 8 + col] = vh;                             \\
                    z_smem_mid[row * 8 + col] = vm;                             \\
                    z_smem_lo [row * 8 + col] = vl;                             \\
                }}                                                              \\
            }}                                                                  \\
            __syncwarp();                                                       \\
        }} while(0)

    // BF16x9 helper: load A frag (4 regs) from smem at given base.
    #define _LOAD_A(a0, a1, a2, a3, a_base, m_base, k_tile)                     \\
        do {{                                                                   \\
            const int sub = lane / 8;                                           \\
            const int row_in_sub = lane % 8;                                    \\
            const int row_off = (sub & 1) * 8;                                  \\
            const int col_off = (sub / 2) * 8;                                  \\
            const unsigned short* p = (a_base)                                  \\
                + ((m_base) + row_in_sub + row_off) * {d_hidden}                \\
                + ((k_tile) * 16 + col_off);                                    \\
            unsigned int p_s = static_cast<unsigned int>(                       \\
                __cvta_generic_to_shared(p));                                   \\
            asm volatile(                                                       \\
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "                     \\
                "{{%0, %1, %2, %3}}, [%4];\\n"                                  \\
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)                        \\
                : "r"(p_s));                                                    \\
        }} while(0)

    // BF16x9 helper: load B frag (2 regs).
    #define _LOAD_B(b0, b1, b_base, k_tile)                                     \\
        do {{                                                                   \\
            const int row = (lane & 15) + (k_tile) * 16;                        \\
            const unsigned short* p = (b_base) + row * 8;                       \\
            unsigned int p_s = static_cast<unsigned int>(                       \\
                __cvta_generic_to_shared(p));                                   \\
            asm volatile(                                                       \\
                "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 "               \\
                "{{%0, %1}}, [%2];\\n"                                          \\
                : "=r"(b0), "=r"(b1)                                            \\
                : "r"(p_s));                                                    \\
        }} while(0)

    // BF16x9 helper: one bf16 mma.sync into accumulator (c0..c3).
    #define _MMA_BF16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1)                   \\
        asm volatile(                                                           \\
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "              \\
            "{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, "              \\
            "{{%0, %1, %2, %3}};\\n"                                            \\
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)                            \\
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),                               \\
              "r"(b0), "r"(b1))

    // RUN_MMA_2x2: M × K mma tiles for d_hidden={d_hidden} (M=K={M_TILES}).
    // Per inner iteration: 9 cross-products A_i · B_j folded by k=i+j into
    // 5 fp32 accumulators (k ∈ {{0..4}}). Final C = Σ_k accum_k · 2^-(8k).
    // w_hi_base is one of {{smem_W, smem_absW}} (the 3-component packed
    // base); _W1, _W2 derived by constant offset _slab = d_hidden^2.
    #define RUN_MMA_2x2(c_out, w_hi_base, add_bias_flag)                        \\
        do {{                                                                   \\
            const unsigned short* _W0 = (w_hi_base);                            \\
            const unsigned short* _W1 = (w_hi_base) + _slab;                    \\
            const unsigned short* _W2 = (w_hi_base) + 2 * _slab;                \\
            _Pragma("unroll")                                                   \\
            for (int m_tile = 0; m_tile < {M_TILES}; m_tile++) {{               \\
                const int m_base = m_tile * 16;                                 \\
                float k0_0=0,k0_1=0,k0_2=0,k0_3=0;                              \\
                float k1_0=0,k1_1=0,k1_2=0,k1_3=0;                              \\
                float k2_0=0,k2_1=0,k2_2=0,k2_3=0;                              \\
                float k3_0=0,k3_1=0,k3_2=0,k3_3=0;                              \\
                float k4_0=0,k4_1=0,k4_2=0,k4_3=0;                              \\
                if (add_bias_flag) {{                                           \\
                    const float bv_r0 = smem_bias[m_base + lane / 4];           \\
                    const float bv_r1 = smem_bias[m_base + lane / 4 + 8];       \\
                    k0_0 = bv_r0; k0_1 = bv_r0; k0_2 = bv_r1; k0_3 = bv_r1;     \\
                }}                                                              \\
                _Pragma("unroll")                                               \\
                for (int k_tile = 0; k_tile < {M_TILES}; k_tile++) {{           \\
                    uint32_t b0_h, b1_h, b0_m, b1_m, b0_l, b1_l;                \\
                    _LOAD_B(b0_h, b1_h, z_smem_hi,  k_tile);                    \\
                    _LOAD_B(b0_m, b1_m, z_smem_mid, k_tile);                    \\
                    _LOAD_B(b0_l, b1_l, z_smem_lo,  k_tile);                    \\
                    uint32_t a0,a1,a2,a3;                                       \\
                    /* A_hi (i=0): pair with B_hi (k=0), B_mid (k=1), B_lo (k=2) */ \\
                    _LOAD_A(a0,a1,a2,a3, _W0, m_base, k_tile);                  \\
                    _MMA_BF16(k0_0,k0_1,k0_2,k0_3, a0,a1,a2,a3, b0_h,b1_h);     \\
                    _MMA_BF16(k1_0,k1_1,k1_2,k1_3, a0,a1,a2,a3, b0_m,b1_m);     \\
                    _MMA_BF16(k2_0,k2_1,k2_2,k2_3, a0,a1,a2,a3, b0_l,b1_l);     \\
                    /* A_mid (i=1): k=1, k=2, k=3 */                            \\
                    _LOAD_A(a0,a1,a2,a3, _W1, m_base, k_tile);                  \\
                    _MMA_BF16(k1_0,k1_1,k1_2,k1_3, a0,a1,a2,a3, b0_h,b1_h);     \\
                    _MMA_BF16(k2_0,k2_1,k2_2,k2_3, a0,a1,a2,a3, b0_m,b1_m);     \\
                    _MMA_BF16(k3_0,k3_1,k3_2,k3_3, a0,a1,a2,a3, b0_l,b1_l);     \\
                    /* A_lo (i=2): k=2, k=3, k=4 */                             \\
                    _LOAD_A(a0,a1,a2,a3, _W2, m_base, k_tile);                  \\
                    _MMA_BF16(k2_0,k2_1,k2_2,k2_3, a0,a1,a2,a3, b0_h,b1_h);     \\
                    _MMA_BF16(k3_0,k3_1,k3_2,k3_3, a0,a1,a2,a3, b0_m,b1_m);     \\
                    _MMA_BF16(k4_0,k4_1,k4_2,k4_3, a0,a1,a2,a3, b0_l,b1_l);     \\
                }}                                                              \\
                /* Combine: scales 2^-(8k) for k=0..4. */                       \\
                const float s1 = 1.0f / 256.0f;                                 \\
                const float s2 = s1 * s1;                                       \\
                const float s3 = s2 * s1;                                       \\
                const float s4 = s3 * s1;                                       \\
                c_out[m_tile*4+0] = k0_0 + s1*k1_0 + s2*k2_0 + s3*k3_0 + s4*k4_0; \\
                c_out[m_tile*4+1] = k0_1 + s1*k1_1 + s2*k2_1 + s3*k3_1 + s4*k4_1; \\
                c_out[m_tile*4+2] = k0_2 + s1*k1_2 + s2*k2_2 + s3*k3_2 + s4*k4_2; \\
                c_out[m_tile*4+3] = k0_3 + s1*k1_3 + s2*k2_3 + s3*k3_3 + s4*k4_3; \\
            }}                                                                  \\
        }} while(0)

    #define WRITE_FRAG(out_base, b_str, c_arr)                                  \\
        do {{                                                                   \\
            _Pragma("unroll")                                                   \\
            for (int m_tile = 0; m_tile < {M_TILES}; m_tile++) {{               \\
                const int m_base = m_tile * 16;                                 \\
                const int r0 = m_base + lane / 4;                               \\
                const int r1 = r0 + 8;                                          \\
                const int col0 = batch_base + 2 * (lane % 4);                   \\
                const int col1 = col0 + 1;                                      \\
                if (col0 < batch_size) {{                                       \\
                    (out_base)[col0 * (b_str) + r0] = c_arr[m_tile*4 + 0];      \\
                    (out_base)[col0 * (b_str) + r1] = c_arr[m_tile*4 + 2];      \\
                }}                                                              \\
                if (col1 < batch_size) {{                                       \\
                    (out_base)[col1 * (b_str) + r0] = c_arr[m_tile*4 + 1];      \\
                    (out_base)[col1 * (b_str) + r1] = c_arr[m_tile*4 + 3];      \\
                }}                                                              \\
            }}                                                                  \\
        }} while(0)
""" + (_render_bf16x9_global_macro(d_hidden)
       if (not absW_in_smem) or (not W_in_smem) else "")
    raise ValueError(f"unknown matmul kind {kind!r}")


def _render_bf16x9_global_macro(d_hidden: int) -> str:
    """RUN_MMA_2x2_GLOBAL: same as RUN_MMA_2x2 but absW source is global.

    Per (m_tile, k_tile) iter:
      1. Cooperative-load 3 splits of the 16×16 |W| tile from global
         into per-warp scratch (absW_th/tm/tl).
      2. __syncwarp().
      3. Run the 9 bf16 mma cross-products (A from scratch, B from
         z_smem_*) — same Ozaki fold as RUN_MMA_2x2.

    L1 cache absorbs the global fetches: |W| at d_hidden=128 = 96 KB,
    fits in the L1 carve-out (228 KB minus the smem we still use).
    """
    M_TILES = d_hidden // 16
    return f"""
    // _LOAD_A_TILE: ldmatrix from a 16×16 staged tile (stride 16, not d_hidden).
    #define _LOAD_A_TILE(a0, a1, a2, a3, tile_base)                             \\
        do {{                                                                   \\
            const int sub = lane / 8;                                           \\
            const int row_in_sub = lane % 8;                                    \\
            const int row_off = (sub & 1) * 8;                                  \\
            const int col_off = (sub / 2) * 8;                                  \\
            const unsigned short* p = (tile_base)                               \\
                + (row_in_sub + row_off) * 16                                   \\
                + col_off;                                                      \\
            unsigned int p_s = static_cast<unsigned int>(                       \\
                __cvta_generic_to_shared(p));                                   \\
            asm volatile(                                                       \\
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "                     \\
                "{{%0, %1, %2, %3}}, [%4];\\n"                                  \\
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)                        \\
                : "r"(p_s));                                                    \\
        }} while(0)

    // _STAGE_TILE: cooperative load of one 16×16 bf16 tile from global
    // into the per-warp scratch. 32 lanes split as (lane/2, lane&1) over
    // (16 rows × 2 col-halves of 8 elements each) = 256 elements / 32
    // lanes = 8 per lane.
    #define _STAGE_TILE(dst, g_base, m_base, k_tile)                            \\
        do {{                                                                   \\
            const int row = lane / 2;                                           \\
            const int col_start = (lane & 1) * 8;                               \\
            const int g_row_base = ((m_base) + row) * {d_hidden};               \\
            const int g_col_start = ((k_tile) * 16) + col_start;                \\
            _Pragma("unroll")                                                   \\
            for (int i = 0; i < 8; i++) {{                                      \\
                (dst)[row * 16 + col_start + i] =                               \\
                    (g_base)[g_row_base + g_col_start + i];                     \\
            }}                                                                  \\
        }} while(0)

    // RUN_MMA_2x2_GLOBAL: same Ozaki bf16x9 fold as RUN_MMA_2x2, but the
    // A operand is staged tile-by-tile from global into caller-supplied
    // per-warp scratch. Caller passes:
    //   w_g_hi_base : global pointer to the 3-slab packed array (W or |W|)
    //   scr_h/m/l   : per-warp 16×16 bf16 scratch for the 3 splits
    //   add_bias_flag : 1 = add smem_bias to k0 accumulator on first row
    #define RUN_MMA_2x2_GLOBAL(c_out, w_g_hi_base, scr_h, scr_m, scr_l, add_bias_flag) \\
        do {{                                                                   \\
            const unsigned short* _W0_g = (w_g_hi_base);                        \\
            const unsigned short* _W1_g = (w_g_hi_base) + _slab;                \\
            const unsigned short* _W2_g = (w_g_hi_base) + 2 * _slab;            \\
            _Pragma("unroll")                                                   \\
            for (int m_tile = 0; m_tile < {M_TILES}; m_tile++) {{               \\
                const int m_base = m_tile * 16;                                 \\
                float k0_0=0,k0_1=0,k0_2=0,k0_3=0;                              \\
                float k1_0=0,k1_1=0,k1_2=0,k1_3=0;                              \\
                float k2_0=0,k2_1=0,k2_2=0,k2_3=0;                              \\
                float k3_0=0,k3_1=0,k3_2=0,k3_3=0;                              \\
                float k4_0=0,k4_1=0,k4_2=0,k4_3=0;                              \\
                if (add_bias_flag) {{                                           \\
                    const float bv_r0 = smem_bias[m_base + lane / 4];           \\
                    const float bv_r1 = smem_bias[m_base + lane / 4 + 8];       \\
                    k0_0 = bv_r0; k0_1 = bv_r0; k0_2 = bv_r1; k0_3 = bv_r1;     \\
                }}                                                              \\
                _Pragma("unroll")                                               \\
                for (int k_tile = 0; k_tile < {M_TILES}; k_tile++) {{           \\
                    /* Stage 3 splits of A tile from global (L1-cached) */      \\
                    _STAGE_TILE(scr_h, _W0_g, m_base, k_tile);                  \\
                    _STAGE_TILE(scr_m, _W1_g, m_base, k_tile);                  \\
                    _STAGE_TILE(scr_l, _W2_g, m_base, k_tile);                  \\
                    __syncwarp();                                               \\
                    uint32_t b0_h, b1_h, b0_m, b1_m, b0_l, b1_l;                \\
                    _LOAD_B(b0_h, b1_h, z_smem_hi,  k_tile);                    \\
                    _LOAD_B(b0_m, b1_m, z_smem_mid, k_tile);                    \\
                    _LOAD_B(b0_l, b1_l, z_smem_lo,  k_tile);                    \\
                    uint32_t a0,a1,a2,a3;                                       \\
                    _LOAD_A_TILE(a0,a1,a2,a3, scr_h);                           \\
                    _MMA_BF16(k0_0,k0_1,k0_2,k0_3, a0,a1,a2,a3, b0_h,b1_h);     \\
                    _MMA_BF16(k1_0,k1_1,k1_2,k1_3, a0,a1,a2,a3, b0_m,b1_m);     \\
                    _MMA_BF16(k2_0,k2_1,k2_2,k2_3, a0,a1,a2,a3, b0_l,b1_l);     \\
                    _LOAD_A_TILE(a0,a1,a2,a3, scr_m);                           \\
                    _MMA_BF16(k1_0,k1_1,k1_2,k1_3, a0,a1,a2,a3, b0_h,b1_h);     \\
                    _MMA_BF16(k2_0,k2_1,k2_2,k2_3, a0,a1,a2,a3, b0_m,b1_m);     \\
                    _MMA_BF16(k3_0,k3_1,k3_2,k3_3, a0,a1,a2,a3, b0_l,b1_l);     \\
                    _LOAD_A_TILE(a0,a1,a2,a3, scr_l);                           \\
                    _MMA_BF16(k2_0,k2_1,k2_2,k2_3, a0,a1,a2,a3, b0_h,b1_h);     \\
                    _MMA_BF16(k3_0,k3_1,k3_2,k3_3, a0,a1,a2,a3, b0_m,b1_m);     \\
                    _MMA_BF16(k4_0,k4_1,k4_2,k4_3, a0,a1,a2,a3, b0_l,b1_l);     \\
                    __syncwarp();   /* before next iter overwrites scratch */   \\
                }}                                                              \\
                const float s1 = 1.0f / 256.0f;                                 \\
                const float s2 = s1 * s1;                                       \\
                const float s3 = s2 * s1;                                       \\
                const float s4 = s3 * s1;                                       \\
                c_out[m_tile*4+0] = k0_0 + s1*k1_0 + s2*k2_0 + s3*k3_0 + s4*k4_0; \\
                c_out[m_tile*4+1] = k0_1 + s1*k1_1 + s2*k2_1 + s3*k3_1 + s4*k4_1; \\
                c_out[m_tile*4+2] = k0_2 + s1*k1_2 + s2*k2_2 + s3*k3_2 + s4*k4_2; \\
                c_out[m_tile*4+3] = k0_3 + s1*k1_3 + s2*k2_3 + s3*k3_3 + s4*k4_3; \\
            }}                                                                  \\
        }} while(0)
"""
