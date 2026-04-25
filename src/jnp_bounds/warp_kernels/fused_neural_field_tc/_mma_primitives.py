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

MMA_KINDS = ("fp16_tc",)  # bf16x9_ozaki appended in Phase B step 2


def default_eps_widening(kind: str, d_hidden: int) -> float:
    """Per-layer widening that yields valid bounds at depth ≥ 9."""
    if kind == "fp16_tc":
        # γ_k = d_hidden · 2^-eps_widening_bits. Default bits=5 → 32·2^-5 = 1.0.
        # That's k=1 in the original notation; valid at D=9 in practice.
        return float(d_hidden * 2 ** -5)
    if kind == "bf16x9_ozaki":
        return 2.0 ** -23
    raise ValueError(f"unknown matmul kind {kind!r}")


def required_smem_bytes(kind: str, d_hidden: int, warps_per_block: int) -> int:
    """Compile-time sanity check; Blackwell's smem budget is 228 KB."""
    if kind == "fp16_tc":
        smem_W = d_hidden * d_hidden * 2          # fp16 W
        smem_absW = d_hidden * d_hidden * 2       # fp16 |W|
        smem_bias = d_hidden * 4                  # fp32 bias
        smem_x = warps_per_block * d_hidden * 8 * 2  # fp16 staging
        return smem_W + smem_absW + smem_bias + smem_x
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
    raise ValueError(f"unknown matmul kind {kind!r}")


# ─── PTX macro rendering ────────────────────────────────────────────

# fp16 templates were extracted verbatim from the original
# tinynn_dense_single.py; semantics are byte-for-byte identical so the
# refactor is a no-op for the existing fp16 path.

def render_smem_decls(kind: str, d_hidden: int, warps_per_block: int) -> str:
    """Per-kind __shared__ declarations placed at the top of the kernel."""
    if kind == "fp16_tc":
        return f"""
    __shared__ __align__(16) wp::half smem_W[{d_hidden} * {d_hidden}];
    __shared__ __align__(16) wp::half smem_absW[{d_hidden} * {d_hidden}];
    __shared__ __align__(16) float    smem_bias[{d_hidden}];
    __shared__ __align__(16) wp::half smem_x[{warps_per_block} * {d_hidden} * 8];
"""
    raise ValueError(f"unknown matmul kind {kind!r}")


def render_weight_load(kind: str, d_hidden: int, block_dim: int) -> str:
    """Cooperative load of weight tensors from global into smem.

    Gated on `if (t < {block_dim})` because JAX FFI launches with
    block_dim=256 regardless of the module's block_dim setting; extra
    threads must idle to avoid OOB writes (see project memory:
    JAX FFI hardcodes block_dim=256).
    """
    if kind == "fp16_tc":
        return f"""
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
    raise ValueError(f"unknown matmul kind {kind!r}")


def render_mma_macros(kind: str, d_hidden: int) -> str:
    """STAGE_SLOT, RUN_MMA_2x2, WRITE_FRAG macro bodies for `kind`.

    All kinds expose the same macro signatures so the kernel body
    surrounding them is identical.
    """
    if kind == "fp16_tc":
        # Note: doubled braces are escapes for Python f-string formatting
        # in the caller — this template is consumed via .format() upstream.
        return f"""
    // STAGE_SLOT (d_hidden={d_hidden} → one row per lane)
    #define STAGE_SLOT(xsp, b_str)                                              \\
        do {{                                                                   \\
            const int row = lane;                                               \\
            for (int col = 0; col < 8; col++) {{                                \\
                const int b_idx = batch_base + col;                             \\
                float v = 0.0f;                                                 \\
                if (b_idx < batch_size) {{                                      \\
                    v = (xsp)[b_idx * (b_str) + row];                           \\
                }}                                                              \\
                z_smem[row * 8 + col] = wp::half(v);                            \\
            }}                                                                  \\
            __syncwarp();                                                       \\
        }} while(0)

    // RUN_MMA_2x2: 2 M-tiles × 2 K-tiles for d_hidden={d_hidden}
    #define RUN_MMA_2x2(c_out, w_base, add_bias_flag)                           \\
        do {{                                                                   \\
            for (int m_tile = 0; m_tile < 2; m_tile++) {{                       \\
                const int m_base = m_tile * 16;                                 \\
                float c0, c1, c2, c3;                                           \\
                if (add_bias_flag) {{                                           \\
                    const float bv_r0 = smem_bias[m_base + lane / 4];           \\
                    const float bv_r1 = smem_bias[m_base + lane / 4 + 8];       \\
                    c0 = bv_r0; c1 = bv_r0; c2 = bv_r1; c3 = bv_r1;             \\
                }} else {{                                                      \\
                    c0 = 0.0f; c1 = 0.0f; c2 = 0.0f; c3 = 0.0f;                 \\
                }}                                                              \\
                for (int k_tile = 0; k_tile < 2; k_tile++) {{                   \\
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
            for (int m_tile = 0; m_tile < 2; m_tile++) {{                       \\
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
    raise ValueError(f"unknown matmul kind {kind!r}")
