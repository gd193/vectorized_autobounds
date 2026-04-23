"""Single-kernel fused K_B' at hardcoded d_hidden=64.

Combines the TC affine native snippet and the SIMT compose pipeline
into ONE ``@wp.kernel``. Post-affine values live in per-thread
registers (a ``wp.vec_t<256, float>``) and never touch HBM between
the affine and compose stages.

This eliminates two sources of overhead from the two-kernel M3
prototype:

1. One ``wp.launch`` per layer instead of two (saves ~50-100 μs of
   launch overhead per layer).
2. The post-affine HBM write/read round-trip is replaced by in-
   register passing (16 slots × 16 fragment positions × 4 B =
   256 × 4 B per thread, all kept in registers — PTX-verified).

The trick: ``@wp.func_native`` can return a ``wp.types.vector`` which
Warp allocates in registers. We patch the custom vec type name into
``warp._src.codegen``'s module namespace (codegen resolves return
types via ``eval(name)`` against its own globals, not the user's —
see codegen.py:2104) so that ``-> wp.vec256f`` resolves.
"""

import jax.numpy as jnp
import warp as wp
import warp._src.codegen as _wp_codegen

from jnp_bounds.utils.degree_reduction import degree_reduction_cache
from jnp_bounds.utils.dim_degree_coefficients import (
    dim_degree_to_coeff_len_cache,
    dim_degree_to_exponents_cache,
)
from jnp_bounds.utils.integer_power import integer_power_helper_cache
from jnp_bounds.warp_kernels.interval_arithmetic import IntervalArithmetic
from jnp_bounds.warp_kernels.utils.task_metadata import build_grouped_tasks
from jnp_bounds.warp_kernels.utils.types import dtype_to_vec2_map

# ── Register the per-thread "post-affine state" vec type ──────────
# 16 slots × 16 fragment positions = 256 fp32 per thread. Warp's
# codegen resolves ``-> wp.vec256f`` via ``eval('vec256f')`` using
# the codegen module's globals, so we poke it in there.
POST_VEC_LEN = 16 * 16
vec256f = wp.types.vector(length=POST_VEC_LEN, dtype=wp.float32)
if not hasattr(_wp_codegen, "vec256f"):
    _wp_codegen.vec256f = vec256f
if not hasattr(wp, "vec256f"):
    wp.vec256f = vec256f


# ── geometry (same as _k_b_prime_tc_d64.py) ───────────────────────
D_IN = 64
D_OUT = 64
NUM_REAL = 4
NUM_INTV = 6
NUM_SLOTS = NUM_REAL + 2 * NUM_INTV  # 16

BATCH_PER_WARP = 8
WARPS_PER_BLOCK = 4
BLOCK_DIM = WARPS_PER_BLOCK * 32
BATCH_PER_BLOCK = WARPS_PER_BLOCK * BATCH_PER_WARP

REQUIRED_ARCH = 86


# ── TC affine native snippet ──────────────────────────────────────
# Same mma/ldmatrix logic as _k_b_prime_tc_d64.py, but instead of
# writing 3 HBM output arrays we pack the 16×16 fp32 fragments into
# a ``wp::vec_t<256, float>`` and return it.
_TC_AFFINE_SNIPPET = r"""
    // ================================================================
    // Globals + strides
    // ================================================================
    const wp::half* W_ptr    = W.data;
    const wp::half* absW_ptr = absW.data;
    const float*    b_ptr    = bias.data;
    const float*    x_real_ptr = x_real.data;
    const float*    x_lo_ptr   = x_lo.data;
    const float*    x_hi_ptr   = x_hi.data;

    const int xr_slot_stride  = x_real.strides[0] / (int)sizeof(float);
    const int xr_b_stride     = x_real.strides[1] / (int)sizeof(float);
    const int xi_slot_stride  = x_lo.strides[0]   / (int)sizeof(float);
    const int xi_b_stride     = x_lo.strides[1]   / (int)sizeof(float);

    // ================================================================
    // Shared memory (~20 KB per block)
    // ================================================================
    __shared__ __align__(16) wp::half smem_W[64 * 64];
    __shared__ __align__(16) wp::half smem_absW[64 * 64];
    __shared__ __align__(16) float    smem_bias[64];
    __shared__ __align__(16) wp::half smem_x[4 * 64 * 8];

    const int t       = threadIdx.x;
    const int warp_id = t / 32;
    const int lane    = t % 32;
    const int batch_base = blockIdx.x * 32 + warp_id * 8;

    // ---- Cooperative weight load ----
    #pragma unroll
    for (int i = 0; i < 32; i++) {
        const int idx = i * 128 + t;
        smem_W[idx]    = W_ptr[idx];
        smem_absW[idx] = absW_ptr[idx];
    }
    if (t < 64) smem_bias[t] = b_ptr[t];
    __syncthreads();

    wp::half* z_smem = smem_x + warp_id * 64 * 8;

    // Output: 16 slots × 16 fragment positions per thread, packed row-major
    //   post[slot * 16 + frag_pos] = fragment value
    wp::vec_t<256, wp::float32> post;

    // Helper macro: run one slot's matmul, storing c0..c3 of each M-tile
    //   into post[slot_idx * 16 + m_tile*4 + 0..3]
    #define RUN_SLOT(slot_idx, w_base, add_bias_flag)                           \
        do {                                                                    \
            for (int m_tile = 0; m_tile < 4; m_tile++) {                        \
                const int m_base = m_tile * 16;                                 \
                float c0, c1, c2, c3;                                           \
                if (add_bias_flag) {                                            \
                    const float bv_r0 = smem_bias[m_base + lane / 4];           \
                    const float bv_r1 = smem_bias[m_base + lane / 4 + 8];       \
                    c0 = bv_r0; c1 = bv_r0; c2 = bv_r1; c3 = bv_r1;             \
                } else {                                                        \
                    c0 = 0.0f; c1 = 0.0f; c2 = 0.0f; c3 = 0.0f;                 \
                }                                                               \
                for (int k_tile = 0; k_tile < 4; k_tile++) {                    \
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
                            + (m_base + row_in_sub + row_off) * 64              \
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
                post[(slot_idx) * 16 + m_tile*4 + 0] = c0;                      \
                post[(slot_idx) * 16 + m_tile*4 + 1] = c1;                      \
                post[(slot_idx) * 16 + m_tile*4 + 2] = c2;                      \
                post[(slot_idx) * 16 + m_tile*4 + 3] = c3;                      \
            }                                                                   \
        } while(0)

    // Stage an input tile (row-major (d_in, B) converted from (B, d_in) in HBM)
    #define STAGE_SLOT_FROM(xsp, b_str, transform)                              \
        do {                                                                    \
            for (int rc = 0; rc < 2; rc++) {                                    \
                const int row = rc * 32 + lane;                                 \
                for (int col = 0; col < 8; col++) {                             \
                    const int b_idx = batch_base + col;                         \
                    float v_f32 = 0.0f;                                         \
                    if (b_idx < batch_size) {                                   \
                        v_f32 = transform;                                      \
                    }                                                           \
                    z_smem[row * 8 + col] = wp::half(v_f32);                    \
                }                                                               \
            }                                                                   \
            __syncwarp();                                                       \
        } while(0)

    // Phase 1: 4 real slots via W (bias on slot 0)
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        const float* xsp = x_real_ptr + s * xr_slot_stride;
        STAGE_SLOT_FROM(xsp, xr_b_stride, (xsp[b_idx * xr_b_stride + row]));
        RUN_SLOT(s, smem_W, (s == 0));
    }

    // Phase 2: 6 center slots via W (x_c = (x_lo + x_hi) / 2)
    #pragma unroll
    for (int s = 0; s < 6; s++) {
        const float* xlo_sp = x_lo_ptr + s * xi_slot_stride;
        const float* xhi_sp = x_hi_ptr + s * xi_slot_stride;
        for (int rc = 0; rc < 2; rc++) {
            const int row = rc * 32 + lane;
            for (int col = 0; col < 8; col++) {
                const int b_idx = batch_base + col;
                float v = 0.0f;
                if (b_idx < batch_size) {
                    const float lo_v = xlo_sp[b_idx * xi_b_stride + row];
                    const float hi_v = xhi_sp[b_idx * xi_b_stride + row];
                    v = (lo_v + hi_v) * 0.5f;
                }
                z_smem[row * 8 + col] = wp::half(v);
            }
        }
        __syncwarp();
        RUN_SLOT(4 + s, smem_W, false);
    }

    // Phase 3: 6 half-width slots via |W| (x_hw = (x_hi - x_lo) / 2)
    #pragma unroll
    for (int s = 0; s < 6; s++) {
        const float* xlo_sp = x_lo_ptr + s * xi_slot_stride;
        const float* xhi_sp = x_hi_ptr + s * xi_slot_stride;
        for (int rc = 0; rc < 2; rc++) {
            const int row = rc * 32 + lane;
            for (int col = 0; col < 8; col++) {
                const int b_idx = batch_base + col;
                float v = 0.0f;
                if (b_idx < batch_size) {
                    const float lo_v = xlo_sp[b_idx * xi_b_stride + row];
                    const float hi_v = xhi_sp[b_idx * xi_b_stride + row];
                    v = (hi_v - lo_v) * 0.5f;
                }
                z_smem[row * 8 + col] = wp::half(v);
            }
        }
        __syncwarp();
        RUN_SLOT(10 + s, smem_absW, false);
    }

    #undef RUN_SLOT
    #undef STAGE_SLOT_FROM

    return post;
"""


def build_fused_k_b_prime_tc_single(
    batch_size: int,
    function_index: int,
    jnp_dtype=jnp.float32,
    dim: int = 3,
):
    """Build and return a single-kernel fused K_B' TC kernel + Python
    launch wrapper.

    Hardcoded: d_in=d_out=64, fp16 mma + fp32 accum.

    Returns a ``(launcher_fn, kernel, native_fn)`` tuple — the launcher
    takes (W, absW, bias, x_real, x_lo, x_hi, tr_lo, tr_hi, out_real,
    out_lo, out_hi, batch_size) as Warp arrays.
    """
    assert jnp_dtype == jnp.float32, "prototype hardcoded to fp32 accumulator"
    assert dim == 3, "prototype hardcoded to dim=3"
    wp_dtype = wp.float32
    interval_t = dtype_to_vec2_map[wp_dtype]

    num_real = dim_degree_to_coeff_len_cache[(dim, 1)]
    num_total = dim_degree_to_coeff_len_cache[(dim, 2)]
    num_intv = num_total - num_real
    assert (num_real, num_intv) == (NUM_REAL, NUM_INTV), (
        "dim/degree mismatch for hardcoded TC kernel"
    )

    # --- Metadata for composition (copied from SIMT factory) ---
    k_vec_all, _, inv_idx, mc_all = integer_power_helper_cache.static[(dim, 2, 2)]
    _, factored_rules = degree_reduction_cache.static[(dim, 4, 2)]
    py_cast = float
    (task_target_indices, task_tr_exponents_flat, task_multinomial_coeffs,
     task_inner_exponents_flat, task_start_offsets,
     ) = build_grouped_tasks(k_vec_all, inv_idx, mc_all, factored_rules,
                             num_real, num_total, dim, py_cast)
    NUM_TASKS = len(task_target_indices)
    INNER_COEFF_LEN_MINUS_1 = num_total - 1

    real_vec_t = wp.types.vector(length=num_real, dtype=wp_dtype)
    intv_vec_t = wp.types.vector(length=num_intv * 2, dtype=wp_dtype)
    tr_vector_t = wp.types.vector(length=2 * dim, dtype=wp_dtype)

    ia = IntervalArithmetic(wp_dtype)
    interval_mul_si = ia.mul_si
    interval_mul_ii = ia.mul_ii
    interval_square_i = ia.square_i

    exponents_raw = dim_degree_to_exponents_cache.static[(dim, 2)][0]
    deg2_exponents = exponents_raw[num_real:]

    from jnp_bounds.warp_kernels.enclosures.elementwise_enclosures import (
        get_elementwise_enclosures,
    )
    enclosure_registry = get_elementwise_enclosures(wp_dtype, degree=2)
    if function_index not in enclosure_registry:
        raise ValueError(f"Unsupported function index: {function_index}")
    target_fn = enclosure_registry[function_index]

    # ---- @wp.func compose helpers (same as SIMT K_B) ----
    @wp.func
    def eval_inner_poly_tr(
        tr_bases: tr_vector_t,
        inner_coeffs_real: real_vec_t,
        inner_coeffs_intv: intv_vec_t,
    ) -> wp.vec2:
        acc_l = inner_coeffs_real[0]
        acc_u = inner_coeffs_real[0]
        for d in range(wp.static(dim)):
            c = inner_coeffs_real[wp.static(d + 1)]
            z_l = tr_bases[wp.static(2 * d)]
            z_u = tr_bases[wp.static(2 * d + 1)]
            v1, v2 = c * z_l, c * z_u
            acc_l += wp.min(v1, v2)
            acc_u += wp.max(v1, v2)
        for i in range(wp.static(NUM_INTV)):
            c_l = inner_coeffs_intv[wp.static(2 * i)]
            c_u = inner_coeffs_intv[wp.static(2 * i + 1)]
            c_intv = interval_t(c_l, c_u)
            term_val = interval_t(wp_dtype(1), wp_dtype(1))
            for d in range(wp.static(dim)):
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

    # ---- Native TC affine: returns wp.vec256f (per-thread post-affine) ----
    @wp.func_native(_TC_AFFINE_SNIPPET)
    def _tc_affine(
        W:      wp.array2d(dtype=wp.float16),
        absW:   wp.array2d(dtype=wp.float16),
        bias:   wp.array1d(dtype=wp.float32),
        x_real: wp.array3d(dtype=wp.float32),
        x_lo:   wp.array3d(dtype=wp.float32),
        x_hi:   wp.array3d(dtype=wp.float32),
        batch_size: int,
        tid: int,
    ) -> wp.vec256f:
        ...

    # ---- Main kernel: affine + compose in one launch ----
    @wp.kernel(enable_backward=False)
    def fused_k_b_prime_tc_single_kernel(
        W:        wp.array2d(dtype=wp.float16),
        absW:     wp.array2d(dtype=wp.float16),
        bias:     wp.array1d(dtype=wp.float32),
        x_real:   wp.array3d(dtype=wp.float32),
        x_lo:     wp.array3d(dtype=wp.float32),
        x_hi:     wp.array3d(dtype=wp.float32),
        tr_lower: wp.array1d(dtype=wp.float32),
        tr_upper: wp.array1d(dtype=wp.float32),
        out_real: wp.array3d(dtype=wp.float32),
        out_lo:   wp.array3d(dtype=wp.float32),
        out_hi:   wp.array3d(dtype=wp.float32),
        batch_size: int,
    ):
        tid = wp.tid()

        # Recover this thread's (lane, warp_id, block_id) from tid.
        # Launch geometry: grid=ceil(batch/32), block_dim=128 = 4 warps × 32.
        block_id = tid / wp.static(BLOCK_DIM)
        t_in_block = tid % wp.static(BLOCK_DIM)
        warp_id = t_in_block / wp.static(32)
        lane = t_in_block % wp.static(32)
        batch_base = block_id * wp.static(BATCH_PER_BLOCK) + warp_id * wp.static(BATCH_PER_WARP)

        # --- Phase 1: TC affine, returns per-thread 256 fp32 ---
        post = _tc_affine(W, absW, bias, x_real, x_lo, x_hi, batch_size, tid)

        # --- Phase 2: per-thread compose over 16 fragment positions ---
        tr_bases = tr_vector_t()
        for d in range(wp.static(dim)):
            tr_bases[wp.static(2 * d)] = tr_lower[wp.static(d)]
            tr_bases[wp.static(2 * d + 1)] = tr_upper[wp.static(d)]

        # Each thread owns 4 M-tiles × 4 fragment positions = 16 (b_idx, j)
        # output cells.  Fragment-to-output mapping mirrors the mma.sync
        # output layout (see RUN_SLOT + the M3 WRITE_FRAG macro for details):
        #   m_tile       ∈ 0..3
        #   local_pos    ∈ 0..3  (c0, c1, c2, c3)
        #     row_offset = 0 if local_pos < 2 else 8
        #     col_offset = local_pos % 2
        #   frag_pos = m_tile * 4 + local_pos
        #   j     = m_tile*16 + lane/4 + row_offset
        #   b_idx = batch_base + 2*(lane % 4) + col_offset
        for m_tile in range(wp.static(4)):
            m_base = m_tile * wp.static(16)
            r0 = m_base + lane / wp.static(4)
            r1 = r0 + wp.static(8)
            col0 = batch_base + wp.static(2) * (lane % wp.static(4))
            col1 = col0 + wp.static(1)

            for local_pos in range(wp.static(4)):
                frag_pos = m_tile * wp.static(4) + local_pos
                if local_pos == wp.static(0) or local_pos == wp.static(2):
                    b_idx_cur = col0
                else:
                    b_idx_cur = col1
                if local_pos == wp.static(0) or local_pos == wp.static(1):
                    j_cur = r0
                else:
                    j_cur = r1

                if b_idx_cur < batch_size:
                    # Gather 4 real + 6 center + 6 hw for this fragment position
                    inner_real = real_vec_t()
                    for s in range(wp.static(NUM_REAL)):
                        inner_real[wp.static(s)] = post[wp.static(s) * wp.static(16) + frag_pos]

                    inner_intv = intv_vec_t()
                    for s in range(wp.static(NUM_INTV)):
                        c_val  = post[wp.static(NUM_REAL + s) * wp.static(16) + frag_pos]
                        hw_val = post[wp.static(NUM_REAL + NUM_INTV + s) * wp.static(16) + frag_pos]
                        inner_intv[wp.static(2 * s)]     = c_val - hw_val
                        inner_intv[wp.static(2 * s + 1)] = c_val + hw_val

                    # arg_range over the trust region
                    arg_range_intv = eval_inner_poly_tr(
                        tr_bases, inner_real, inner_intv,
                    )
                    arg_l = arg_range_intv[0]
                    arg_u = arg_range_intv[1]
                    x0 = inner_real[0]

                    # Primitive enclosure
                    enc = target_fn(x0, arg_l, arg_u)
                    p0_outer = enc.p0
                    p1_outer = enc.p1
                    p2_outer = interval_t(enc.p2_l, enc.p2_u)

                    # Zero the constant term for multinomial compose
                    inner_real[0] = wp_dtype(0)

                    # Real output coeffs: degree 0 = p0, degree 1 = p1 × inner_real[1:]
                    result_real = real_vec_t()
                    result_real[0] = p0_outer
                    for i in range(wp.static(1), wp.static(NUM_REAL)):
                        result_real[wp.static(i)] = p1_outer * inner_real[wp.static(i)]

                    # Degree-1 × p1 contribution to interval output
                    result_intv = intv_vec_t()
                    for i in range(wp.static(NUM_INTV)):
                        l = inner_intv[wp.static(2 * i)]
                        u = inner_intv[wp.static(2 * i + 1)]
                        v1, v2 = p1_outer * l, p1_outer * u
                        result_intv[wp.static(2 * i)]     = wp.min(v1, v2)
                        result_intv[wp.static(2 * i + 1)] = wp.max(v1, v2)

                    # Multinomial expansion of the degree-2 residual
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
                                    if wp.static(base_idx < NUM_REAL):
                                        val_real = inner_real[wp.static(base_idx)]
                                        prod_enclosure = interval_mul_si(
                                            val_real if wp.static(exp == 1)
                                            else val_real * val_real,
                                            prod_enclosure,
                                        )
                                    else:
                                        mapped_idx = wp.static(base_idx - NUM_REAL)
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

                        for d in range(wp.static(dim)):
                            z_exp = wp.static(task_tr_exponents_flat[t_ * dim + d])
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

                    # Write output
                    for k in range(wp.static(NUM_REAL)):
                        out_real[wp.static(k), b_idx_cur, j_cur] = result_real[wp.static(k)]
                    for k in range(wp.static(NUM_INTV)):
                        out_lo[wp.static(k), b_idx_cur, j_cur] = result_intv[wp.static(2 * k)]
                        out_hi[wp.static(k), b_idx_cur, j_cur] = result_intv[wp.static(2 * k + 1)]

    def launcher(W, absW, bias, x_real, x_lo, x_hi, tr_lo, tr_hi,
                 out_real, out_lo, out_hi, batch: int):
        dev = wp.get_device()
        if not dev.is_cuda or dev.arch != REQUIRED_ARCH:
            raise RuntimeError(
                f"fused_k_b_prime_tc_single requires sm_{REQUIRED_ARCH}; got {dev}"
            )
        launch_dim = ((batch + BATCH_PER_BLOCK - 1) // BATCH_PER_BLOCK) * BLOCK_DIM
        wp.launch(
            fused_k_b_prime_tc_single_kernel,
            dim=[launch_dim],
            inputs=[W, absW, bias, x_real, x_lo, x_hi, tr_lo, tr_hi,
                    out_real, out_lo, out_hi, batch],
            block_dim=BLOCK_DIM,
        )

    return launcher, fused_k_b_prime_tc_single_kernel, _tc_affine
