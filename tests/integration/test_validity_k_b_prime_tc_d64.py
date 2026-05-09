"""M4 validity sampler: does the TC kernel's output enclosure actually
contain the true swish-layer output for random samples?

Setup per trial:
  - Random degree-2 polynomial P(δ) : ℝ^dim → ℝ^d_in.  Encoded as a
    MixedIntervalPolynomial with zero-width interval coeffs (so P is a
    concrete polynomial, not an uncertain enclosure).
  - Random W ∈ ℝ^{d_out × d_in}, bias ∈ ℝ^{d_out}.
  - Random trust region [tr_lo, tr_hi] ⊂ ℝ^dim.

True function:       f(δ) = swish(W @ P(δ) + bias)
TC kernel output:    E(δ) — an interval-valued polynomial
Validity condition:  f(δ) ∈ [E_lo(δ), E_hi(δ)] for all δ in the trust region

The test counts bound violations (below and above) across many samples.
Zero violations is required.

Gate: fp16 mma inputs → if any violations, switch to TF32 variant and
re-run.
"""

import numpy as np
import jax
import jax.numpy as jnp
import warp as wp

from jnp_bounds.elementwise_functions import FUNCTION_NAME_MAP
from jnp_bounds.utils.dim_degree_coefficients import (
    dim_degree_to_coeff_len_cache,
    dim_degree_to_exponents_cache,
)
from jnp_bounds.warp_kernels.fused_neural_field_tc._k_b_prime_tc_d64 import (
    launch_k_b_prime_tc_d64,
    D_IN,
    D_OUT,
    NUM_REAL,
    NUM_INTV,
)
from jnp_bounds.warp_kernels.compose_polynomials.fused_elementwise_compose_degree2 import (
    kernel_fused_elementwise_compose_degree2,
)

DIM = 3


def swish_np(x):
    return x / (1.0 + np.exp(-x))


def _monomials(delta, exps):
    """delta: (S, dim); exps: (num_coeffs, dim). Returns (num_coeffs, S)."""
    return np.prod(np.power(delta[None, :, :], exps[:, None, :]), axis=-1)


def run_trial_simt(batch: int, n_delta_samples: int, seed: int):
    """SIMT K_B baseline with the same trial setup. fp32 everywhere —
    used to separate fp16-mma error from the base algorithmic tightness
    of the SIMT K_B kernel.
    """
    from jnp_bounds.warp_kernels.fused_neural_field.fused_affine_compose_degree2 import (
        build_fused_affine_compose_degree2,
    )
    rng = np.random.default_rng(seed)
    tr_radius = rng.uniform(0.1, 0.6, size=(DIM,)).astype(np.float32)
    tr_lo = -tr_radius
    tr_hi = +tr_radius
    x_real = (rng.standard_normal((NUM_REAL, batch, D_IN)) * 0.1).astype(np.float32)
    x_deg2 = (rng.standard_normal((NUM_INTV, batch, D_IN)) * 0.05).astype(np.float32)
    x_lo = x_deg2.copy()
    x_hi = x_deg2.copy()
    W_f32 = (rng.standard_normal((D_OUT, D_IN)) * 0.1).astype(np.float32)
    bias = (rng.standard_normal((D_OUT,)) * 0.01).astype(np.float32)

    kernel = build_fused_affine_compose_degree2(
        batch_size=batch, d_in=D_IN, d_out=D_OUT,
        jnp_dtype=jnp.float32, dim=DIM,
        function_index=FUNCTION_NAME_MAP["swish"],
        return_jax_ffi_flag=True,
    )
    out_r_init  = jnp.zeros((NUM_REAL, batch, D_OUT), jnp.float32)
    out_lo_init = jnp.zeros((NUM_INTV, batch, D_OUT), jnp.float32)
    out_hi_init = jnp.zeros((NUM_INTV, batch, D_OUT), jnp.float32)
    out_r, out_lo, out_hi = kernel(
        jnp.asarray(x_real), jnp.asarray(x_lo), jnp.asarray(x_hi),
        jnp.asarray(W_f32.T), jnp.asarray(np.abs(W_f32).T),
        jnp.asarray(bias),
        jnp.asarray(tr_lo), jnp.asarray(tr_hi), D_IN,
        out_r_init, out_lo_init, out_hi_init,
    )
    E_real = np.asarray(out_r)
    E_lo = np.asarray(out_lo)
    E_hi = np.asarray(out_hi)

    delta = rng.uniform(tr_lo, tr_hi, size=(n_delta_samples, DIM)).astype(np.float32)
    exps_all = np.asarray(dim_degree_to_exponents_cache.static[(DIM, 2)][0])
    mono = _monomials(delta, exps_all)
    x_all = np.concatenate([x_real, x_deg2], axis=0)
    P_delta = np.einsum("mbi,ms->bis", x_all, mono)
    y_true = swish_np(np.einsum("ji,bis->bjs", W_f32, P_delta) + bias[None, :, None])

    R = np.einsum("kbj,ks->bjs", E_real, mono[:NUM_REAL])
    wlo = E_lo[..., None] * mono[NUM_REAL:, None, None, :]
    whi = E_hi[..., None] * mono[NUM_REAL:, None, None, :]
    I_lo = np.minimum(wlo, whi).sum(axis=0)
    I_hi = np.maximum(wlo, whi).sum(axis=0)
    below = np.maximum(R + I_lo - y_true, 0.0)
    above = np.maximum(y_true - (R + I_hi), 0.0)
    return float(below.max()), float(above.max()), int((below > 1e-6).sum()), int((above > 1e-6).sum()), y_true.size


def run_trial(batch: int, n_delta_samples: int, seed: int):
    rng = np.random.default_rng(seed)

    # Trust region (symmetric-ish around 0)
    tr_radius = rng.uniform(0.1, 0.6, size=(DIM,)).astype(np.float32)
    tr_lo = -tr_radius
    tr_hi = +tr_radius

    # Random poly P(δ): we encode as a MixedIntervalPolynomial with
    #   real_coeffs = random, interval_coeffs with lo = hi = random
    # → P is a *concrete* polynomial (zero interval width), but the
    # kernel path treats it as a degree-2 enclosure.
    x_real = (rng.standard_normal((NUM_REAL, batch, D_IN)) * 0.1).astype(np.float32)
    x_deg2 = (rng.standard_normal((NUM_INTV, batch, D_IN)) * 0.05).astype(np.float32)
    x_lo = x_deg2.copy()
    x_hi = x_deg2.copy()

    # W, bias
    W_f32 = (rng.standard_normal((D_OUT, D_IN)) * 0.1).astype(np.float32)
    W_f16 = W_f32.astype(np.float16)
    absW_f16 = np.abs(W_f16)
    bias = (rng.standard_normal((D_OUT,)) * 0.01).astype(np.float32)

    # ── Run TC affine + compose chain ───────────────────────────────
    W_wp    = wp.array(W_f16, dtype=wp.float16)
    absW_wp = wp.array(absW_f16, dtype=wp.float16)
    b_wp    = wp.array(bias, dtype=wp.float32)
    xr_wp   = wp.array(x_real, dtype=wp.float32)
    xlo_wp  = wp.array(x_lo, dtype=wp.float32)
    xhi_wp  = wp.array(x_hi, dtype=wp.float32)
    out_r_wp  = wp.zeros((NUM_REAL, batch, D_OUT), dtype=wp.float32)
    out_lo_wp = wp.zeros((NUM_INTV, batch, D_OUT), dtype=wp.float32)
    out_hi_wp = wp.zeros((NUM_INTV, batch, D_OUT), dtype=wp.float32)

    launch_k_b_prime_tc_d64(
        W_wp, absW_wp, b_wp, xr_wp, xlo_wp, xhi_wp,
        out_r_wp, out_lo_wp, out_hi_wp, batch,
    )

    compose_kernel = kernel_fused_elementwise_compose_degree2(
        data_shape=(batch, D_OUT),
        jnp_dtype=jnp.float32,
        dim=DIM,
        function_index=FUNCTION_NAME_MAP["swish"],
        return_jax_ffi_flag=False,
    )
    tr_lo_wp = wp.array(tr_lo, dtype=wp.float32)
    tr_hi_wp = wp.array(tr_hi, dtype=wp.float32)
    wp.launch(
        compose_kernel,
        dim=batch * D_OUT,
        inputs=[tr_lo_wp, tr_hi_wp, out_r_wp, out_lo_wp, out_hi_wp],
    )
    wp.synchronize()

    E_real = out_r_wp.numpy()   # (4, B, d_out)
    E_lo   = out_lo_wp.numpy()  # (6, B, d_out)
    E_hi   = out_hi_wp.numpy()  # (6, B, d_out)

    # ── Sample deltas in the trust region, evaluate true f and E  ──
    delta = rng.uniform(tr_lo, tr_hi, size=(n_delta_samples, DIM)).astype(np.float32)

    exps_all = np.asarray(dim_degree_to_exponents_cache.static[(DIM, 2)][0])
    # exps_all: (10, dim), rows 0..3 = real, 4..9 = degree-2

    # Evaluate P(δ) for each batch element, each feature, each sample:
    #   P[b, i, s] = Σ_m x_all[m, b, i] * δ^exps[m]   (where x_all stacks
    #                                                  real + deg2-center)
    # Our x_deg2 is both lo and hi (zero-width), so the polynomial is
    # concrete.
    mono = _monomials(delta, exps_all)            # (10, S)
    x_all = np.concatenate([x_real, x_deg2], axis=0)   # (10, B, D_IN)
    P_delta = np.einsum("mbi,ms->bis", x_all, mono)    # (B, D_IN, S)

    # Ground truth: y = swish(W @ P(δ) + b) ∈ R^{d_out}
    y_true = swish_np(np.einsum("ji,bis->bjs", W_f32, P_delta)
                      + bias[None, :, None])        # (B, D_OUT, S)

    # Evaluate output enclosure E(δ):
    #   real part:  R[b, j, s] = Σ_{k<4} E_real[k, b, j] * mono[k, s]
    #   intv part:  for k in 0..5, [E_lo[k, b, j], E_hi[k, b, j]] * mono[num_real + k, s]
    #               (signed scalar × interval)
    R = np.einsum("kbj,ks->bjs", E_real, mono[:NUM_REAL])
    # (num_intv, B, D_OUT, S)
    wlo = E_lo[..., None] * mono[NUM_REAL:, None, None, :]
    whi = E_hi[..., None] * mono[NUM_REAL:, None, None, :]
    I_lo = np.minimum(wlo, whi).sum(axis=0)
    I_hi = np.maximum(wlo, whi).sum(axis=0)
    E_total_lo = R + I_lo   # (B, D_OUT, S)
    E_total_hi = R + I_hi

    # Violations
    below = np.maximum(E_total_lo - y_true, 0.0)
    above = np.maximum(y_true - E_total_hi, 0.0)
    max_below = float(np.max(below))
    max_above = float(np.max(above))
    n_below = int((below > 1e-6).sum())
    n_above = int((above > 1e-6).sum())
    return max_below, max_above, n_below, n_above, y_true.size


def run(total_samples: int = 4000, batch: int = 32, seed: int = 123):
    """Aggregate violations over multiple trials (each trial: batch × S
    evaluations).
    """
    n_trials = 5
    # Scale S so total evals ≈ total_samples.
    S = max(1, total_samples // (n_trials * batch))
    print(f"Validity sampler: {n_trials} trials × batch={batch} × "
          f"{S} deltas = {n_trials * batch * S} total samples")
    print("-" * 72)

    agg_below = 0.0
    agg_above = 0.0
    agg_n_below = 0
    agg_n_above = 0
    agg_total = 0
    for t in range(n_trials):
        mb, ma, nb, na, N = run_trial(batch, S, seed + t)
        agg_below = max(agg_below, mb)
        agg_above = max(agg_above, ma)
        agg_n_below += nb
        agg_n_above += na
        agg_total += N
        print(f"  trial {t}: max below={mb:.3e} above={ma:.3e}  "
              f"violations: below={nb}/{N} above={na}/{N}")
    print("-" * 72)
    print(f"AGG: max below={agg_below:.3e}  max above={agg_above:.3e}  "
          f"violation count: {agg_n_below}+{agg_n_above}/{agg_total}")
    return agg_n_below + agg_n_above


def run_simt_baseline(total_samples: int = 4000, batch: int = 32, seed: int = 123):
    n_trials = 5
    S = max(1, total_samples // (n_trials * batch))
    print("SIMT K_B baseline (fp32 everywhere):")
    agg_below = agg_above = 0.0
    ntot = 0
    nvb = nva = 0
    for t in range(n_trials):
        mb, ma, nb, na, N = run_trial_simt(batch, S, seed + t)
        agg_below = max(agg_below, mb)
        agg_above = max(agg_above, ma)
        nvb += nb; nva += na; ntot += N
    print(f"  SIMT AGG: max below={agg_below:.3e} above={agg_above:.3e}  "
          f"violations: {nvb}+{nva}/{ntot}")
    return agg_below, agg_above, nvb, nva


import pytest


def _current_gpu_arch():
    try:
        wp.init()
        dev = wp.get_device()
        return int(dev.arch) if dev.is_cuda else None
    except Exception:
        return None


pytestmark = pytest.mark.skipif(
    _current_gpu_arch() != 86,
    reason="k_b_prime_tc_d64 kernel hardcoded to sm_86 (Ampere GA102); "
           f"current arch=sm_{_current_gpu_arch()}",
)


@pytest.mark.slow
def test_k_b_prime_tc_chain_validity_against_swish_truth():
    """M4 sampler: TC affine + compose enclosure ⊇ swish(W·P(δ)+b) at sampled δ.

    Random degree-2 polynomial P, random W/bias, random trust region.
    Across 5 trials × batch=32 × ≥1 δ samples, the kernel's bound must
    enclose the true swish output at every sampled δ.

    The ``1e-6`` violation threshold inside ``run_trial`` is the same as
    the project's `test_fused_neural_field.py`; the gate here is "zero
    violations" (any positive count = bound shrinks below truth).
    """
    wp.init()
    n_violations = run(total_samples=4000, batch=32)
    assert n_violations == 0, (
        f"TC affine+compose enclosure violated by {n_violations} samples "
        "— the bound shrinks below the true swish output somewhere"
    )


if __name__ == "__main__":
    wp.init()
    run_simt_baseline(total_samples=4000, batch=32)
    print()
    _ = run(total_samples=4000, batch=32)
    print("(gate: max below/above magnitudes < 1e-4 — "
          "the tolerance used in testing_notebooks/test_fused_neural_field.py)")
