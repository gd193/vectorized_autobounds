"""M4-equivalent validity sampler for the full 4-layer TC MLP.

Setup:
    - Build random 3→64→64→64→1 MLP.
    - Run full TC forward to get output enclosure E(δ) for each batch.
    - For many random δ in the trust region, evaluate the actual MLP at
      x0 + δ and check that the output lies in [E_lo(δ), E_hi(δ)].

Zero violations under fp32 SIMT; fp16 TC is expected to have ULP-noise
violations whose magnitude floor we quantify here.
"""

import math
from typing import NamedTuple

import numpy as np
import jax
import jax.numpy as jnp
import warp as wp

from jnp_bounds.interval_arithmetic import Interval
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_exponents_cache
from jnp_bounds.warp_kernels.fused_neural_field_tc.neural_field_forward_tc import (
    fused_taylor_bounds_neural_field_tc,
    prepare_weights,
    D_HIDDEN,
)

DIM = 3


class Params(NamedTuple):
    w1: jnp.ndarray
    b1: jnp.ndarray
    w2: jnp.ndarray
    b2: jnp.ndarray
    w3: jnp.ndarray
    b3: jnp.ndarray
    w4: jnp.ndarray
    b4: jnp.ndarray


def _build_params(seed: int, d_out: int = 1):
    d_in = 3
    d_hid = D_HIDDEN
    key = jax.random.PRNGKey(seed)
    keys = jax.random.split(key, 10)
    b_in  = 1.0 / math.sqrt(d_in)
    b_hid = 1.0 / math.sqrt(d_hid)
    return Params(
        w1=jax.random.uniform(keys[0], (d_in, d_hid), jnp.float32, -b_in, b_in),
        b1=jax.random.uniform(keys[1], (d_hid,), jnp.float32, -b_hid, b_hid),
        w2=jax.random.uniform(keys[2], (d_hid, d_hid), jnp.float32, -b_hid, b_hid),
        b2=jax.random.uniform(keys[3], (d_hid,), jnp.float32, -b_hid, b_hid),
        w3=jax.random.uniform(keys[4], (d_hid, d_hid), jnp.float32, -b_hid, b_hid),
        b3=jax.random.uniform(keys[5], (d_hid,), jnp.float32, -b_hid, b_hid),
        w4=jax.random.uniform(keys[6], (d_hid, d_out), jnp.float32, -b_hid, b_hid),
        b4=jax.random.uniform(keys[7], (d_out,), jnp.float32, -1.0, 1.0),
    )


def _net(params, x):
    x = x @ params.w1 + params.b1
    x = jax.nn.swish(x)
    x = x @ params.w2 + params.b2
    x = jax.nn.swish(x)
    x = x @ params.w3 + params.b3
    x = jax.nn.swish(x)
    x = x @ params.w4 + params.b4
    return x


def _eval_enclosure(enc, delta_samples):
    """Evaluate a degree-2 enclosure at delta samples.

    enc: MixedIntervalPolynomial with real shape (num_real, B, d_out),
         intv shape (num_intv, B, d_out).
    delta_samples: (S, dim) numpy array.

    Returns lo, hi each of shape (B, d_out, S).
    """
    exps = np.asarray(dim_degree_to_exponents_cache.static[(DIM, 2)][0])
    num_real = (DIM + 1)
    mono = np.prod(
        np.power(delta_samples[None, :, :], exps[:, None, :]), axis=-1
    )  # (num_coeffs, S)

    real = np.asarray(enc.real_coeffs)
    lo = np.asarray(enc.interval_coeffs.lower)
    hi = np.asarray(enc.interval_coeffs.upper)

    P = np.einsum("kbd,ks->bds", real, mono[:num_real])
    intv_terms = mono[num_real:]
    wlo = lo[..., None] * intv_terms[:, None, None, :]
    whi = hi[..., None] * intv_terms[:, None, None, :]
    I_lo = np.minimum(wlo, whi).sum(axis=0)
    I_hi = np.maximum(wlo, whi).sum(axis=0)
    return P + I_lo, P + I_hi


def run_trial(batch: int, n_delta_samples: int, seed: int):
    params = _build_params(seed)
    w = prepare_weights(params)

    rng = np.random.default_rng(seed + 1)
    x0 = rng.uniform(-1.0, 1.0, size=(batch, DIM)).astype(np.float32)
    tr_rad = rng.uniform(0.1, 0.6, size=(DIM,)).astype(np.float32)
    tr_lo  = -tr_rad
    tr_hi  = +tr_rad
    trust_region = Interval(
        lower=jnp.asarray(tr_lo),
        upper=jnp.asarray(tr_hi),
    )

    enc = fused_taylor_bounds_neural_field_tc(
        w, x0, trust_region, batch_size=batch,
    )
    jax.block_until_ready((enc.real_coeffs,
                           enc.interval_coeffs.lower,
                           enc.interval_coeffs.upper))

    # Sample δ in the trust region and evaluate true MLP output
    delta = rng.uniform(tr_lo, tr_hi, size=(n_delta_samples, DIM)).astype(np.float32)
    x_all = x0[:, None, :] + delta[None, :, :]   # (B, S, dim)
    y_true_fn = jax.jit(jax.vmap(jax.vmap(lambda x: _net(params, x))))
    y_true = np.asarray(y_true_fn(jnp.asarray(x_all)))    # (B, S, d_out)
    y_true = np.moveaxis(y_true, 1, -1)                    # (B, d_out, S)

    E_lo, E_hi = _eval_enclosure(enc, delta)

    below = np.maximum(E_lo - y_true, 0.0)
    above = np.maximum(y_true - E_hi, 0.0)
    return (
        float(below.max()), float(above.max()),
        int((below > 1e-6).sum()), int((above > 1e-6).sum()),
        y_true.size,
    )


def run(total_samples: int = 4000, batch: int = 32):
    n_trials = 5
    S = max(1, total_samples // (n_trials * batch))
    print(f"Full-pipeline validity: {n_trials} trials × batch={batch} × "
          f"{S} deltas = {n_trials * batch * S} total samples")
    print("-" * 72)
    agg_b = agg_a = 0.0
    nb = na = ntot = 0
    for t in range(n_trials):
        mb, ma, cb, ca, N = run_trial(batch, S, t * 7 + 17)
        agg_b = max(agg_b, mb); agg_a = max(agg_a, ma)
        nb += cb; na += ca; ntot += N
        print(f"  trial {t}: max below={mb:.3e}  above={ma:.3e}  "
              f"viol: {cb}/{N}+{ca}/{N}")
    print("-" * 72)
    print(f"AGG: max below={agg_b:.3e}  above={agg_a:.3e}  "
          f"total violations: {nb}+{na}/{ntot}")
    return agg_b, agg_a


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
    reason="neural_field_forward_tc kernel hardcoded to sm_86 (Ampere "
           f"GA102); current arch=sm_{_current_gpu_arch()}",
)


@pytest.mark.slow
def test_neural_field_tc_full_validity_envelope():
    """M4 full-pipeline sampler: TC enclosure ⊇ true MLP at sampled δ
    (within the 1e-4 convention from `test_fused_neural_field.py`).

    Random 3→64→64→64→1 swish MLP, random trust region, batch=32, 5
    trials. The TC pipeline uses fp16 mma so a strict floor of 0 is
    not achievable; the gate is the ULP envelope used elsewhere in the
    project.
    """
    wp.init()
    max_below, max_above = run(total_samples=4000, batch=32)
    assert max_below <= 1e-4, (
        f"TC enclosure lo > truth by {max_below:.3e} (>1e-4 envelope)"
    )
    assert max_above <= 1e-4, (
        f"TC enclosure hi < truth by {max_above:.3e} (>1e-4 envelope)"
    )


if __name__ == "__main__":
    wp.init()
    mb, ma = run(total_samples=4000, batch=32)
    print(f"(gate: max magnitudes ≤ 1e-4 per test_fused_neural_field.py convention)")
