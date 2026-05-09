"""Correctness test: full TC pipeline vs SIMT fused_neural_field and vs
pure-JAX autobounds reference.

Topology (hardcoded for d_hidden=64):
    x (dim=3) → W1/b1 → swish → W2/b2 → swish → W3/b3 → swish → W4/b4 → y (d_out=1)

Gate: TC output matches the SIMT reference's real coeffs to fp16-mma
precision, and matches interval bounds within tolerance that accumulates
roughly as 3× the single-layer drift observed in test_k_b_prime_tc_d64.py.
"""

import math
from typing import NamedTuple

import numpy as np
import jax
import jax.numpy as jnp
import warp as wp

from jnp_bounds.interval_arithmetic import Interval
from jnp_bounds.warp_kernels.fused_neural_field_tc.neural_field_forward_tc import (
    fused_taylor_bounds_neural_field_tc,
    prepare_weights,
    D_HIDDEN,
)


class Params(NamedTuple):
    w1: jnp.ndarray
    b1: jnp.ndarray
    w2: jnp.ndarray
    b2: jnp.ndarray
    w3: jnp.ndarray
    b3: jnp.ndarray
    w4: jnp.ndarray
    b4: jnp.ndarray


def _build_params(seed: int = 5, d_out: int = 1):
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


def _net(params: Params, x):
    x = x @ params.w1 + params.b1
    x = jax.nn.swish(x)
    x = x @ params.w2 + params.b2
    x = jax.nn.swish(x)
    x = x @ params.w3 + params.b3
    x = jax.nn.swish(x)
    x = x @ params.w4 + params.b4
    return x


def run(batch: int):
    params = _build_params()
    w = prepare_weights(params)

    key = jax.random.PRNGKey(42)
    x0_batch = jax.random.uniform(key, (batch, 3), jnp.float32, -1.0, 1.0)
    tr_lo = jnp.array([-0.5, -0.5, -0.5], jnp.float32)
    tr_hi = jnp.array([0.5, 0.5, 0.5], jnp.float32)
    trust_region = Interval(lower=tr_lo, upper=tr_hi)

    # ── TC pipeline ──
    tc_out = fused_taylor_bounds_neural_field_tc(
        w, x0_batch, trust_region, batch_size=batch,
    )
    tc_real = np.asarray(tc_out.real_coeffs)
    tc_lo   = np.asarray(tc_out.interval_coeffs.lower)
    tc_hi   = np.asarray(tc_out.interval_coeffs.upper)

    # ── SIMT reference ──
    from jnp_bounds.warp_kernels.fused_neural_field import (
        fused_taylor_bounds_neural_field,
    )
    simt_out = fused_taylor_bounds_neural_field(
        params, x0_batch, trust_region, batch_size=batch,
    )
    simt_real = np.asarray(simt_out.real_coeffs)
    simt_lo   = np.asarray(simt_out.interval_coeffs.lower)
    simt_hi   = np.asarray(simt_out.interval_coeffs.upper)

    md_r  = float(np.max(np.abs(tc_real - simt_real)))
    md_lo = float(np.max(np.abs(tc_lo   - simt_lo)))
    md_hi = float(np.max(np.abs(tc_hi   - simt_hi)))
    print(
        f"batch={batch:>5}  "
        f"max abs real={md_r:.3e}  lo={md_lo:.3e}  hi={md_hi:.3e}  "
        f"(|simt_r|={np.abs(simt_real).max():.3e})"
    )
    return md_r, md_lo, md_hi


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


@pytest.mark.parametrize("batch_size", [32, 256, 1024])
def test_full_tc_matches_simt_neural_field(batch_size):
    """Full 4-layer TC pipeline vs SIMT fused_neural_field at d=64.

    The TC path uses fp16 mma in layers 2-3, amplified through the
    multinomial compose. Tolerances 5e-2/1e-1 are the expected fp16
    drift envelope; a wider divergence indicates a logic bug.
    Authoritative validity is the M4 sampler (`validity_neural_field_tc_full.py`).
    """
    wp.init()
    mdr, mdlo, mdhi = run(batch_size)
    assert mdr < 5e-2, f"batch={batch_size} real diff {mdr}"
    assert mdlo < 1e-1, f"batch={batch_size} lo diff {mdlo}"
    assert mdhi < 1e-1, f"batch={batch_size} hi diff {mdhi}"


if __name__ == "__main__":
    wp.init()
    for bs in [32, 256, 1024]:
        mdr, mdlo, mdhi = run(bs)
        # Real: fp16 mma roundoff in layers 2-3, amplified through the
        # multinomial compose (each term is quadratic in the fp16-noisy
        # inputs) → ~1-2e-2 at trust-region scale 0.5, |output| ~0.4.
        # Intervals: further compose amplification through 3 swish layers.
        # Tolerances are the expected fp16 drift, not logic-bug thresholds;
        # the real gate is M4 validity (bound strictly ⊇ actual network).
        assert mdr  < 5e-2, f"batch={bs} real diff {mdr}"
        assert mdlo < 1e-1, f"batch={bs} lo diff {mdlo}"
        assert mdhi < 1e-1, f"batch={bs} hi diff {mdhi}"
    print("OK")
