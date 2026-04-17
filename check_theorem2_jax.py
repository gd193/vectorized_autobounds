"""Check overlap between Theorem 2 failure region and JAX invalidity for gelu deg2.
Run from repo root with: PYTHONPATH=src CUDA_VISIBLE_DEVICES=2 python check_theorem2_jax.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")

import numpy as np
from scipy.special import erf

# Import test infrastructure
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
    "src/jnp_bounds/warp_kernels/enclosures"))
from test_enclosures_unified import (
    get_jax_coeffs_deg2, check_validity_per_case, DOMAINS,
)
from jnp_bounds.elementwise_functions import GELU
import jax.numpy as jnp

GHE = 2.0

def _np_gelu(x):
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))

func_id = GELU.derivative_id(0)

for dtype_str, jnp_dtype, np_dtype, thresh in [
    ("float32", jnp.float32, np.float32, 1e-4),
    ("float64", jnp.float64, np.float64, 1e-9),
]:
    rng = np.random.default_rng(seed=42)
    n = 5000
    x0    = rng.uniform(-3.0, 3.0, n).astype(np_dtype)
    width = rng.uniform(0.01, 1.5, n).astype(np_dtype)
    arg_l = x0 - width
    arg_u = x0 + width

    # Theorem 2 valid: interval within [-GHE, GHE]
    t2_valid = (arg_l >= -GHE) & (arg_u <= GHE)
    t2_fail  = ~t2_valid

    # JAX enclosures
    jax_rand = get_jax_coeffs_deg2(func_id, x0, arg_l, arg_u, jnp_dtype)

    # Per-case JAX validity (pad to 5 columns like test expects)
    jax_padded = np.column_stack([jax_rand, np.zeros((n, 1), dtype=np_dtype)])
    jax_viol_per = check_validity_per_case("gelu", x0, arg_l, arg_u, jax_padded, 2)

    jax_valid   = jax_viol_per <= thresh
    jax_invalid = ~jax_valid

    # Cross-tabulate
    n_t2_valid = int(t2_valid.sum())
    n_t2_fail  = int(t2_fail.sum())
    n_jax_valid = int(jax_valid.sum())
    n_jax_invalid = int(jax_invalid.sum())

    t2_fail_jax_invalid = int((t2_fail & jax_invalid).sum())
    t2_fail_jax_valid   = int((t2_fail & jax_valid).sum())
    t2_valid_jax_invalid = int((t2_valid & jax_invalid).sum())
    t2_valid_jax_valid   = int((t2_valid & jax_valid).sum())

    print(f"\n=== {dtype_str} (thresh={thresh:.0e}) ===")
    print(f"Total: {n}")
    print(f"Theorem 2 valid (interval in [-2,2]): {n_t2_valid} ({100*n_t2_valid/n:.1f}%)")
    print(f"Theorem 2 fails (extends past +/-2):  {n_t2_fail} ({100*n_t2_fail/n:.1f}%)")
    print(f"JAX valid:   {n_jax_valid} ({100*n_jax_valid/n:.1f}%)")
    print(f"JAX invalid: {n_jax_invalid} ({100*n_jax_invalid/n:.1f}%)")
    print()
    print(f"Cross-tabulation:")
    print(f"  T2 valid  + JAX valid:   {t2_valid_jax_valid:5d}")
    print(f"  T2 valid  + JAX invalid: {t2_valid_jax_invalid:5d}  (unexpected if T2 proof is tight)")
    print(f"  T2 fails  + JAX valid:   {t2_fail_jax_valid:5d}  (would use Lagrange, counted as looser)")
    print(f"  T2 fails  + JAX invalid: {t2_fail_jax_invalid:5d}  (filtered out)")
    print()
    print(f"Key: T2 fails AND JAX valid = {t2_fail_jax_valid}")
    print(f"  1% threshold allows: {int(0.01 * n_jax_valid)}")
    print(f"  Would pass tightness: {'YES' if t2_fail_jax_valid <= int(0.01*n_jax_valid) else 'NO'}")
