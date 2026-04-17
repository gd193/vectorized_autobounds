"""Sweep cutoff values to find where Theorem 2 sharp bounds stop being valid for gelu."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")

import numpy as np
from scipy.special import erf

sys.path.insert(0, os.path.join(os.path.dirname(__file__),
    "src/jnp_bounds/warp_kernels/enclosures"))
from test_enclosures_unified import get_jax_coeffs_deg2, check_validity_per_case
from jnp_bounds.elementwise_functions import GELU
import jax.numpy as jnp

func_id = GELU.derivative_id(0)

def _np_gelu(x):
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))

np_dtype = np.float32
jnp_dtype = jnp.float32
thresh = 1e-4

rng = np.random.default_rng(seed=42)
n = 5000
x0    = rng.uniform(-3.0, 3.0, n).astype(np_dtype)
width = rng.uniform(0.01, 1.5, n).astype(np_dtype)
arg_l = x0 - width
arg_u = x0 + width

# JAX enclosures + validity
jax_rand = get_jax_coeffs_deg2(func_id, x0, arg_l, arg_u, jnp_dtype)
jax_padded = np.column_stack([jax_rand, np.zeros((n, 1), dtype=np_dtype)])
jax_viol_per = check_validity_per_case("gelu", x0, arg_l, arg_u, jax_padded, 2)
jax_valid = jax_viol_per <= thresh

# Also compute "warp sharp" validity (min(r_l, r_u) approach)
# to check if sharp bounds are actually valid per-case
def compute_sharp_coeffs(x0, arg_l, arg_u):
    """Compute sharp gelu deg2 enclosure: pk_l=min(r_l,r_u), pk_u=max(r_l,r_u,r_c)"""
    p0 = _np_gelu(x0)
    phi = np.exp(-0.5*x0*x0) / np.sqrt(2*np.pi)
    Phi = 0.5*(1.0 + erf(x0/np.sqrt(2.0)))
    p1 = Phi + x0*phi

    def r2(x):
        dx = x - x0
        fx = _np_gelu(x)
        P = p0 + p1*dx
        limit = phi*(2-x0*x0)*0.5
        return np.where(np.abs(dx) < 1e-10, limit, (fx-P)/(dx*dx))

    r_l = r2(arg_l)
    r_u = r2(arg_u)
    c = np.clip(-x0, arg_l, arg_u)
    r_c = r2(c)
    pk_l = np.minimum(r_l, r_u)
    pk_u = np.maximum(np.maximum(r_l, r_u), r_c)
    return np.column_stack([p0, p1, pk_l, pk_u])

sharp_coeffs = compute_sharp_coeffs(x0, arg_l, arg_u)
sharp_padded = np.column_stack([sharp_coeffs, np.zeros((n, 1), dtype=np_dtype)])
sharp_viol_per = check_validity_per_case("gelu", x0, arg_l, arg_u, sharp_padded, 2)
sharp_valid = sharp_viol_per <= thresh

print("=== float32 (thresh=1e-4) ===")
print(f"\nSweep: cutoff C — interval within [-C, C] uses sharp, otherwise Lagrange")
print(f"{'C':>5}  {'in_region':>9}  {'out_region':>10}  {'out+JAX_valid':>13}  {'out+sharp_valid':>15}  {'pass_1%?':>8}")
for C in [1.5, 1.8, 2.0, 2.2, 2.5, 2.8, 3.0, 3.5, 4.0, 4.5]:
    in_region = (arg_l >= -C) & (arg_u <= C)
    out_region = ~in_region
    n_in = int(in_region.sum())
    n_out = int(out_region.sum())
    out_jax_valid = int((out_region & jax_valid).sum())
    out_sharp_valid = int((out_region & sharp_valid).sum())
    n_jv = max(int(jax_valid.sum()), 1)
    ok = "YES" if out_jax_valid <= int(0.01 * n_jv) else "NO"
    print(f"{C:5.1f}  {n_in:9d}  {n_out:10d}  {out_jax_valid:13d}  {out_sharp_valid:15d}  {ok:>8}")

print(f"\nFor reference: 1% of JAX-valid ({int(jax_valid.sum())}) = {int(0.01*jax_valid.sum())}")

# Also check: are sharp bounds actually valid inside [-2,2]?
t2_region = (arg_l >= -2.0) & (arg_u <= 2.0)
sharp_invalid_in_t2 = int((t2_region & ~sharp_valid).sum())
print(f"\nSharp bounds invalid INSIDE [-2,2]: {sharp_invalid_in_t2}")
print(f"Max sharp violation inside [-2,2]: {sharp_viol_per[t2_region].max():.2e}")
