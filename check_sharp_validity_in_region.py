"""Check sharp bound validity INSIDE each cutoff region."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")

import numpy as np
from scipy.special import erf

sys.path.insert(0, os.path.join(os.path.dirname(__file__),
    "src/jnp_bounds/warp_kernels/enclosures"))
from test_enclosures_unified import check_validity_per_case

def _np_gelu(x):
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))

np_dtype = np.float32
thresh = 1e-4

rng = np.random.default_rng(seed=42)
n = 5000
x0    = rng.uniform(-3.0, 3.0, n).astype(np_dtype)
width = rng.uniform(0.01, 1.5, n).astype(np_dtype)
arg_l = x0 - width
arg_u = x0 + width

# Compute sharp coeffs in float64 for accuracy
x0_64 = x0.astype(np.float64)
al_64 = arg_l.astype(np.float64)
au_64 = arg_u.astype(np.float64)

p0 = _np_gelu(x0_64)
phi = np.exp(-0.5*x0_64**2) / np.sqrt(2*np.pi)
Phi = 0.5*(1.0 + erf(x0_64/np.sqrt(2.0)))
p1 = Phi + x0_64*phi

def r2(x):
    dx = x - x0_64
    fx = _np_gelu(x)
    P = p0 + p1*dx
    limit = phi*(2-x0_64**2)*0.5
    return np.where(np.abs(dx) < 1e-14, limit, (fx-P)/(dx*dx))

r_l = r2(al_64)
r_u = r2(au_64)
c = np.clip(-x0_64, al_64, au_64)
r_c = r2(c)
pk_l = np.minimum(r_l, r_u)
pk_u = np.maximum(np.maximum(r_l, r_u), r_c)

# Cast back to float32
sharp_coeffs = np.column_stack([p0, p1, pk_l, pk_u]).astype(np_dtype)
sharp_padded = np.column_stack([sharp_coeffs, np.zeros((n, 1), dtype=np_dtype)])
sharp_viol_per = check_validity_per_case("gelu", x0, arg_l, arg_u, sharp_padded, 2)

print("=== Sharp bound validity INSIDE each cutoff C (float32, thresh=1e-4) ===")
print(f"{'C':>5}  {'n_in':>6}  {'sharp_invalid_in':>16}  {'max_viol_in':>12}")
for C in [2.0, 2.2, 2.5, 2.8, 3.0, 3.2, 3.5, 4.0, 4.5]:
    in_region = (arg_l >= -C) & (arg_u <= C)
    n_in = int(in_region.sum())
    invalid_in = int((in_region & (sharp_viol_per > thresh)).sum())
    max_v = float(sharp_viol_per[in_region].max()) if n_in > 0 else 0
    print(f"{C:5.1f}  {n_in:6d}  {invalid_in:16d}  {max_v:12.2e}")
