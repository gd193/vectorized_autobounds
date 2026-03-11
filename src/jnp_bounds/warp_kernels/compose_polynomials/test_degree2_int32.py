import jax
import jax.numpy as jnp
import numpy as np
import time
import warp as wp
import os
import sys

# Setup path to include src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))

from jnp_bounds.warp_kernels.compose_polynomials.degree2 import kernel_compose_degree2_polynomials
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache
from jnp_bounds.utils.integer_power import integer_power_helper_cache
from jnp_bounds.utils.degree_reduction import degree_reduction_cache

def python_int32_sanity_check(o_r, o_i_v, i_r, i_i_f, tr_f, meta, N_r_inner, dim, N_total):
    def mul_i(a, b): 
        v = [a[0]*b[0], a[0]*b[1], a[1]*b[0], a[1]*b[1]]
        return [int(min(v)), int(max(v))]
    
    def sq_i(a): 
        sq = [a[0]**2, a[1]**2]
        # For integers, if it crosses 0, the min square is 0
        l, u = a[0], a[1]
        m_sq = 0 if (l < 0 and u > 0) else min(sq)
        return [int(m_sq), int(max(sq))]
    
    def mul_s(a, s): 
        v = [a[0]*s, a[1]*s]
        return [int(min(v)), int(max(v))]
        
    res_r = [int(o_r[0])] + [int(o_r[1]*x) for x in i_r[1:]]
    res_i = []
    for i in range(len(i_i_f)//2): 
        res_i.extend(mul_s([i_i_f[2*i], i_i_f[2*i+1]], o_r[1]))
    
    for t in range(len(meta["targets"])):
        target, acc = meta["targets"][t], [0, 0]
        for i in range(meta["starts"][t], meta["starts"][t+1]):
            m, p = meta["m"][i], [1, 1]
            for j in range(N_total - 1):
                exp = meta["k_flat"][i * (N_total - 1) + j]
                if exp > 0:
                    idx = j+1
                    if idx < N_r_inner: 
                        p = mul_s(p, int(i_r[idx]**exp))
                    else:
                        j_adj = idx - N_r_inner
                        bv = [i_i_f[2*j_adj], i_i_f[2*j_adj+1]]
                        p = mul_i(p, bv if exp==1 else sq_i(bv))
            term = mul_s(p, m)
            acc = [acc[0]+term[0], acc[1]+term[1]]
        
        carry = mul_i(o_i_v, acc)
        for d in range(dim):
            exp = meta["z_flat"][t*dim+d]
            if exp == 1: carry = mul_i(carry, [tr_f[2*d], tr_f[2*d+1]])
            elif exp == 2: carry = mul_i(carry, sq_i([tr_f[2*d], tr_f[2*d+1]]))
        
        res_i[target*2] += carry[0]
        res_i[target*2+1] += carry[1]
    return res_r, res_i

def run_int32_test(dim=2, batch=1024):
    wp.init()
    device = "cuda:0"
    print(f"\n--- Starting INT32 Verification for DIM={dim}, BATCH={batch} ---")

    # Small integer values to avoid overflow for deg2 composition
    o_r_v = [2, 3]
    o_i_v = [1, 2] # Enclosure of degree 2 term
    tr_l, tr_u = [-1]*dim, [1]*dim

    # Metadata building
    N_r_inner, N_total = dim_degree_to_coeff_len_cache[(dim,1)], dim_degree_to_coeff_len_cache[(dim,2)]
    k_vec_all, _, inv_idx, m_coeff_all = integer_power_helper_cache.static[(dim, 2, 2)] 
    active = [i for i, k in enumerate(k_vec_all) if k[0] == 0]
    contribs = {c: [i for i, v in enumerate([inv_idx[j] for j in active]) if v == c] for c in set([inv_idx[j] for j in active])}
    _, ind_exp_list = degree_reduction_cache.static[(dim, 4, 2)]

    grouped = {}
    for rule in ind_exp_list:
        target = int(rule[0] - N_r_inner)
        for i in range(len(rule[1])):
            key = (target, tuple(int(x) for x in rule[2][i]))
            if key not in grouped: grouped[key] = []
            for k_idx in contribs.get(rule[1][i], []):
                grouped[key].append({"k": k_vec_all[active[k_idx]], "m": int(m_coeff_all[active[k_idx]])})

    meta = {"targets":[], "starts":[0], "m":[], "k_flat":[], "z_flat":[]}
    for (t, z), terms in grouped.items():
        meta["targets"].append(t); meta["z_flat"].extend(z)
        for term in terms: meta["m"].append(term["m"]); meta["k_flat"].extend(term["k"][1:])
        meta["starts"].append(len(meta["m"]))

    # Correct sizing for dim
    i_r_v = [0] + [2]*(N_r_inner-1)
    num_intv_inner = N_total - N_r_inner
    i_i_v = [1]*num_intv_inner

    i_i_flat = []
    for x in i_i_v: i_i_flat.extend([x, x])
    tr_f = []
    for d in range(dim): tr_f.extend([tr_l[d], tr_u[d]])
    
    ref_r, ref_i = python_int32_sanity_check(o_r_v, o_i_v, i_r_v, i_i_flat, tr_f, meta, N_r_inner, dim, N_total)

    # Warp Arrays (int32)
    args = [
        wp.array(np.array(tr_l, dtype=np.int32), dtype=wp.int32, device=device),
        wp.array(np.array(tr_u, dtype=np.int32), dtype=wp.int32, device=device),
        wp.array(np.repeat(np.array(o_r_v, dtype=np.int32)[:, None], batch, 1), dtype=wp.int32, device=device),
        wp.array(np.repeat(np.array([o_i_v[0]], dtype=np.int32)[:, None], batch, 1), dtype=wp.int32, device=device),
        wp.array(np.repeat(np.array([o_i_v[1]], dtype=np.int32)[:, None], batch, 1), dtype=wp.int32, device=device),
        wp.array(np.repeat(np.array(i_r_v, dtype=np.int32)[:, None], batch, 1), dtype=wp.int32, device=device),
        wp.array(np.repeat(np.array(i_i_v, dtype=np.int32)[:, None], batch, 1), dtype=wp.int32, device=device),
        wp.array(np.repeat(np.array(i_i_v, dtype=np.int32)[:, None], batch, 1), dtype=wp.int32, device=device)
    ]
    
    kernel = kernel_compose_degree2_polynomials((batch,), jnp.int32, dim, return_jax_ffi_flag=False)
    wp.launch(kernel, dim=batch, inputs=args, device=device)
    wp.synchronize()

    gpu_r = args[5].numpy()[:, 0]
    l, u = args[6].numpy()[:, 0], args[7].numpy()[:, 0]
    gpu_i = []
    for i in range(len(l)): gpu_i.extend([l[i], u[i]])

    real_match = np.array_equal(gpu_r, ref_r)
    intv_match = np.array_equal(gpu_i, ref_i)
    
    print(f"GPU Real: {gpu_r}")
    print(f"Ref Real: {ref_r}")
    print(f"GPU Intv: {gpu_i[:12]}")
    print(f"Ref Intv: {ref_i[:12]}")

    print(f"Verification: Real Match={real_match}, Intv Match={intv_match}")
    
    if not (real_match and intv_match):
        print("FAILED: GPU INT32 results do not match reference.")
        return

    # Benchmark
    iters = 100
    t0 = time.perf_counter()
    for _ in range(iters): 
        wp.launch(kernel, dim=batch, inputs=args, device=device)
    wp.synchronize()
    duration = (time.perf_counter()-t0)/iters
    print(f"Average execution time: {duration*1e6:.2f} us.")
    print(f"Throughput: {batch/duration/1e9:.2f} Billion polynomials / sec")

if __name__ == "__main__":
    run_int32_test(dim=3, batch=1048576)
