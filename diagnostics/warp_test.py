import warp as wp
import numpy as np
import time

# Initialize Warp
wp.init()

# --- Hardcoded Dimensions ---
DIM = 3
N_REAL_INNER = 4
N_INTV_INNER = 6
N_TOTAL_INNER = N_REAL_INNER + N_INTV_INNER
NUM_TASKS = 31
MAX_K_VECS = 3
BATCH_SIZE = 1048576

# --- Interval Arithmetic Structure and Functions ---
@wp.struct
class Interval:
    l: wp.float32
    u: wp.float32

@wp.func
def intv_add(a: Interval, b: Interval):
    return Interval(a.l + b.l, a.u + b.u)

@wp.func
def intv_mul(a: Interval, b: Interval):
    if a.l >= 0.0:
        if b.l >= 0.0:
            return Interval(a.l * b.l, a.u * b.u)
        elif b.u <= 0.0:
            return Interval(a.u * b.l, a.l * b.u)
        else:
            return Interval(a.u * b.l, a.u * b.u)
    elif a.u <= 0.0:
        if b.l >= 0.0:
            return Interval(a.l * b.u, a.u * b.l)
        elif b.u <= 0.0:
            return Interval(a.u * b.u, a.l * b.l)
        else:
            return Interval(a.l * b.u, a.l * b.l)
    else:
        if b.l >= 0.0:
            return Interval(a.l * b.u, a.u * b.u)
        elif b.u <= 0.0:
            return Interval(a.u * b.l, a.l * b.l)
        else:
            v1 = a.l * b.l
            v2 = a.l * b.u
            v3 = a.u * b.l
            v4 = a.u * b.u
            return Interval(wp.min(wp.min(v1, v2), wp.min(v3, v4)), wp.max(wp.max(v1, v2), wp.max(v3, v4)))

@wp.func
def intv_sq(a: Interval):
    sq_l = a.l * a.l
    sq_u = a.u * a.u
    if a.l < 0.0 and a.u > 0.0:
        return Interval(0.0, wp.max(sq_l, sq_u))
    else:
        return Interval(wp.min(sq_l, sq_u), wp.max(sq_l, sq_u))

@wp.func
def intv_mul_scalar(a: Interval, s: wp.float32):
    v1 = a.l * s
    v2 = a.u * s
    return Interval(wp.min(v1, v2), wp.max(v1, v2))

@wp.func
def intv_pos_scalar(a: Interval, s: wp.float32):
    return Interval(a.l * s, a.u * s)

@wp.func
def intv_mul_symm(a: Interval, abs_z: wp.float32):
    m = wp.max(wp.abs(a.l), wp.abs(a.u))
    return Interval(-abs_z * m, abs_z * m)

@wp.func
def intv_mul_pos_0(a: Interval, u: wp.float32):
    v1 = a.l * u
    v2 = a.u * u
    return Interval(wp.min(wp.min(v1, v2), 0.0), wp.max(wp.max(v1, v2), 0.0))

# --- Global Scalar Constants ---
C_P2_L = wp.constant(4.0)
C_P2_U = wp.constant(5.0)
C_Z_U = wp.constant(2.0)

# --- Execution Graph Data (Constant for this problem) ---
C_TARGET_LOC = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5]
C_Z_EXPS = [[0,0,0], [1,0,0], [0,1,0], [0,0,1], [0,0,2], [0,1,1], [0,2,0], [1,0,1], [1,1,0], [2,0,0], [0,0,0], [0,1,0], [1,0,0], [0,2,0], [1,1,0], [2,0,0], [0,0,0], [0,1,0], [1,0,0], [0,2,0], [1,1,0], [2,0,0], [0,0,0], [1,0,0], [2,0,0], [0,0,0], [1,0,0], [2,0,0], [0,0,0], [1,0,0], [2,0,0]]
C_NUM_K_VECS = [1, 2, 1, 3, 1, 2, 1, 2, 2, 1, 1, 2, 1, 1, 1, 2, 1, 1, 2, 1, 2, 2, 1, 2, 1, 1, 2, 1, 1, 2, 1]
C_M_COEFFS = [[2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 2.0], [1.0, 0.0, 0.0], [2.0, 1.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [2.0, 2.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 2.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [1.0, 0.0, 0.0], [2.0, 1.0, 0.0], [2.0, 1.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 2.0, 0.0], [1.0, 0.0, 0.0]]
C_K_VECS = [[[0,1,1,0,0,0,0,0,0,0], [0]*10, [0]*10], [[0,1,0,0,0,0,1,0,0,0], [0,0,1,0,0,1,0,0,0,0], [0]*10], [[0,0,1,0,0,0,1,0,0,0], [0]*10, [0]*10], [[0,1,0,0,0,0,0,0,1,0], [0,0,1,0,0,0,0,1,0,0], [0,0,0,1,0,1,0,0,0,0]], [[0,0,0,0,2,0,0,0,0,0], [0]*10, [0]*10], [[0,0,0,0,1,0,1,0,0,0], [0,0,0,0,0,2,0,0,0,0], [0]*10], [[0,0,0,0,0,1,1,0,0,0], [0]*10, [0]*10], [[0,0,0,0,1,0,0,0,1,0], [0,0,0,0,0,1,0,1,0,0], [0]*10], [[0,0,0,0,0,1,0,0,1,0], [0,0,0,0,0,0,1,1,0,0], [0]*10], [[0,0,0,0,0,0,1,0,1,0], [0]*10, [0]*10], [[0,2,0,0,0,0,0,0,0,0], [0]*10, [0]*10], [[0,1,0,0,0,0,0,1,0,0], [0,0,0,1,1,0,0,0,0,0], [0]*10], [[0,0,0,1,0,0,0,0,0,1], [0]*10, [0]*10], [[0,0,0,0,1,1,0,0,0,0], [0]*10, [0]*10], [[0,0,0,0,1,0,0,1,0,0], [0]*10, [0]*10], [[0,0,0,0,0,1,0,0,0,1], [0,0,0,0,0,0,0,1,1,0], [0]*10], [[0,0,2,0,0,0,0,0,0,0], [0]*10, [0]*10], [[0,1,0,0,1,0,0,0,0,0], [0]*10, [0]*10], [[0,1,0,0,0,1,0,0,0,0], [0,0,1,0,1,0,0,0,0,0], [0]*10], [[0,0,0,0,0,0,2,0,0,0], [0]*10, [0]*10], [[0,0,0,0,1,0,0,0,0,1], [0,0,0,0,0,0,0,2,0,0], [0]*10], [[0,0,0,0,0,0,1,0,0,1], [0,0,0,0,0,0,0,0,2,0], [0]*10], [[0,1,0,1,0,0,0,0,0,0], [0]*10, [0]*10], [[0,0,1,0,0,0,0,0,0,1], [0,0,0,1,0,0,0,0,1,0], [0]*10], [[0,0,0,0,0,0,0,1,0,1], [0]*10, [0]*10], [[0,0,1,1,0,0,0,0,0,0], [0]*10, [0]*10], [[0,0,1,0,0,0,0,0,1,0], [0,0,0,1,0,0,1,0,0,0], [0]*10], [[0,0,0,0,0,0,0,0,1,1], [0]*10, [0]*10], [[0,0,0,2,0,0,0,0,0,0], [0]*10, [0]*10], [[0,1,0,0,0,0,0,0,0,1], [0,0,0,1,0,0,0,1,0,0], [0]*10], [[0,0,0,0,0,0,0,0,0,2], [0]*10, [0]*10]]

# --- Main Warp Kernel ---
@wp.kernel
def compute_and_reduce_degree_2_kernel(
    d_inner_real: wp.array(dtype=wp.float32, ndim=2),
    d_inner_intv: wp.array(dtype=Interval, ndim=2)
):
    tid = wp.tid()


    # Data loading into individual registers
    r0 = d_inner_real[0, tid]
    r1 = d_inner_real[1, tid]
    r2 = d_inner_real[2, tid]
    r3 = d_inner_real[3, tid]

    v0 = d_inner_intv[0, tid]
    v1 = d_inner_intv[1, tid]
    v2 = d_inner_intv[2, tid]
    v3 = d_inner_intv[3, tid]
    v4 = d_inner_intv[4, tid]
    v5 = d_inner_intv[5, tid]

    current_temp = Interval(0.0, 0.0)
    p2_l = C_P2_L
    p2_u = C_P2_U

    # Target-Driven execution (fully unrolled and specialized)
    for t in range(wp.static(NUM_TASKS)): # NUM_TASKS
        target = wp.static(C_TARGET_LOC[t])
        prev_target = wp.static(C_TARGET_LOC[t-1] if t > 0 else -1)

        if wp.static(target != prev_target):
            if wp.static(t > 0):
                prev_target_idx = wp.static(prev_target)
                if wp.static(prev_target_idx == 0): d_inner_intv[0, tid] = intv_add(v0, current_temp)
                elif wp.static(prev_target_idx == 1): d_inner_intv[1, tid] = intv_add(v1, current_temp)
                elif wp.static(prev_target_idx == 2): d_inner_intv[2, tid] = intv_add(v2, current_temp)
                elif wp.static(prev_target_idx == 3): d_inner_intv[3, tid] = intv_add(v3, current_temp)
                elif wp.static(prev_target_idx == 4): d_inner_intv[4, tid] = intv_add(v4, current_temp)
                elif wp.static(prev_target_idx == 5): d_inner_intv[5, tid] = intv_add(v5, current_temp)
            current_temp = Interval(0.0, 0.0)
            
        carry_sum = Interval(0.0, 0.0)
        num_k = wp.static(C_NUM_K_VECS[t])

        for k in range(wp.static(MAX_K_VECS)): # MAX_K_VECS
            if wp.static(k < num_k):
                m_coeff = wp.static(C_M_COEFFS[t][k])
                coeff_to_add = Interval(1.0, 1.0)

                for j in range(wp.static(1), wp.static(N_TOTAL_INNER)): # N_TOTAL_INNER
                    exp = wp.static(C_K_VECS[t][k][j])
                    if wp.static(exp > 0):
                        if wp.static(j == 0): base = r0
                        elif wp.static(j == 1): base = r1
                        elif wp.static(j == 2): base = r2
                        elif wp.static(j == 3): base = r3
                        
                        if wp.static(j < 4):
                            if wp.static(exp == 1):
                                coeff_to_add = intv_mul_scalar(coeff_to_add, base)
                            elif wp.static(exp == 2):
                                coeff_to_add = intv_pos_scalar(coeff_to_add, base * base)
                        else:
                            if wp.static(j == 4): base_v = v0
                            elif wp.static(j == 5): base_v = v1
                            elif wp.static(j == 6): base_v = v2
                            elif wp.static(j == 7): base_v = v3
                            elif wp.static(j == 8): base_v = v4
                            elif wp.static(j == 9): base_v = v5
                            
                            if wp.static(exp == 1):
                                coeff_to_add = intv_mul(coeff_to_add, base_v)
                            elif wp.static(exp == 2):
                                coeff_to_add = intv_mul(coeff_to_add, intv_sq(base_v))

                if wp.static(m_coeff >= 0.0):
                    term = Interval(coeff_to_add.l * m_coeff * p2_l, coeff_to_add.u * m_coeff * p2_u)
                else:
                    term = Interval(coeff_to_add.u * m_coeff * p2_u, coeff_to_add.l * m_coeff * p2_l)
                carry_sum = intv_add(carry_sum, term)

        # Apply "Trust Region" bounds
        for d in range(wp.static(DIM)): # DIM
            exp_d = wp.static(C_Z_EXPS[t][d])
            if wp.static(exp_d == 1):
                carry_sum = intv_mul_symm(carry_sum, C_Z_U)
            elif wp.static(exp_d == 2):
                carry_sum = intv_mul_pos_0(carry_sum, C_Z_U * C_Z_U)

        current_temp = intv_add(current_temp, carry_sum)

    # Save the last result
    final_target = wp.static(C_TARGET_LOC[NUM_TASKS - 1])
    if wp.static(final_target == 0): d_inner_intv[0, tid] = intv_add(v0, current_temp)
    elif wp.static(final_target == 1): d_inner_intv[1, tid] = intv_add(v1, current_temp)
    elif wp.static(final_target == 2): d_inner_intv[2, tid] = intv_add(v2, current_temp)
    elif wp.static(final_target == 3): d_inner_intv[3, tid] = intv_add(v3, current_temp)
    elif wp.static(final_target == 4): d_inner_intv[4, tid] = intv_add(v4, current_temp)
    elif wp.static(final_target == 5): d_inner_intv[5, tid] = intv_add(v5, current_temp)


# --- Benchmark and Execution ---
def main():
    device = "cuda:0"
    print(f"Preparing memory for {BATCH_SIZE} polynomials on {device}...")

    # Initial Data Generation
    h_inner_real = np.zeros((N_REAL_INNER, BATCH_SIZE), dtype=np.float32)
    h_inner_real[0, :] = 1.0
    h_inner_real[1, :] = 2.0
    h_inner_real[2, :] = 3.0
    h_inner_real[3, :] = 4.0

    intv_dtype = np.dtype([('l', np.float32), ('u', np.float32)])
    h_inner_intv = np.zeros((N_INTV_INNER, BATCH_SIZE), dtype=intv_dtype)
    for i in range(N_INTV_INNER):
        h_inner_intv[i, :]['l'] = 10.0 + i
        h_inner_intv[i, :]['u'] = 10.0 + i

    # Allocate & Copy dynamic arrays to Warp
    d_inner_real = wp.array(h_inner_real, dtype=wp.float32, device=device)
    d_inner_intv = wp.array(h_inner_intv, dtype=Interval, device=device)

    # Wrap inputs for the kernel launch
    kernel_inputs = [d_inner_real, d_inner_intv]

    print("Validating CUDA implementation...")
    wp.launch(
        kernel=compute_and_reduce_degree_2_kernel,
        dim=BATCH_SIZE,
        inputs=kernel_inputs,
        device=device
    )
    wp.synchronize()

    # Verify Results
    result = d_inner_intv.numpy()
    print("GPU Output Polynomial (First batch element): ", end="")
    for i in range(N_INTV_INNER):
        print(f"[{result[i, 0]['l']:.4f}, {result[i, 0]['u']:.4f}] ", end="")
    print()

    # Reset Data for clean Benchmark
    d_inner_intv = wp.array(h_inner_intv, dtype=Interval, device=device)
    kernel_inputs[1] = d_inner_intv
    
    # Warm-up phase
    for _ in range(5):
        wp.launch(kernel=compute_and_reduce_degree_2_kernel, dim=BATCH_SIZE, inputs=kernel_inputs, device=device)
    wp.synchronize()

    print("Starting performance test...")
    iters = 100
    
    start_time = time.perf_counter()
    for _ in range(iters):
        wp.launch(
            kernel=compute_and_reduce_degree_2_kernel,
            dim=BATCH_SIZE,
            inputs=kernel_inputs,
            device=device
        )
    wp.synchronize()
    end_time = time.perf_counter()

    avg_us = ((end_time - start_time) / iters) * 1e6
    print(f"Average execution time: {avg_us:.2f} us (for {BATCH_SIZE} polynomials).")

if __name__ == '__main__':
    main()