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

def run_multi_shape_test():
    wp.init()
    device = "cuda:0"
    dim = 2
    
    shapes_to_test = [(), (4,), (4, 4)]
    
    for data_shape in shapes_to_test:
        print(f"\n--- Testing shape: {data_shape} ---")
        
        total_batch_size = 1
        for s in data_shape: total_batch_size *= s
            
        tr_l = wp.array(np.zeros(dim, dtype=np.float32), device=device)
        tr_u = wp.array(np.zeros(dim, dtype=np.float32), device=device)
        
        def create_array(rows, batch_shape):
            full_shape = (rows,) + batch_shape
            return wp.array(np.zeros(full_shape, dtype=np.float32), device=device)

        o_r = create_array(2, data_shape)
        o_i_l = create_array(1, data_shape)
        o_i_u = create_array(1, data_shape)
        i_r = create_array(dim+1, data_shape)
        i_i_l = create_array(3, data_shape) 
        i_i_u = create_array(3, data_shape)
        
        args = [tr_l, tr_u, o_r, o_i_l, o_i_u, i_r, i_i_l, i_i_u]
        
        try:
            # We explicitly test the Warp kernel (no JAX FFI for now)
            kernel = kernel_compose_degree2_polynomials(data_shape, jnp.float32, dim, return_jax_ffi_flag=False)
            
            # Use 1D launch with total_batch_size
            wp.launch(kernel, dim=total_batch_size, inputs=args, device=device)
            wp.synchronize()
            print(f"SUCCESS: Shape {data_shape} compiled and launched (1D total_size={total_batch_size}).")
        except Exception as e:
            print(f"FAILED: Shape {data_shape} failed with error: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    run_multi_shape_test()
