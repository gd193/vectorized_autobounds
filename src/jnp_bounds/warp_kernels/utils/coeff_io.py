"""
Helpers for creating ArrayAccessor-based coefficient I/O.

Encapsulates the standard pattern: create ArrayAccessor, derive reader/writer
functions, and generate Warp vector types for mixed-interval polynomial
coefficients.
"""

from collections import namedtuple
import warp as wp

from jnp_bounds.warp_kernels.utils.array_io import ArrayAccessor


RealCoeffIO = namedtuple('RealCoeffIO', ['reader', 'writer', 'vec_t'])

MixedCoeffIO = namedtuple('MixedCoeffIO', [
    'read_real', 'read_intv_l', 'read_intv_u',
    'write_real', 'write_intv_l', 'write_intv_u',
    'real_t', 'intv_t',
])


def create_real_coeff_io(ndim, num_coeffs, wp_dtype, data_shape, print_debug=False):
    """Create I/O for a real-only coefficient set.

    Returns RealCoeffIO(reader, writer, vec_t).
    """
    acc = ArrayAccessor(ndim, num_coeffs, (num_coeffs,), wp_dtype, data_shape,
                        print_debug=print_debug)
    return RealCoeffIO(
        reader=acc.reader(1, 0, 1, 0),
        writer=acc.writer(1, 0, 1, 0),
        vec_t=wp.types.vector(length=num_coeffs, dtype=wp_dtype),
    )


def create_mixed_coeff_io(ndim, num_real, num_intv, wp_dtype, data_shape, print_debug=False):
    """Create I/O for a mixed-interval coefficient set (real + interval).

    Returns MixedCoeffIO with readers, writers, and Warp vector types for
    both the real and interval parts.
    """
    acc_real = ArrayAccessor(ndim, num_real, (num_real,), wp_dtype, data_shape,
                             print_debug=print_debug)
    acc_intv = ArrayAccessor(ndim, num_intv, (num_intv * 2,), wp_dtype, data_shape,
                             print_debug=print_debug)
    return MixedCoeffIO(
        read_real=acc_real.reader(1, 0, 1, 0),
        read_intv_l=acc_intv.reader(1, 0, 2, 0),
        read_intv_u=acc_intv.reader(1, 0, 2, 1),
        write_real=acc_real.writer(1, 0, 1, 0),
        write_intv_l=acc_intv.writer(1, 0, 2, 0),
        write_intv_u=acc_intv.writer(1, 0, 2, 1),
        real_t=wp.types.vector(length=num_real, dtype=wp_dtype),
        intv_t=wp.types.vector(length=num_intv * 2, dtype=wp_dtype),
    )
