"""
Helpers for creating ArrayAccessor-based coefficient I/O.

Encapsulates the standard pattern: create ArrayAccessor, derive reader/writer
functions, and generate Warp vector types for mixed-interval polynomial
coefficients.
"""

from collections import namedtuple

import warp as wp

from jnp_bounds.warp_kernels.common.io.arrays import ArrayAccessor

RealCoeffIO = namedtuple("RealCoeffIO", ["reader", "writer", "vec_t"])

MixedCoeffIO = namedtuple(
    "MixedCoeffIO",
    [
        "read_real",
        "read_intv_l",
        "read_intv_u",
        "write_real",
        "write_intv_l",
        "write_intv_u",
        "real_t",
        "intv_t",
    ],
)


def create_real_coeff_io(num_coeffs, wp_dtype, batch, *, contiguous=False, volatile=False):
    """Create I/O for [num_coeffs, batch] buffers in native precision.

    contiguous requires packed row-major buffers, as guaranteed by JAX FFI.
    volatile re-reads memory on checked recovery paths (see _volatile_2d_load).
    """
    acc = ArrayAccessor(num_coeffs, wp_dtype, batch, contiguous=contiguous, volatile=volatile)
    return RealCoeffIO(
        reader=acc.reader(1, 0),
        writer=acc.writer(1, 0),
        vec_t=wp.types.vector(length=num_coeffs, dtype=wp_dtype),
    )


def create_mixed_coeff_io(num_real, num_intv, wp_dtype, batch, *, contiguous=False, volatile=False):
    """Create I/O for fixed and interval 2D coefficient buffers.

    Interval components share an interleaved thread-local vector. Storage,
    addressing and volatile reads follow :func:`create_real_coeff_io`.
    """
    acc_real = ArrayAccessor(num_real, wp_dtype, batch, contiguous=contiguous, volatile=volatile)
    acc_intv = ArrayAccessor(num_intv, wp_dtype, batch, contiguous=contiguous, volatile=volatile)
    return MixedCoeffIO(
        read_real=acc_real.reader(1, 0),
        read_intv_l=acc_intv.reader(2, 0),
        read_intv_u=acc_intv.reader(2, 1),
        write_real=acc_real.writer(1, 0),
        write_intv_l=acc_intv.writer(2, 0),
        write_intv_u=acc_intv.writer(2, 1),
        real_t=wp.types.vector(length=num_real, dtype=wp_dtype),
        intv_t=wp.types.vector(length=num_intv * 2, dtype=wp_dtype),
    )
