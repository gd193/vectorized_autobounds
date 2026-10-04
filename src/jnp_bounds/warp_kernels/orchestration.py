"""Construct array kernels from selected register-local mathematical functions."""

from functools import cache
from math import prod

import jax.numpy as jnp
import warp as wp

from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache
from jnp_bounds.warp_kernels.common.ffi import wrap_ffi
from jnp_bounds.warp_kernels.common.io.coefficients import (
    create_mixed_coeff_io,
    create_real_coeff_io,
)
from jnp_bounds.warp_kernels.common.types import (
    dtype_to_vec2_map,
    enclosure_coefficient_functions,
    get_enclosure_types,
)

from .common.io.intervals import interval_codec
from .registry import resolve_composition


@cache
def build_kernel(
    data_shape,
    jnp_dtype,
    dim,
    mode="fused",
    return_jax_ffi_flag=True,
    compute_dtype=None,
    region_features: int = 1,
    affine: bool = False,
    interval_representation: str = "endpoints",
    bias_size: int = 0,
    prepare_matmul: int = 0,
    degree: int = 2,
    primitive: str = "softplus",
    algorithm: str = "softplus_cheap",
    provider: str | None = None,
):
    """Coefficient-axis-first wrappers: enclose, compose, or fused.

    Arrays are flattened to (coefficients, prod(data_shape)) by the caller.
    Region arrays have the same trailing query shape, including under vmap,
    with each region column shared by region_features consecutive outputs.
    affine=True constructs an empty top block as zeros in registers (degrees
    2/3). For degree 1, normalize affine slopes into interval inputs first.
    Top-degree outputs are allocated by FFI when affine=True.
    Bias is a flattened feature buffer (empty when absent), added only to c0
    by the shared loader, including checked reloads. It is not stored separately.
    prepare_matmul is the next contraction length: store Q=alpha*abs(M)+beta*R
    instead of R. These outputs are prepared operands, NOT interval coefficients.
    Only fused 3D f32 midpoint/radius is audited for this producer epilogue.
    Native precision only: mixed-precision stores need a separate audit.
    midpoint_radius specializes input/output storage; endpoint formulas stay
    register-local. Separate enclose/compose rounds its elemental interval once
    through storage, unlike fused, so coefficient bits can differ.
    """
    if compute_dtype is not None and jnp.dtype(compute_dtype) != jnp.dtype(jnp_dtype):
        raise ValueError("Opt-in Warp Softplus has not been audited for mixed precision")
    if mode not in ("enclose", "compose", "fused"):
        raise ValueError(f"Unknown Softplus kernel mode {mode!r}")
    codec = interval_codec(interval_representation)
    converted_storage = codec.requires_conversion
    if prepare_matmul and not (
        degree == 2
        and mode == "fused"
        and codec.prepared_matmul
        and dim == 3
        and jnp.dtype(jnp_dtype) == jnp.dtype(jnp.float32)
    ):
        raise ValueError("Prepared matmul output requires fused 3D f32 midpoint/radius")
    if bias_size < 0 or (bias_size and prod(data_shape) % bias_size):
        raise ValueError("bias_size must divide the flattened output count")
    from jnp_bounds.interval_arithmetic import midpoint_radius_matmul_factors

    alpha, beta = (
        tuple(float(v) for v in midpoint_radius_matmul_factors(prepare_matmul, jnp_dtype))
        if prepare_matmul
        else (0.0, 1.0)
    )
    dtype = wp.dtype_from_jax(jnp_dtype)
    functions = resolve_composition(primitive, dtype, dim, degree, algorithm, provider)
    prepare, compose = functions.checked.prepare, functions.checked.compose
    enclose = functions.enclose
    fast = functions.unchecked or functions.checked
    prepare_fast, compose_fast = fast.prepare, fast.compose
    pack, unpack = codec.device_functions(dtype)
    interval = dtype_to_vec2_map[dtype]
    batch = (prod(data_shape),)
    if region_features < 1 or batch[0] % region_features:
        raise ValueError("region_features must be a positive divisor of the output count")
    num_real = dim_degree_to_coeff_len_cache[(dim, degree - 1)]
    n = dim_degree_to_coeff_len_cache[(dim, degree)] - num_real
    # JAX FFI guarantees packed row-major arrays (any dtype/dim): compile-time
    # strides keep 64-bit addresses from living through the math. Raw Warp
    # callers may pass strided views, so they keep general addressing.
    contiguous = return_jax_ffi_flag
    # The selected stage factory decides whether a checked retry exists.
    two_pass = functions.unchecked is not None
    io = create_mixed_coeff_io(2, num_real, n, dtype, batch, contiguous=contiguous)
    outer_io = create_mixed_coeff_io(2, degree, 1, dtype, batch, contiguous=contiguous)
    # Features of the same query share region addresses; no (dim, outputs)
    # broadcast buffer is needed.
    region_batch = (batch[0] // region_features,)
    region_io = create_real_coeff_io(2, dim, dtype, region_batch, contiguous=contiguous)
    # The checked fallback re-reads inputs with volatile loads: nothing from the
    # fast pass (or its inputs) has to stay live for it, keeping registers low.
    io_v = create_mixed_coeff_io(2, num_real, n, dtype, batch, volatile=True)
    region_v = create_real_coeff_io(2, dim, dtype, region_batch, volatile=True)
    r_t, a_t, z_t = io.real_t, io.intv_t, region_io.vec_t
    or_t, oa_t = outer_io.real_t, outer_io.intv_t
    wr, wa, wb = io.write_real, io.write_intv_l, io.write_intv_u
    ro, rol, rou = outer_io.read_real, outer_io.read_intv_l, outer_io.read_intv_u
    wo, wol, wou = outer_io.write_real, outer_io.write_intv_l, outer_io.write_intv_u

    @wp.func
    def region_tid(tid: wp.int32) -> wp.int32:
        return tid / wp.int32(wp.static(region_features))

    arr = wp.array2d(dtype=dtype)
    bias_arr = wp.array(dtype=dtype)
    outer_t = get_enclosure_types(dtype)[degree - 1]
    to_coefficients, from_coefficients = enclosure_coefficient_functions(dtype, degree)

    def loader(io, region_io):
        rr, ra, rb, rz = io.read_real, io.read_intv_l, io.read_intv_u, region_io.reader

        @wp.func
        def load(zl: arr, zu: arr, r: arr, al: arr, au: arr, bias: bias_arr, tid: wp.int32):
            q = region_tid(tid)
            top = a_t()
            if wp.static(not affine):
                top = rb(au, ra(al, top, tid), tid)
            lo, hi = rz(zl, z_t(), q), rz(zu, z_t(), q)
            if wp.static(converted_storage):
                for k in range(wp.static(n)):
                    value = unpack(interval(top[2 * k], top[2 * k + 1]))
                    top[2 * k] = value[0]
                    top[2 * k + 1] = value[1]
                for i in range(wp.static(dim)):
                    value = unpack(interval(lo[i], hi[i]))
                    lo[i] = value[0]
                    hi[i] = value[1]
            real = rr(r, r_t(), tid)
            if wp.static(bias_size > 0):
                # FFI outer vmap stacks complete launches, including bias buffers.
                group = tid / wp.int32(wp.static(batch[0]))
                feature = tid % wp.int32(wp.static(bias_size))
                real[0] = real[0] + bias[group * wp.int32(wp.static(bias_size)) + feature]
            return real, top, lo, hi

        return load

    load, reload = loader(io, region_io), loader(io_v, region_v)

    @wp.func
    def store(r: arr, al: arr, au: arr, real: r_t, top: a_t, tid: wp.int32):
        wr(r, real, tid)
        if wp.static(converted_storage):
            for k in range(wp.static(n)):
                value = pack(interval(top[2 * k], top[2 * k + 1]))
                top[2 * k] = value[0]
                top[2 * k + 1] = value[1]
                if wp.static(prepare_matmul > 0):
                    top[2 * k + 1] = (
                        dtype(wp.static(alpha)) * wp.abs(value[0])
                        + dtype(wp.static(beta)) * value[1]
                    )
        wa(al, top, tid)
        wb(au, top, tid)

    @wp.func
    def outer_vectors(outer: outer_t):
        real, bounds = to_coefficients(outer)
        top = oa_t()
        if wp.static(converted_storage):
            bounds = pack(bounds)
        top[0] = bounds[0]
        top[1] = bounds[1]
        return real, top

    @wp.func
    def outer_struct(real: or_t, top: oa_t) -> outer_t:
        bounds = interval(top[0], top[1])
        if wp.static(converted_storage):
            bounds = unpack(bounds)
        return from_coefficients(real, bounds)

    if mode == "enclose":

        @wp.kernel(enable_backward=False, module="unique", grid_stride=False)
        def softplus_enclose(
            zl: arr,
            zu: arr,
            bias: bias_arr,
            r: arr,
            al: arr,
            au: arr,
            out_r: arr,
            out_l: arr,
            out_u: arr,
        ):
            tid = wp.tid()
            real, top, lo, hi = load(zl, zu, r, al, au, bias, tid)
            ctx = prepare_fast(real, top, lo, hi)
            domain = ctx.domain
            if wp.static(two_pass):  # noqa: SIM102 (static pruning needs its own if)
                if wp.isnan(ctx.probe):
                    domain = prepare(real, top, lo, hi).domain
            outer = enclose(real[0], domain[0], domain[1])
            oreal, otop = outer_vectors(outer)
            wo(out_r, oreal, tid)
            wol(out_l, otop, tid)
            wou(out_u, otop, tid)

        kernel = softplus_enclose
        outputs = ["out_r", "out_l", "out_u"]
    elif mode == "compose":

        @wp.kernel(enable_backward=False, module="unique", grid_stride=False)
        def softplus_compose(
            zl: arr,
            zu: arr,
            bias: bias_arr,
            outer_r: arr,
            outer_l: arr,
            outer_u: arr,
            r: arr,
            al: arr,
            au: arr,
        ):
            tid = wp.tid()
            real, top, lo, hi = load(zl, zu, r, al, au, bias, tid)
            oreal = ro(outer_r, or_t(), tid)
            otop = rou(outer_u, rol(outer_l, oa_t(), tid), tid)
            outer = outer_struct(oreal, otop)
            ctx = prepare_fast(real, top, lo, hi)
            fast_real, fast_top, probe = compose_fast(real, top, lo, hi, outer, ctx)
            if wp.static(not two_pass):
                store(r, al, au, fast_real, fast_top, tid)
            else:
                # Stores sit in both arms so no fast result lives through the rare one.
                if wp.isnan(probe):
                    real2, top2, lo2, hi2 = reload(zl, zu, r, al, au, bias, tid)
                    ctx2 = prepare(real2, top2, lo2, hi2)
                    checked_real, checked_top, _ = compose(real2, top2, lo2, hi2, outer, ctx2)
                    store(r, al, au, checked_real, checked_top, tid)
                else:
                    store(r, al, au, fast_real, fast_top, tid)

        kernel = softplus_compose
        outputs = ["r", "al", "au"]
    else:

        @wp.func
        def fused_thread(zl: arr, zu: arr, bias: bias_arr, r: arr, al: arr, au: arr, tid: wp.int32):
            real, top, lo, hi = load(zl, zu, r, al, au, bias, tid)
            ctx = prepare_fast(real, top, lo, hi)
            outer = enclose(real[0], ctx.domain[0], ctx.domain[1])
            fast_real, fast_top, probe = compose_fast(real, top, lo, hi, outer, ctx)
            if wp.static(not two_pass):
                store(r, al, au, fast_real, fast_top, tid)
            else:
                # Stores sit in both arms so no fast result lives through the rare one.
                if wp.isnan(probe):
                    real2, top2, lo2, hi2 = reload(zl, zu, r, al, au, bias, tid)
                    ctx2 = prepare(real2, top2, lo2, hi2)
                    outer2 = enclose(real2[0], ctx2.domain[0], ctx2.domain[1])
                    checked_real, checked_top, _ = compose(real2, top2, lo2, hi2, outer2, ctx2)
                    store(r, al, au, checked_real, checked_top, tid)
                else:
                    store(r, al, au, fast_real, fast_top, tid)

        @wp.kernel(enable_backward=False, module="unique", grid_stride=False)
        def softplus_fused(zl: arr, zu: arr, bias: bias_arr, r: arr, al: arr, au: arr):
            fused_thread(zl, zu, bias, r, al, au, wp.tid())

        kernel = softplus_fused
        outputs = ["r", "al", "au"]
    if mode == "enclose":
        output_only_shapes = {
            "out_r": (degree, batch[0]),
            "out_l": (1, batch[0]),
            "out_u": (1, batch[0]),
        }
    elif affine:
        output_only_shapes = {"al": (n, batch[0]), "au": (n, batch[0])}
    else:
        output_only_shapes = None
    return wrap_ffi(
        kernel, batch, outputs, return_jax_ffi_flag, output_only_shapes=output_only_shapes
    )


@cache
def build_enclosure_kernel(primitive, dtype, degree, provider=None):
    """Standalone array wrapper for any registered scalar enclosure factory.

    Raw Warp arrays: center/lower/upper [N], fixed coefficients [degree,N],
    and top endpoints [1,N]. The same factory can be embedded without arrays.
    """
    from .registry import get_enclosure

    enclose = get_enclosure(primitive, dtype, degree, provider)
    to_coefficients, _ = enclosure_coefficient_functions(dtype, degree)
    arr = wp.array(dtype=dtype)
    matrix = wp.array2d(dtype=dtype)

    @wp.kernel(enable_backward=False, module="unique", grid_stride=False)
    def enclosure_kernel(
        center: arr,
        lower: arr,
        upper: arr,
        real: matrix,
        top_lower: matrix,
        top_upper: matrix,
    ):
        tid = wp.tid()
        fixed, top = to_coefficients(enclose(center[tid], lower[tid], upper[tid]))
        for i in range(wp.static(degree)):
            real[i, tid] = fixed[i]
        top_lower[0, tid] = top[0]
        top_upper[0, tid] = top[1]

    return enclosure_kernel
