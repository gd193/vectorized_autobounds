"""Opt-in quadratic Softplus: reusable per-thread math and thin launch wrappers.

Coefficient order is the existing grlex order. Region buffers use coordinate
order, coefficient axis first, and may vary for every query/output. A region
shared by all outputs of a query (the usual trust region) is passed as one
column instead of being broadcast. No term axis, search, global scratch, or
runtime arithmetic plan is introduced.
"""

from functools import cache, partial
from math import prod

import jax.numpy as jnp
import warp as wp

from jnp_bounds._softplus_composition import _quadratic_layout
from jnp_bounds.warp_kernels.enclosures.softplus import softplus_functions
from jnp_bounds.warp_kernels.interval_arithmetic import (
    corrected_interval_arithmetic,
    midpoint_radius_functions,
)
from jnp_bounds.warp_kernels.utils.coeff_io import create_mixed_coeff_io, create_real_coeff_io
from jnp_bounds.warp_kernels.utils.misc import wrap_ffi
from jnp_bounds.warp_kernels.utils.types import dtype_to_vec2_map, get_enclosure_types


@cache
def softplus_composition_functions(dtype, dim, unchecked=False):
    """Return (prepare, enclose, compose) for embedding in arbitrary kernels.

    prepare(real, top, region_lower, region_upper) supplies the elemental
    domain and secant context. enclose(c, domain_lo, domain_hi) is independent.
    compose(real, top, region_lower, region_upper, outer, context) returns
    real/top vectors and a probe. top interleaves lower/upper endpoints. All
    work is local. Inputs are ordered intervals; lo/hi are offsets from the
    center. Use default non-fast-math compilation for directed endpoints.

    unchecked=True uses interval products without per-operation NaN branches.
    The caller must redo prepare/enclose/compose checked if the probe is NaN
    (an exceptional product or endpoint sum). Ordinary arithmetic can contract
    differently with FMA, so cross-kernel bitwise identity is not promised.
    Checked probes are unused. dim=1 stays checked: its square() can drop NaN.
    """
    if dim not in (1, 2, 3):
        raise ValueError("Softplus composition supports dimensions 1, 2, 3")
    if unchecked and dim == 1:
        return softplus_composition_functions(dtype, dim)
    enclose, secant = softplus_functions(dtype)
    add, points, point, mul, square, mul_nonneg, nonneg_mul, point_nonneg = (
        corrected_interval_arithmetic(
            dtype, predicate_products=dim == 3 and dtype == wp.float32, unchecked=unchecked
        )
    )
    interval = dtype_to_vec2_map[dtype]
    axes, pairs = _quadratic_layout(dim)
    indices = tuple(1 + axes.index(i) for i in range(dim))
    n = len(pairs)
    real_t = wp.types.vector(length=dim + 1, dtype=dtype)
    top_t = wp.types.vector(length=2 * n, dtype=dtype)
    region_t = wp.types.vector(length=dim, dtype=dtype)
    _, outer_t, _ = get_enclosure_types(dtype)

    @wp.struct
    class Context:
        linear: interval
        full: interval
        domain: interval

    @wp.func
    def prepare(r: real_t, a: top_t, lo: region_t, hi: region_t) -> Context:
        linear = interval(dtype(0), dtype(0))
        quadratic = interval(dtype(0), dtype(0))
        for i in range(wp.static(dim)):
            linear = add(linear, point(interval(lo[i], hi[i]), r[wp.static(indices[i])]))
        linear = add(interval(r[0], r[0]), linear)
        for k in range(wp.static(n)):
            i, j = wp.static(pairs[k][0]), wp.static(pairs[k][1])
            monomial = interval(dtype(0), dtype(0))
            if wp.static(i == j):
                monomial = square(interval(lo[i], hi[i]))
            else:
                monomial = mul(interval(lo[i], hi[i]), interval(lo[j], hi[j]))
            ak = interval(a[2 * k], a[2 * k + 1])
            if wp.static(i == j):
                # square() returns 0 <= lower <= upper.
                quadratic = add(quadratic, mul_nonneg(ak, monomial))
            else:
                quadratic = add(quadratic, mul(ak, monomial))
        full = add(linear, quadratic)
        domain = interval(wp.min(r[0], linear[0]), wp.max(r[0], linear[1]))
        if wp.static(dim == 1):
            domain = interval(wp.min(domain[0], full[0]), wp.max(domain[1], full[1]))
        return Context(linear, full, domain)

    @wp.func
    def compose(r: real_t, a: top_t, lo: region_t, hi: region_t, outer: outer_t, ctx: Context):
        result = real_t()
        result[0] = outer.p0
        for i in range(wp.static(dim)):
            result[i + 1] = outer.p1 * r[i + 1]
        p = interval(wp.max(dtype(0), outer.p2_l), wp.min(dtype(0.125), outer.p2_u))
        top = top_t()
        # NaN reaches these sums before any min/max could drop it.
        probe = ctx.linear[0] + ctx.linear[1] + ctx.full[0] + ctx.full[1]
        if wp.static(dim == 1):
            g = r[1]
            z = interval(lo[0], hi[0])
            left = square(add(interval(g, g), point(z, a[0])))
            right = square(add(interval(g, g), point(z, a[1])))
            lower = add(points(outer.p1, a[0]), points(p[0], left[0]))
            upper = add(points(outer.p1, a[1]), points(p[1], right[1]))
            cap = add(
                point(points(p[1], g), g), interval(wp.max(a[1], dtype(0)), wp.max(a[1], dtype(0)))
            )
            top[0] = lower[0]
            top[1] = wp.min(upper[1], cap[1])
        else:
            # TODO: audit endpoint ordering for tiny boxes: native secant
            # rounding can invert these endpoints by one ULP.
            d = interval(secant(ctx.linear[0], ctx.full[0]), secant(ctx.linear[1], ctx.full[1]))
            # Softplus secant slopes lie in (0, 1): clamp (keeping -0) to use
            # the nonnegative product. Only rounding outside [0, 1] is removed.
            d = interval(
                wp.where(d[0] < dtype(0), dtype(0), wp.where(d[0] > dtype(1), dtype(1), d[0])),
                wp.where(d[1] < dtype(0), dtype(0), wp.where(d[1] > dtype(1), dtype(1), d[1])),
            )
            alternative = top_t()
            extent = region_t()
            scale = dtype(0)
            for i in range(wp.static(dim)):
                extent[i] = wp.max(wp.abs(lo[i]), wp.abs(hi[i]))
                scale = wp.max(scale, extent[i])
            if scale == dtype(0):
                scale = dtype(1)
            for i in range(wp.static(dim)):
                extent[i] = extent[i] / scale
            width, alt_width = dtype(0), dtype(0)
            for k in range(wp.static(n)):
                i, j = wp.static(pairs[k][0]), wp.static(pairs[k][1])
                ai = interval(a[2 * k], a[2 * k + 1])
                curve = point(point(p, r[wp.static(indices[i])]), r[wp.static(indices[j])])
                if wp.static(i != j):
                    curve = point(curve, dtype(2))
                value = add(curve, nonneg_mul(d, ai))
                base = point_nonneg(ai, outer.p1)  # p1 = exp(...) >= 0
                probe += value[0] + value[1] + base[0] + base[1]
                candidate = interval(wp.min(base[0], value[0]), wp.max(base[1], value[1]))
                if wp.static(i == j):
                    candidate = interval(wp.min(base[0], value[1]), value[1])
                top[2 * k] = value[0]
                top[2 * k + 1] = value[1]
                alternative[2 * k] = candidate[0]
                alternative[2 * k + 1] = candidate[1]
                weight = extent[i] * extent[j]
                width += (value[1] - value[0]) * weight
                alt_width += (candidate[1] - candidate[0]) * weight
            if alt_width < width:
                top = alternative
        return result, top, probe

    return prepare, enclose, compose


@cache
def build_softplus_kernel(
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
):
    """Coefficient-axis-first wrappers: enclose, compose, or fused.

    Arrays are flattened to (coefficients, prod(data_shape)) by the caller.
    Region arrays have the same trailing query shape, including under vmap,
    with each region column shared by region_features consecutive outputs.
    Affine inputs have no quadratic buffer to read: zero coefficients are
    constructed in registers, and the quadratic outputs are allocated by FFI.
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
    if interval_representation not in ("endpoints", "midpoint_radius"):
        raise ValueError(f"Unknown interval representation {interval_representation!r}")
    midrad = interval_representation == "midpoint_radius"
    if prepare_matmul and not (
        mode == "fused" and midrad and dim == 3 and jnp.dtype(jnp_dtype) == jnp.dtype(jnp.float32)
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
    pack, unpack = midpoint_radius_functions(dtype)
    interval = dtype_to_vec2_map[dtype]
    prepare, enclose, compose = softplus_composition_functions(dtype, dim)
    prepare_fast, _, compose_fast = softplus_composition_functions(dtype, dim, unchecked=True)
    batch = (prod(data_shape),)
    if region_features < 1 or batch[0] % region_features:
        raise ValueError("region_features must be a positive divisor of the output count")
    n = dim * (dim + 1) // 2
    # JAX FFI guarantees packed row-major arrays (any dtype/dim): compile-time
    # strides keep 64-bit addresses from living through the math. Raw Warp
    # callers may pass strided views, so they keep general addressing.
    contiguous = return_jax_ffi_flag
    # dim=1 has no unchecked pass (see softplus_composition_functions).
    two_pass = dim > 1
    io = create_mixed_coeff_io(2, dim + 1, n, dtype, batch, contiguous=contiguous)
    outer_io = create_mixed_coeff_io(2, 2, 1, dtype, batch, contiguous=contiguous)
    # Features of the same query share region addresses; no (dim, outputs)
    # broadcast buffer is needed.
    region_batch = (batch[0] // region_features,)
    region_io = create_real_coeff_io(2, dim, dtype, region_batch, contiguous=contiguous)
    # The checked fallback re-reads inputs with volatile loads: nothing from the
    # fast pass (or its inputs) has to stay live for it, keeping registers low.
    io_v = create_mixed_coeff_io(2, dim + 1, n, dtype, batch, volatile=True)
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
    _, outer_t, _ = get_enclosure_types(dtype)

    def loader(io, region_io):
        rr, ra, rb, rz = io.read_real, io.read_intv_l, io.read_intv_u, region_io.reader

        @wp.func
        def load(zl: arr, zu: arr, r: arr, al: arr, au: arr, bias: bias_arr, tid: wp.int32):
            q = region_tid(tid)
            top = a_t()
            if wp.static(not affine):
                top = rb(au, ra(al, top, tid), tid)
            lo, hi = rz(zl, z_t(), q), rz(zu, z_t(), q)
            if wp.static(midrad):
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
        if wp.static(midrad):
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
                if wp.isnan(ctx.linear[0] + ctx.linear[1] + ctx.full[0] + ctx.full[1]):
                    domain = prepare(real, top, lo, hi).domain
            outer = enclose(real[0], domain[0], domain[1])
            oreal, otop = or_t(), oa_t()
            oreal[0] = outer.p0
            oreal[1] = outer.p1
            bounds = interval(outer.p2_l, outer.p2_u)
            if wp.static(midrad):
                bounds = pack(bounds)
            otop[0] = bounds[0]
            otop[1] = bounds[1]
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
            bounds = interval(otop[0], otop[1])
            if wp.static(midrad):
                bounds = unpack(bounds)
            outer = outer_t(oreal[0], oreal[1], bounds[0], bounds[1])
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
            "out_r": (2, batch[0]),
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


def compose_softplus_warp(
    inner, region, *, fused, compute_dtype=None, batched=False, bias=None, prepare_matmul=0
):
    """JAX-facing adapter; reshape/broadcast only, no duplicate device math.

    prepare_matmul returns a PreparedMatmulPolynomial for the next dot, not
    an enclosure. Its Q buffer must not be interpreted as an interval radius.
    Like the ND JAX algorithm, recompute the domain rather than trusting an
    optional full-range hint. Affine inputs carry an empty quadratic block;
    its exact-zero coefficients are constructed inside the kernel.
    With batched=True, coefficients are [C,B,...] and regions [B,D]; only
    the small region buffer is transposed, never the coefficient arrays.
    """
    from jnp_bounds import interval_arithmetic as ia
    from jnp_bounds.mixed_polynomials_arithmetic import PreparedMatmulPolynomial
    from jnp_bounds.types import MidpointRadius, MixedIntervalPolynomial

    if prepare_matmul and not fused:
        raise ValueError("Prepared matmul output requires fused Softplus")
    dtype = inner.real_coeffs.dtype
    dim = region.shape[1] if batched else region.shape[0]
    shape = inner.real_coeffs.shape[1:]
    n = dim * (dim + 1) // 2
    batch = prod(shape)
    # Feature-only bias repeats across queries; never materialize a [B,H] buffer.
    feature_shape = shape[1:] if batched else shape
    if bias is not None:
        if bias.dtype != dtype:
            raise TypeError("Softplus bias must have the coefficient dtype")
        bias = (bias if bias.ndim == 0 else jnp.broadcast_to(bias, feature_shape)).reshape(-1)
    else:
        bias = jnp.empty((0,), dtype=dtype)
    real = inner.real_coeffs.reshape(dim + 1, batch)
    affine = inner.num_interval_coeffs == 0
    midrad = isinstance(inner.interval_coeffs, MidpointRadius)
    # Native storage crosses the FFI boundary; conversions happen in registers.
    if midrad:
        region = ia.convert(region, MidpointRadius)
        components = (inner.interval_coeffs.midpoint, inner.interval_coeffs.radius)
        region_lower, region_upper = region.midpoint, region.radius
    else:
        components = ia.endpoints(inner.interval_coeffs)
        region_lower, region_upper = ia.endpoints(region)
    lower, upper = (x.reshape(0 if affine else n, batch) for x in components)
    coeff_inputs = (real,) if affine else (real, lower, upper)
    if batched:
        if not shape or region.shape != (shape[0], dim):
            raise ValueError("Query regions must be [B,D] for coefficients [C,B,...]")
        region_features = prod(shape[1:])
        zl, zu = region_lower.T, region_upper.T
    elif prod(region.shape[1:]) == 1:
        region_features = batch
        zl, zu = region_lower.reshape(dim, 1), region_upper.reshape(dim, 1)
    else:
        region_features = 1
        region_shape = (dim,) + (1,) * (len(shape) + 1 - region.ndim) + region.shape[1:]
        zl, zu = (
            jnp.broadcast_to(z.reshape(region_shape), (dim, *shape)).reshape(dim, batch)
            for z in (region_lower, region_upper)
        )
    build = partial(
        build_softplus_kernel,
        compute_dtype=compute_dtype,
        region_features=region_features,
        affine=affine,
        bias_size=bias.size,
        prepare_matmul=prepare_matmul,
        interval_representation="midpoint_radius" if midrad else "endpoints",
    )
    if fused:
        result = build(shape, dtype, dim, "fused")(zl, zu, bias, *coeff_inputs)
    else:
        outer = build(shape, dtype, dim, "enclose")(zl, zu, bias, real, lower, upper)
        result = build(shape, dtype, dim, "compose")(zl, zu, bias, *outer, *coeff_inputs)
    r, lo, hi = result
    if prepare_matmul:
        return PreparedMatmulPolynomial(
            r.reshape(dim + 1, *shape),
            ia.PreparedMatmulOperand(lo.reshape(n, *shape), hi.reshape(n, *shape), prepare_matmul),
        )
    return MixedIntervalPolynomial.create(
        r.reshape(dim + 1, *shape),
        (
            MidpointRadius(lo.reshape(n, *shape), hi.reshape(n, *shape))
            if midrad
            else ia.from_endpoints(
                lo.reshape(n, *shape), hi.reshape(n, *shape), like=inner.interval_coeffs
            )
        ),
        dim=dim,
    )
