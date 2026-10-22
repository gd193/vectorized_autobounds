"""Construct array kernels from selected register-local mathematical functions."""

from functools import cache
from math import prod

import jax.numpy as jnp
import warp as wp

from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache
from jnp_bounds.warp_kernels.common.ffi import wrap_ffi
from jnp_bounds.warp_kernels.common.io.coefficients import create_mixed_coeff_io
from jnp_bounds.warp_kernels.common.io.enclosures import (
    coefficient_reader,
    coefficient_writer,
    interval_writer,
    region_reader,
)
from jnp_bounds.warp_kernels.common.types import (
    dtype_to_vec2_map,
    enclosure_coefficient_functions,
    get_enclosure_types,
)

from .common.io.intervals import interval_codec
from .protocols import RegisterStage
from .registry import resolve_composition


def shared_columns(batch: int, name: str, features: int) -> int:
    """Column count of an input shared by `features` consecutive outputs."""
    if features < 1 or batch % features:
        raise ValueError(f"{name} must be a positive divisor of the output count")
    return batch // features


@cache
def shared_column(features: int):
    """Thread -> input column, `features` consecutive outputs per column."""

    @wp.func
    def column(tid: wp.int32) -> wp.int32:
        return tid / wp.int32(wp.static(features))

    return column


@cache
def tiled_column(columns: int, batch: int):
    """Thread -> input column, cycling through `columns` per launch of `batch`
    outputs (outer FFI vmap stacks complete launches)."""

    @wp.func
    def column(tid: wp.int32) -> wp.int32:
        launch = tid / wp.int32(wp.static(batch))
        return launch * wp.int32(wp.static(columns)) + tid % wp.int32(wp.static(columns))

    return column


def allocated_kernel(kernel, batch: int, shapes: dict, return_jax_ffi_flag: bool):
    """FFI wrapper with FFI-allocated outputs, never aliased to inputs."""
    return wrap_ffi(kernel, (batch,), list(shapes), return_jax_ffi_flag, output_only_shapes=shapes)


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
    *,
    primitive: str,
    algorithm: str,
    provider: str | None = None,
    params: tuple = (),
):
    """Coefficient-axis-first wrappers: enclose, compose, or fused.

    primitive/algorithm/provider select registered device functions; params are
    the primitive's static parameters, sorted (name, value) pairs compiled in.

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
        raise ValueError("Warp composition has not been audited for mixed precision")
    if mode not in ("enclose", "compose", "fused"):
        raise ValueError(f"Unknown composition kernel mode {mode!r}")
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
    functions = resolve_composition(primitive, dtype, dim, degree, algorithm, provider, params)
    prepare, compose = functions.checked.prepare, functions.checked.compose
    enclose = functions.enclose
    fast = functions.unchecked or functions.checked
    prepare_fast, compose_fast = fast.prepare, fast.compose
    pack, unpack = codec.device_functions(dtype)
    interval = dtype_to_vec2_map[dtype]
    batch = (prod(data_shape),)
    region_batch = shared_columns(batch[0], "region_features", region_features)
    num_real = dim_degree_to_coeff_len_cache[(dim, degree - 1)]
    n = dim_degree_to_coeff_len_cache[(dim, degree)] - num_real
    # JAX FFI guarantees packed row-major arrays (any dtype/dim): compile-time
    # strides keep 64-bit addresses from living through the math. Raw Warp
    # callers may pass strided views, so they keep general addressing.
    contiguous = return_jax_ffi_flag
    # The selected stage factory decides whether a checked retry exists.
    two_pass = functions.unchecked is not None
    outer_io = create_mixed_coeff_io(2, degree, 1, dtype, batch, contiguous=contiguous)
    or_t, oa_t = outer_io.real_t, outer_io.intv_t
    ro, rol, rou = outer_io.read_real, outer_io.read_intv_l, outer_io.read_intv_u
    wo, wol, wou = outer_io.write_real, outer_io.write_intv_l, outer_io.write_intv_u
    layout = (num_real, n)
    storage = {"interval_representation": interval_representation}

    # Features of the same query share region addresses; no (dim, outputs)
    # broadcast buffer is needed.
    region_tid = shared_column(region_features)

    arr = wp.array2d(dtype=dtype)
    bias_arr = wp.array(dtype=dtype)
    outer_t = get_enclosure_types(dtype)[degree - 1]
    to_coefficients, from_coefficients = enclosure_coefficient_functions(dtype, degree)

    def loader(**access):
        read_coefficients = coefficient_reader(
            dtype, (num_real, 0 if affine else n), layout, batch[0], **storage, **access
        )
        read_region = region_reader(dtype, dim, region_batch, **storage, **access)

        @wp.func
        def load(zl: arr, zu: arr, r: arr, al: arr, au: arr, bias: bias_arr, tid: wp.int32):
            real, top = read_coefficients(r, al, au, tid)
            lo, hi = read_region(zl, zu, region_tid(tid))
            if wp.static(bias_size > 0):
                # FFI outer vmap stacks complete launches, including bias buffers.
                group = tid / wp.int32(wp.static(batch[0]))
                feature = tid % wp.int32(wp.static(bias_size))
                real[0] = real[0] + bias[group * wp.int32(wp.static(bias_size)) + feature]
            return real, top, lo, hi

        return load

    # The checked fallback re-reads inputs with volatile loads: nothing from the
    # fast pass (or its inputs) has to stay live for it, keeping registers low.
    load, reload = loader(contiguous=contiguous), loader(volatile=True)
    store = coefficient_writer(
        dtype,
        layout,
        batch[0],
        **storage,
        contiguous=contiguous,
        prepared_matmul=(alpha, beta) if prepare_matmul else None,
    )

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
        def enclose_kernel(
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

        kernel = enclose_kernel
        outputs = ["out_r", "out_l", "out_u"]
    elif mode == "compose":

        @wp.kernel(enable_backward=False, module="unique", grid_stride=False)
        def compose_kernel(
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

        kernel = compose_kernel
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
        def fused_kernel(zl: arr, zu: arr, bias: bias_arr, r: arr, al: arr, au: arr):
            fused_thread(zl, zu, bias, r, al, au, wp.tid())

        kernel = fused_kernel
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


def input_columns(batch: int, columns: tuple[str, int]):
    """(stored column count, thread->column map) of one input of a stage kernel.

    ("shared", f): f consecutive outputs share a column (f == batch broadcasts one).
    ("tiled", c): each launch cycles through c columns, e.g. one polynomial per box.
    """
    kind, count = columns
    if kind == "shared":
        return shared_columns(batch, "shared column count", count), shared_column(count)
    if kind == "tiled":
        if count < 1 or batch % count:
            raise ValueError("tiled column count must be a positive divisor of the output count")
        return count, tiled_column(count, batch)
    raise ValueError(f"unknown column mapping {kind!r}")


@cache
def build_stage_kernel(
    stage: RegisterStage,
    jnp_dtype,
    dim: int,
    batch: int,
    stored: tuple[tuple[int, int], ...],
    columns: tuple[tuple[str, int], ...],
    region_columns: tuple[str, int] = ("shared", 1),
    *,
    interval_representation="endpoints",
    return_jax_ffi_flag=True,
):
    """Array kernel for one register stage: read operands and box, apply, write.

    Operands are [coefficients, columns] buffers in their stored layouts,
    normalized to the stage's layouts in registers; regions are [D, columns].
    Outputs are FFI-allocated: the stage's enclosure layout, or one interval.
    """
    if (len(stage.operands), stage.output is None) not in ((2, False), (1, True)):
        raise NotImplementedError("Stage kernels exist for binary enclosure and unary range stages")
    if not len(stored) == len(columns) == len(stage.operands):
        raise ValueError("Each stage operand needs a stored layout and a column mapping")
    dtype = wp.dtype_from_jax(jnp_dtype)
    storage = {
        "interval_representation": interval_representation,
        "contiguous": return_jax_ffi_flag,
    }
    reads, maps = [], []
    for layout, target, mapping in zip(stored, stage.operands, columns, strict=True):
        count, column = input_columns(batch, mapping)
        reads.append(coefficient_reader(dtype, layout, target, count, **storage))
        maps.append(column)
    count, region_column = input_columns(batch, region_columns)
    read_region = region_reader(dtype, dim, count, **storage)
    apply = stage.function
    arr = wp.array2d(dtype=dtype)
    read_a, column_a = reads[0], maps[0]
    # Kernel signatures are fixed, so each operand count/output kind needs a
    # template; add one when a stage needs it.
    if stage.output is None:
        write = interval_writer(dtype, batch, **storage)
        shapes = {"lower": (1, batch), "upper": (1, batch)}

        @wp.kernel(enable_backward=False, module="unique", grid_stride=False)
        def unary_interval_stage(
            zl: arr, zu: arr, ar: arr, al: arr, au: arr, lower: arr, upper: arr
        ):
            tid = wp.tid()
            r1, a1 = read_a(ar, al, au, column_a(tid))
            lo, hi = read_region(zl, zu, region_column(tid))
            write(lower, upper, apply(r1, a1, lo, hi), tid)

        kernel = unary_interval_stage
    else:
        read_b, column_b = reads[1], maps[1]
        write = coefficient_writer(dtype, stage.output, batch, **storage)
        fixed, count = stage.output
        shapes = {"out_r": (fixed, batch), "out_l": (count, batch), "out_u": (count, batch)}

        @wp.kernel(enable_backward=False, module="unique", grid_stride=False)
        def binary_enclosure_stage(
            zl: arr,
            zu: arr,
            ar: arr,
            al: arr,
            au: arr,
            br: arr,
            bl: arr,
            bu: arr,
            out_r: arr,
            out_l: arr,
            out_u: arr,
        ):
            tid = wp.tid()
            r1, a1 = read_a(ar, al, au, column_a(tid))
            r2, a2 = read_b(br, bl, bu, column_b(tid))
            lo, hi = read_region(zl, zu, region_column(tid))
            real, top = apply(r1, a1, r2, a2, lo, hi)
            write(out_r, out_l, out_u, real, top, tid)

        kernel = binary_enclosure_stage
    return allocated_kernel(kernel, batch, shapes, return_jax_ffi_flag)


@cache
def build_enclosure_kernel(primitive, dtype, degree, provider=None, params=()):
    """Standalone array wrapper for any registered scalar enclosure factory.

    Raw Warp arrays: center/lower/upper [N], fixed coefficients [degree,N],
    and top endpoints [1,N]. The same factory can be embedded without arrays.
    """
    from .registry import get_enclosure

    enclose = get_enclosure(primitive, dtype, degree, provider, params)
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


@cache
def build_ray_roots_kernel(
    dtype,
    dim,
    degree,
    batch,
    stored,
    direction_features,
    interval_representation,
    lower_open,
    *,
    return_jax_ffi_flag=True,
):
    """Load once, restrict and solve in registers, store only root results.

    FFI uses contiguous shared I/O; raw Warp launches also support strided views.
    """
    from jnp_bounds.polynomial_roots import RootStatus

    from .common.io.coefficients import create_real_coeff_io
    from .common.polynomial_roots import real_root_function, restriction_function

    fixed = dim_degree_to_coeff_len_cache[dim, degree - 1]
    count = dim_degree_to_coeff_len_cache[dim, degree] - fixed
    read = coefficient_reader(
        dtype,
        stored,
        (fixed, count),
        batch,
        interval_representation=interval_representation,
        contiguous=return_jax_ffi_flag,
    )
    direction_columns = shared_columns(batch, "direction_features", direction_features)
    direction_column = shared_column(direction_features)
    direction_io = create_real_coeff_io(
        2, dim, dtype, (direction_columns,), contiguous=return_jax_ffi_flag
    )
    query_io = create_real_coeff_io(2, 4, dtype, (batch,), contiguous=return_jax_ffi_flag)
    root_io = create_real_coeff_io(2, 3, dtype, (batch,), contiguous=return_jax_ffi_flag)
    status_io = create_real_coeff_io(2, 1, wp.int32, (batch,), contiguous=return_jax_ffi_flag)
    read_direction, direction_t = direction_io.reader, direction_io.vec_t
    read_query, query_t = query_io.reader, query_io.vec_t
    write_roots, write_status, status_t = root_io.writer, status_io.writer, status_io.vec_t
    restrict = restriction_function(dtype, dim, degree, stored[1] > 0)
    solve = real_root_function(dtype, degree, lower_open)
    arr = wp.array2d(dtype=dtype)
    invalid_status = int(RootStatus.INVALID_INPUT)

    @wp.kernel(enable_backward=False, module="unique", grid_stride=False)
    def ray_roots(
        real: arr,
        lower: arr,
        upper: arr,
        directions: arr,
        queries: arr,
        roots: arr,
        status: wp.array2d(dtype=wp.int32),
    ):
        tid = wp.tid()
        r, top = read(real, lower, upper, tid)
        direction = read_direction(directions, direction_t(), direction_column(tid))
        query = read_query(queries, query_t(), tid)
        line, endpoint = restrict(r, top, direction)
        selected = endpoint[0]
        if query[0] == dtype(1):
            selected = endpoint[1]
        d, e, b, a = line[0] - query[3], selected, dtype(0), dtype(0)
        if wp.static(degree == 2):
            e, b = line[1], selected
        elif wp.static(degree == 3):
            e, b, a = line[1], line[2], selected
        result, code = solve(d, e, b, a, query[1], query[2])
        if not (query[1] >= dtype(0) and (query[0] == dtype(1) or query[0] == dtype(-1))):
            result = root_io.vec_t(dtype(wp.nan))
            code = wp.int32(wp.static(invalid_status))
        write_roots(roots, result, tid)
        write_status(status, status_t(code), tid)

    return allocated_kernel(
        ray_roots, batch, {"roots": (3, batch), "status": (1, batch)}, return_jax_ffi_flag
    )


@cache
def build_cubic_bound_kernel(dtype, batch, steps, *, return_jax_ffi_flag=True):
    """Shared scalar I/O and FFI/raw launch for the register-local cubic bound."""
    from .common.io.coefficients import create_real_coeff_io
    from .common.polynomial_roots import cubic_bound_function

    inputs = create_real_coeff_io(2, 4, dtype, (batch,), contiguous=return_jax_ffi_flag)
    output = create_real_coeff_io(2, 1, dtype, (batch,), contiguous=return_jax_ffi_flag)
    read, input_t = inputs.reader, inputs.vec_t
    write, output_t = output.writer, output.vec_t
    solve = cubic_bound_function(dtype, steps)
    arr = wp.array2d(dtype=dtype)

    @wp.kernel(enable_backward=False, module="unique", grid_stride=False)
    def bound(coefficients: arr, radius: arr):
        tid = wp.tid()
        k = read(coefficients, input_t(), tid)
        write(radius, output_t(solve(k[0], k[1], k[2], k[3])), tid)

    return allocated_kernel(bound, batch, {"radius": (1, batch)}, return_jax_ffi_flag)


@cache
def build_quadratic_distance_kernel(dtype, dim, batch, steps, *, return_jax_ffi_flag=True):
    """Shared vector/scalar I/O and FFI/raw launch for quadratic distance."""
    from .common.io.coefficients import create_real_coeff_io
    from .common.polynomial_roots import quadratic_distance_function

    vectors = create_real_coeff_io(2, dim, dtype, (batch,), contiguous=return_jax_ffi_flag)
    scalars = create_real_coeff_io(2, 2, dtype, (batch,), contiguous=return_jax_ffi_flag)
    output = create_real_coeff_io(2, 1, dtype, (batch,), contiguous=return_jax_ffi_flag)
    read_vector, vector_t = vectors.reader, vectors.vec_t
    read_scalar, scalar_t = scalars.reader, scalars.vec_t
    write, output_t = output.writer, output.vec_t
    solve = quadratic_distance_function(dtype, dim, steps)
    arr = wp.array2d(dtype=dtype)

    @wp.kernel(enable_backward=False, module="unique", grid_stride=False)
    def distance(gradient: arr, eigenvalues: arr, parameters: arr, radius: arr):
        tid = wp.tid()
        v = read_vector(gradient, vector_t(), tid)
        lam = read_vector(eigenvalues, vector_t(), tid)
        p = read_scalar(parameters, scalar_t(), tid)
        write(radius, output_t(solve(p[0], v, lam, p[1])), tid)

    return allocated_kernel(distance, batch, {"radius": (1, batch)}, return_jax_ffi_flag)
