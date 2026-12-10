"""Construct array kernels from selected register-local mathematical functions."""

import linecache
from functools import cache
from math import prod
from typing import Any

import warp as wp

from jnp_bounds.primitives.composition import (
    working_coefficient_layout,
)
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache
from jnp_bounds.warp_kernels.common.ffi import wrap_ffi
from jnp_bounds.warp_kernels.common.io.arrays import array_reader, array_writer
from jnp_bounds.warp_kernels.common.io.enclosures import (
    coefficient_reader,
    coefficient_writer,
    interval_writer,
    prepared_output_addressing,
    region_reader,
    value_range_reader,
)
from jnp_bounds.warp_kernels.common.types import (
    dtype_to_vec2_map,
)

from .common.io.intervals import interval_codec
from .protocols import RegisterStage, as_warp_dtype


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


def _group_kernel(name, thread, argnames, aliases=None, *, build_options=None):
    """Generate the active launch signature."""
    aliases = aliases or {}
    buffers = list(thread.input_types)[:-1]
    operands = [aliases.get(arg, arg) for arg in buffers]
    parameters = ", ".join(f"{arg}: type_{arg}" for arg in argnames)
    call = f"thread({', '.join(operands)}, tid)"
    filename = f"<{__name__}.{name}({','.join(argnames)})>"
    source = f"def {name}({parameters}):\n    tid = wp.tid()\n    {call}\n"
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
    namespace = {
        "__name__": __name__,
        "wp": wp,
        "thread": thread,
    }
    for formal, actual in zip(buffers, operands, strict=True):
        namespace[f"type_{actual}"] = thread.input_types[formal]
    exec(compile(source, filename, "exec", dont_inherit=True), namespace)
    return wp.kernel(enable_backward=False, module="unique", grid_stride=False,
                     module_options={"extra_build_options": build_options})(namespace[name])


def build_composition_kernel(
    plan,
    batch: int,
    *,
    return_jax_ffi_flag: bool = True,
    region_features: int = 1,
    bias_size: int = 0,
    range_layout: tuple[tuple[int, int], ...] | None = None,
    return_value_range: bool = False,
):
    """Build a register composition with its coefficient and region I/O."""
    if plan.backend != "warp":
        raise ValueError("Warp kernel requires a Warp plan")
    composition = plan.composition
    dtype = as_warp_dtype(composition.dtype)
    codec = interval_codec(plan.representation)
    if bool(bias_size) != plan.has_bias:
        raise ValueError("Bias buffer must match the composition plan")
    batch = int(batch)
    contraction = plan.contraction
    contraction_size, addressing = 0, ()
    if contraction is not None:
        data_size = prod(contraction.data_shape)
        if not data_size or batch % data_size:
            raise ValueError("Prepared contraction shape must divide the output count")
        contraction_size = contraction.size
        if codec.packed_prepared:
            addressing = prepared_output_addressing(contraction, batch // data_size)
    return _build_composition_kernel(
        plan.composition.warp,
        int(composition.dim),
        int(composition.degree),
        tuple(map(int, composition.stored)),
        batch,
        dtype,
        bool(return_jax_ffi_flag),
        int(region_features),
        codec.representation,
        int(bias_size),
        int(contraction_size),
        None if range_layout is None else tuple(tuple(map(int, axis)) for axis in range_layout),
        bool(return_value_range),
        tuple(tuple(map(int, axis)) for axis in addressing),
    )


@cache
def _build_composition_kernel(
    compose_thread,
    dim,
    degree,
    stored,
    batch,
    dtype,
    contiguous,
    region_features,
    interval_representation,
    bias_size,
    contraction_size,
    range_layout,
    return_value_range,
    prepared_addressing,
):
    from .composition.nodes import layout as register_layout

    if bias_size < 0 or (bias_size and batch % bias_size):
        raise ValueError("bias_size must divide the flattened output count")
    types = register_layout(dtype, dim, degree)
    enclosure, box, interval = types.enclosure, types.box, types.interval

    region_batch = shared_columns(batch, "region_features", region_features)
    region_tid = shared_column(region_features)
    num_real, n = working_coefficient_layout(dim, degree)
    layout = (num_real, n)
    arr = wp.array2d(dtype=dtype)
    bias_arr = wp.array(dtype=dtype) if bias_size else arr

    def loader():
        read_coefficients = coefficient_reader(
            dtype,
            stored,
            layout,
            batch,
            interval_representation=interval_representation,
            contiguous=contiguous,
        )
        read_region = region_reader(
            dtype,
            dim,
            region_batch,
            interval_representation=interval_representation,
            contiguous=contiguous,
        )
        read_range = (
            value_range_reader(
                dtype, batch, range_layout, interval_representation=interval_representation,
                contiguous=contiguous,
            )
            if range_layout is not None
            else None
        )

        @wp.func
        def load(
            zl: arr,
            zu: arr,
            r: arr,
            al: arr,
            au: arr,
            bias: bias_arr,
            actual_l: arr,
            actual_u: arr,
            tid: wp.int32,
        ):
            real, top = read_coefficients(r, al, au, tid)
            lo, hi = read_region(zl, zu, region_tid(tid))
            if wp.static(bias_size > 0):
                batch_index = tid / wp.int32(wp.static(batch))
                feature = tid % wp.int32(wp.static(bias_size))
                real[0] = real[0] + bias[batch_index * wp.int32(wp.static(bias_size)) + feature]
            supplied = interval(dtype(-wp.inf), dtype(wp.inf))
            if wp.static(read_range is not None):
                supplied = read_range(actual_l, actual_u, tid)
            return real, top, lo, hi, supplied

        return load

    load = loader()
    shared = ["zl", "zu"]
    if bias_size:
        shared.append("bias")
    if range_layout is not None:
        shared.extend(("actual_l", "actual_u"))

    codec = interval_codec(interval_representation)
    packed_output = bool(contraction_size and codec.packed_prepared)
    store_fixed, store_top = coefficient_writer(
        dtype,
        layout,
        batch,
        interval_representation=interval_representation,
        contiguous=contiguous,
        contraction_size=contraction_size,
        addressing=prepared_addressing,
    )
    store_range = (
        interval_writer(dtype, batch, interval_representation=interval_representation, contiguous=contiguous)
        if return_value_range else None
    )
    @wp.func
    def compose_one(
        zl: arr,
        zu: arr,
        bias: bias_arr,
        actual_l: arr,
        actual_u: arr,
        in_r: arr,
        out_r: arr,
        al: arr,
        au: arr,
        out_top_a: arr,
        out_y_l: arr,
        out_y_u: arr,
        tid: wp.int32,
    ):
        real, top, lo, hi, admitted = load(zl, zu, in_r, al, au, bias, actual_l, actual_u, tid)
        output, value_range = compose_thread(enclosure(real, top), box(lo, hi), admitted)
        store_fixed(out_r, output.fixed, tid)
        if wp.static(return_value_range):
            store_range(out_y_l, out_y_u, value_range, tid)
        if wp.static(packed_output):
            store_top(out_top_a, output.remainder, tid)
        else:
            store_top(out_top_a, au, output.remainder, tid)

    separate_real = stored[0] != num_real
    argnames = shared
    argnames += ["in_r", "out_r"] if separate_real else ["r"]
    outputs = ["out_r" if separate_real else "r"]
    shapes = {"out_r": (num_real, batch)} if separate_real else {}
    if packed_output:
        if stored[1]:
            argnames += ["al", "au"]
        argnames.append("packed")
        outputs.append("packed")
        shapes["packed"] = (n, codec.prepared_components * batch)
    else:
        argnames += ["al", "au"]
        outputs += ["al", "au"]
        if not stored[1]:
            shapes.update(al=(n, batch), au=(n, batch))
    if return_value_range:
        outputs += ["out_y_l", "out_y_u"]
        argnames += ["out_y_l", "out_y_u"]
        shapes.update(out_y_l=(1, batch), out_y_u=(1, batch))
    aliases = {
        k: "zl" for k in ("bias", "actual_l", "actual_u", "out_y_l", "out_y_u") if k not in argnames
    }
    if packed_output:
        aliases["out_top_a"] = "packed"
        if not stored[1]:
            aliases.update(al="zl", au="zl")
    else:
        aliases["out_top_a"] = "al"
    if not separate_real:
        aliases.update(in_r="r", out_r="r")
    kernel = _group_kernel("compose_kernel", compose_one, argnames, aliases,
                           build_options=compose_thread.module.options["extra_build_options"])
    launch = wrap_ffi(kernel, (batch,), outputs, contiguous, output_only_shapes=shapes or None)
    return launch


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


def build_stage_kernel(
    stage: RegisterStage,
    dtype: Any,
    dim: int,
    batch: int,
    stored: tuple[tuple[int, int], ...],
    columns: tuple[tuple[str, int], ...],
    region_columns: tuple[str, int] = ("shared", 1),
    *,
    interval_representation: str | type,
    return_jax_ffi_flag: bool = True,
) -> Any:
    """Build an array kernel for one register stage."""
    codec = interval_codec(interval_representation)
    return _build_stage_kernel(
        stage,
        as_warp_dtype(dtype),
        int(dim),
        int(batch),
        tuple(tuple(map(int, layout)) for layout in stored),
        tuple((kind, int(size)) for kind, size in columns),
        (region_columns[0], int(region_columns[1])),
        interval_representation=codec.representation,
        return_jax_ffi_flag=bool(return_jax_ffi_flag),
    )


@cache
def _build_stage_kernel(
    stage: RegisterStage,
    dtype: type,
    dim: int,
    batch: int,
    stored: tuple[tuple[int, int], ...],
    columns: tuple[tuple[str, int], ...],
    region_columns: tuple[str, int] = ("shared", 1),
    *,
    interval_representation: str | type,
    return_jax_ffi_flag: bool = True,
) -> Any:
    """Array kernel for one register stage: read operands and box, apply, write.

    Operands are [coefficients, columns] buffers in their stored layouts,
    normalized to the stage's layouts in registers; regions are [D, columns].
    Outputs are FFI-allocated: the stage's enclosure layout, or one interval.
    """
    if (len(stage.operands), stage.output is None) not in ((2, False), (1, True)):
        raise NotImplementedError("Stage kernels exist for binary enclosure and unary range stages")
    if not len(stored) == len(columns) == len(stage.operands):
        raise ValueError("Each stage operand needs a stored layout and a column mapping")
    storage: dict[str, Any] = {
        "interval_representation": interval_representation,
        "contiguous": return_jax_ffi_flag,
    }
    reads, maps = [], []
    for layout, target, mapping in zip(stored, stage.operands, columns, strict=True):
        count, column = input_columns(batch, mapping)
        reads.append(
            coefficient_reader(
                dtype,
                layout,
                target,
                count,
                **storage,
            )
        )
        maps.append(column)
    count, region_column = input_columns(batch, region_columns)
    read_region = region_reader(
        dtype,
        dim,
        count,
        interval_representation=interval_representation,
        contiguous=return_jax_ffi_flag,
    )
    apply = stage.function
    arr = wp.array2d(dtype=dtype)
    read_a, column_a = reads[0], maps[0]
    args = ["zl", "zu"]
    aliases = {}
    for prefix, (_, num_intervals) in zip("ab", stored, strict=False):
        fixed_name, lower, upper = (prefix + suffix for suffix in "rlu")
        args.append(fixed_name)
        if num_intervals:
            args.extend((lower, upper))
        else:
            aliases.update({lower: fixed_name, upper: fixed_name})
    if stage.output is None:
        write = interval_writer(dtype, batch, **storage)
        shapes = {"lower": (1, batch), "upper": (1, batch)}

        @wp.func
        def stage_one(
            zl: arr, zu: arr, ar: arr, al: arr, au: arr, lower: arr, upper: arr, tid: wp.int32
        ):
            r1, a1 = read_a(ar, al, au, column_a(tid))
            lo, hi = read_region(zl, zu, region_column(tid))
            write(lower, upper, apply(r1, a1, lo, hi), tid)
    else:
        read_b, column_b = reads[1], maps[1]
        write_fixed, write_top = coefficient_writer(dtype, stage.output, batch, **storage)
        fixed, count = stage.output
        shapes = {"out_r": (fixed, batch), "out_l": (count, batch), "out_u": (count, batch)}

        @wp.func
        def stage_one(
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
            tid: wp.int32,
        ):
            r1, a1 = read_a(ar, al, au, column_a(tid))
            r2, a2 = read_b(br, bl, bu, column_b(tid))
            lo, hi = read_region(zl, zu, region_column(tid))
            real, top = apply(r1, a1, r2, a2, lo, hi)
            write_fixed(out_r, real, tid)
            write_top(out_l, out_u, top, tid)

    unary = stage.output is None
    name = "unary_interval_stage" if unary else "binary_enclosure_stage"
    kernel = _group_kernel(name, stage_one, args + list(shapes), aliases)
    return allocated_kernel(kernel, batch, shapes, return_jax_ffi_flag)


def build_enclosure_kernel(
    primitive: str,
    dtype: Any,
    degree: int,
    provider: str | None = None,
    params: tuple[tuple[str, Any], ...] = (),
    *,
    interval_representation: str | type,
) -> wp.Kernel:
    """Standalone array wrapper for any registered scalar enclosure factory.

    Raw Warp arrays: center/lower/upper [N], fixed coefficients [degree,N],
    and top coefficient buffers [1,N].
    The same mathematical factory can be embedded without arrays.
    """
    from jnp_bounds.primitives import catalog
    from .registry import get_enclosure

    codec = interval_codec(interval_representation)

    dtype = as_warp_dtype(dtype)
    degree = int(degree)
    enclose = get_enclosure(primitive, dtype, degree, provider, params)
    headers = catalog.warp_implementation(catalog.get(primitive, provider)).native_headers
    return _build_enclosure_kernel(enclose, dtype, degree, codec.representation, headers)


@cache
def _build_enclosure_kernel(
    enclose: wp.Function,
    dtype: type,
    degree: int,
    interval_representation: type,
    headers,
) -> wp.Kernel:
    codec = interval_codec(interval_representation)
    converted = codec.requires_conversion
    pack: Any
    unpack: Any
    pack, unpack = codec.device_functions(dtype) if converted else (None, None)
    interval = dtype_to_vec2_map[dtype]
    arr = wp.array(dtype=dtype)
    matrix = wp.array2d(dtype=dtype)

    @wp.func
    def enclose_one(
        center: arr,
        lower: arr,
        upper: arr,
        real: matrix,
        top_lower: matrix,
        top_upper: matrix,
        tid: wp.int32,
    ):
        bounds = interval(lower[tid], upper[tid])
        if wp.static(converted):
            bounds = unpack(bounds)
        outer = enclose(center[tid], bounds[0], bounds[1])
        # Struct fields are references; take top by value, since it is rebound
        # below and each feature of the loop binds a new enclosure.
        top = interval(outer.top[0], outer.top[1])
        if wp.static(converted):
            top = pack(top)
        for i in range(wp.static(degree)):
            real[i, tid] = outer.fixed[i]
        top_lower[0, tid] = top[0]
        top_upper[0, tid] = top[1]

    return _group_kernel("enclosure_kernel", enclose_one, list(enclose_one.input_types)[:-1],
                         build_options=headers.to_build_options() if headers else None)


def build_ray_roots_kernel(
    dtype: Any,
    dim: int,
    degree: int,
    batch: int,
    stored: tuple[int, int],
    direction_features: int,
    interval_representation: str | type,
    lower_open: bool,
    *,
    return_jax_ffi_flag: bool = True,
) -> Any:
    """Build a ray restriction and root solver for the selected storage and layout."""
    codec = interval_codec(interval_representation)
    return _build_ray_roots_kernel(
        as_warp_dtype(dtype),
        int(dim),
        int(degree),
        int(batch),
        tuple(map(int, stored)),
        int(direction_features),
        codec.representation,
        bool(lower_open),
        return_jax_ffi_flag=bool(return_jax_ffi_flag),
    )


@cache
def _build_ray_roots_kernel(
    dtype: type,
    dim: int,
    degree: int,
    batch: int,
    stored: tuple[int, int],
    direction_features: int,
    interval_representation: str | type,
    lower_open: bool,
    *,
    return_jax_ffi_flag: bool = True,
) -> Any:
    """Load once, restrict and solve in registers, store only root results.

    FFI uses contiguous shared I/O; raw Warp launches also support strided views.
    """
    from jnp_bounds.polynomial_roots import RootStatus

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
    read_direction = array_reader(dim, dtype, direction_columns, contiguous=return_jax_ffi_flag)
    read_query = array_reader(4, dtype, batch, contiguous=return_jax_ffi_flag)
    write_roots = array_writer(3, dtype, batch, contiguous=return_jax_ffi_flag)
    write_status = array_writer(1, wp.int32, batch, contiguous=return_jax_ffi_flag)
    direction_t = wp.types.vector(length=dim, dtype=dtype)
    query_t = wp.types.vector(length=4, dtype=dtype)
    root_t = wp.types.vector(length=3, dtype=dtype)
    status_t = wp.types.vector(length=1, dtype=wp.int32)
    restrict = restriction_function(dtype, dim, degree, stored[1] > 0)
    solve = real_root_function(dtype, degree, lower_open)
    arr = wp.array2d(dtype=dtype)
    invalid_status = int(RootStatus.INVALID_INPUT)

    @wp.func
    def ray_roots(
        real: arr,
        lower: arr,
        upper: arr,
        directions: arr,
        queries: arr,
        roots: arr,
        status: wp.array2d(dtype=wp.int32),
        tid: wp.int32,
    ):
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
            result = root_t(dtype(wp.nan))
            code = wp.int32(wp.static(invalid_status))
        write_roots(roots, result, tid)
        write_status(status, status_t(code), tid)

    aliases = {} if stored[1] else {"lower": "real", "upper": "real"}
    args = [arg for arg in list(ray_roots.input_types)[:-1] if arg not in aliases]
    kernel = _group_kernel("ray_roots_kernel", ray_roots, args, aliases,
                           build_options=solve.module.options["extra_build_options"])
    return allocated_kernel(
        kernel, batch, {"roots": (3, batch), "status": (1, batch)}, return_jax_ffi_flag
    )


def build_cubic_bound_kernel(
    dtype: Any, batch: int, steps: int, *, return_jax_ffi_flag: bool = True
) -> Any:
    """Build the register-local cubic bound solver for a flattened batch."""
    return _build_cubic_bound_kernel(
        as_warp_dtype(dtype),
        int(batch),
        int(steps),
        return_jax_ffi_flag=bool(return_jax_ffi_flag),
    )


@cache
def _build_cubic_bound_kernel(
    dtype: type, batch: int, steps: int, *, return_jax_ffi_flag: bool = True
) -> Any:
    """Shared scalar I/O and FFI/raw launch for the register-local cubic bound."""
    from .common.polynomial_roots import cubic_bound_function

    read = array_reader(4, dtype, batch, contiguous=return_jax_ffi_flag)
    write = array_writer(1, dtype, batch, contiguous=return_jax_ffi_flag)
    input_t = wp.types.vector(length=4, dtype=dtype)
    output_t = wp.types.vector(length=1, dtype=dtype)
    solve = cubic_bound_function(dtype, steps)
    arr = wp.array2d(dtype=dtype)

    @wp.kernel(enable_backward=False, module="unique", grid_stride=False)
    def bound(coefficients: arr, radius: arr):
        tid = wp.tid()
        k = read(coefficients, input_t(), tid)
        write(radius, output_t(solve(k[0], k[1], k[2], k[3])), tid)

    return allocated_kernel(bound, batch, {"radius": (1, batch)}, return_jax_ffi_flag)


def build_quadratic_distance_kernel(
    dtype: Any, dim: int, batch: int, steps: int, *, return_jax_ffi_flag: bool = True
) -> Any:
    """Build the register-local quadratic distance solver."""
    return _build_quadratic_distance_kernel(
        as_warp_dtype(dtype),
        int(dim),
        int(batch),
        int(steps),
        return_jax_ffi_flag=bool(return_jax_ffi_flag),
    )


@cache
def _build_quadratic_distance_kernel(
    dtype: type, dim: int, batch: int, steps: int, *, return_jax_ffi_flag: bool = True
) -> Any:
    """Shared vector/scalar I/O and FFI/raw launch for quadratic distance."""
    from .common.polynomial_roots import quadratic_distance_function

    read_vector = array_reader(dim, dtype, batch, contiguous=return_jax_ffi_flag)
    read_scalar = array_reader(2, dtype, batch, contiguous=return_jax_ffi_flag)
    write = array_writer(1, dtype, batch, contiguous=return_jax_ffi_flag)
    vector_t = wp.types.vector(length=dim, dtype=dtype)
    scalar_t = wp.types.vector(length=2, dtype=dtype)
    output_t = wp.types.vector(length=1, dtype=dtype)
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
