"""Construct array kernels from selected register-local mathematical functions."""

import linecache
from functools import cache
from typing import Any, cast

import warp as wp

from jnp_bounds.primitives import catalog
from jnp_bounds.primitives.composition import (
    supports_coefficient_layout,
    working_coefficient_layout,
)
from jnp_bounds.primitives.dispatch import supports_warp_launch
from jnp_bounds.types import Interval
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache
from jnp_bounds.warp_kernels.common.ffi import wrap_ffi
from jnp_bounds.warp_kernels.common.io.arrays import array_reader, array_writer
from jnp_bounds.warp_kernels.common.io.enclosures import (
    coefficient_reader,
    coefficient_writer,
    interval_writer,
    region_reader,
    value_range_reader,
)
from jnp_bounds.warp_kernels.common.types import (
    dtype_to_vec2_map,
)

from .common.io.intervals import interval_codec
from .protocols import RegisterStage, as_warp_dtype


def supports_affine_epilogue(dtype, representation, *, compute_dtype=None, prepare_matmul=0):
    """Bias works for every codec; prepared dot output requires independent radii."""
    return (
        (compute_dtype is None or as_warp_dtype(compute_dtype) == as_warp_dtype(dtype))
        and prepare_matmul >= 0
        and (not prepare_matmul or interval_codec(representation).prepared_matmul)
    )


def composition_reads_supplied(plan):
    """Whether the composition launch reads Y from its input buffers."""
    return plan.supplied_range and (
        plan.launch == "fused" or plan.arithmetic == "fast_then_checked"
    )


def shared_columns(batch: int, name: str, features: int) -> int:
    """Column count of an input shared by `features` consecutive outputs."""
    if features < 1 or batch % features:
        raise ValueError(f"{name} must be a positive divisor of the output count")
    return batch // features


@cache
def radius_maximum(dtype, count):
    """NaN-preserving radius hull over one feature vector."""
    radii_t = wp.types.vector(length=count, dtype=dtype)

    @wp.func
    def maximum(a: radii_t, b: radii_t):
        for k in range(wp.static(count)):
            if wp.isnan(a[k]) or wp.isnan(b[k]):
                a[k] = dtype(wp.nan)
            else:
                a[k] = wp.max(a[k], b[k])
        return a

    return maximum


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


def _group_kernel(name: str, argnames: list[str], group: Any, arr: Any, bias_arr: Any) -> wp.Kernel:
    """Expose only the buffers used by this specialization at launch."""
    parameters = ", ".join(f"{arg}: {'bias_arr' if arg == 'bias' else 'arr'}" for arg in argnames)
    *buffers, _ = group.input_types
    # Compose uses distinct names for the fixed input and output even when
    # they alias. Statically pruned array arguments can reuse the region array.
    aliases = {"in_r": "r", "out_r": "r"} if "r" in argnames else {}
    operands = [arg if arg in argnames else aliases.get(arg, "zl") for arg in buffers]
    source = f"def {name}({parameters}):\n    group({', '.join(operands)}, wp.tid())\n"
    # Warp reads the Python source for codegen and hashing. The name depends
    # on the signature only, so specializations share linecache entries.
    filename = f"<{__name__}.{name}({','.join(argnames)})>"
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
    namespace: dict[str, Any] = {
        "__name__": __name__,
        "wp": wp,
        "group": group,
        "arr": arr,
        "bias_arr": bias_arr,
    }
    exec(compile(source, filename, "exec", dont_inherit=True), namespace)
    return wp.kernel(enable_backward=False, module="unique", grid_stride=False)(namespace[name])


def build_composition_kernel(
    plan,
    batch: int,
    *,
    return_jax_ffi_flag: bool = True,
    compute_dtype=None,
    region_features: int = 1,
    interval_representation: str | type = Interval,
    bias_size: int = 0,
    prepare_matmul: int = 0,
    vector_features: int = 1,
    region_representation: str | type | None = None,
    region_radius_dim: int | None = None,
    region_radius_features: int = 1,
):
    """Build a fused kernel or the two kernels joined by the elemental cut."""
    if not supports_warp_launch(plan.dim):
        raise ValueError(f"Warp composition does not support dimension {plan.dim}")
    provider = catalog.get(plan.primitive, plan.provider)
    dtype = as_warp_dtype(plan.dtype)
    if compute_dtype is not None and as_warp_dtype(compute_dtype) != dtype:
        raise ValueError("Warp composition has not been audited for mixed precision")
    codec = interval_codec(interval_representation)
    region_codec = codec if region_representation is None else interval_codec(region_representation)
    layout = working_coefficient_layout(plan.dim, plan.degree)
    if not supports_coefficient_layout(plan.stored, layout):
        raise ValueError(f"Stored coefficient layout {plan.stored} does not fit {layout}")
    if bool(bias_size or prepare_matmul) != (plan.epilogue == "affine"):
        raise ValueError("Plan epilogue must match the affine kernel arguments")
    if plan.epilogue == "affine" and not supports_affine_epilogue(
        dtype, codec.representation, prepare_matmul=prepare_matmul
    ):
        raise ValueError("Prepared matmul output requires midpoint/radius storage")
    return _build_composition_kernel(
        plan,
        provider,
        int(batch),
        dtype,
        return_jax_ffi_flag,
        region_features,
        codec.representation,
        bias_size,
        prepare_matmul,
        vector_features if codec.compact else 1,
        region_codec.representation,
        region_radius_dim if region_codec.compact and region_radius_dim != plan.dim else None,
        region_radius_features if region_codec.compact else 1,
    )


@cache
def _build_composition_kernel(
    plan,
    provider,
    batch,
    dtype,
    contiguous,
    region_features,
    interval_representation,
    bias_size,
    prepare_matmul,
    features,
    region_representation,
    region_radius_dim,
    region_radius_features,
):
    from .composition import bind, evaluate_thread, thread_graph

    dim, degree, stored = plan.dim, plan.degree, plan.stored
    fused = plan.launch == "fused"
    codec = interval_codec(interval_representation)
    if bias_size < 0 or (bias_size and batch % bias_size):
        raise ValueError("bias_size must divide the flattened output count")
    checked = bind(plan, provider)
    two_pass = plan.arithmetic == "fast_then_checked"
    fast = bind(plan, provider, True) if two_pass else checked
    prepare, elemental = fast.parts, fast.elemental
    failed_range = fast.probe
    propagate = fast.image
    if plan.image and propagate is None:
        raise ValueError("Plan requires an unavailable Warp image rule")
    types = fast.types
    interval = types.interval
    real_t, top_t, region_t, prepared_t = types.real, types.top, types.region, types.prepared
    packet_t = fast.packet

    groups = shared_columns(batch, "vector_features", features)
    region_batch = shared_columns(batch, "region_features", region_features)
    region_tid = shared_column(region_features)
    num_real, n = working_coefficient_layout(dim, degree)
    layout = (num_real, n)
    arr = wp.array2d(dtype=dtype)
    bias_arr = wp.array(dtype=dtype) if bias_size else arr

    def loader(*, volatile=False, read_supplied=False):
        read_coefficients = coefficient_reader(
            dtype,
            stored,
            layout,
            batch,
            vector_features=features,
            interval_representation=interval_representation,
            contiguous=contiguous,
            volatile=volatile,
        )
        read_region = region_reader(
            dtype,
            dim,
            region_batch,
            interval_representation=region_representation,
            radius_dim=region_radius_dim,
            radius_features=region_radius_features,
            contiguous=contiguous,
            volatile=volatile,
        )
        read_range = (
            value_range_reader(dtype, batch, contiguous=contiguous, volatile=volatile)
            if read_supplied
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
            supplied = interval()
            if wp.static(read_range is not None):
                supplied = read_range(actual_l, actual_u, tid)
            return real, top, lo, hi, supplied

        return load

    load = loader(read_supplied=fused and plan.supplied_range)
    reload = loader(volatile=True, read_supplied=plan.supplied_range) if two_pass else None
    shared = ["zl", "zu"]
    if bias_size:
        shared.append("bias")
    if plan.supplied_range:
        shared.extend(("actual_l", "actual_u"))

    if fused:
        evaluate_registers = evaluate_thread(fast)

        @wp.func
        def evaluate(
            r: real_t,
            a: top_t,
            lo: region_t,
            hi: region_t,
            supplied: interval,
            handoff: arr,
            tid: wp.int32,
        ):
            return evaluate_registers(r, a, lo, hi, supplied)

    else:
        load_cut = loader(read_supplied=plan.supplied_range)
        # Exchange the prepared quantities and scalar enclosure, keeping
        # original coefficients in their own codec. The second kernel never
        # evaluates the range again unless the unchecked probe requests retry.
        packet_rows = fast.packet_rows
        positions = {
            name: packet_rows + 2 * index for index, name in enumerate(fast.handoff_ranges)
        }
        offset_row, v_row, u_row, natural_row = (
            positions.get(name, -1) for name in ("offset", "V", "U", "natural_range")
        )
        handoff_rows = packet_rows + 2 * len(positions)
        handoff_t = wp.types.vector(length=handoff_rows, dtype=dtype)
        write_cut = array_writer(handoff_rows, dtype, batch, contiguous=contiguous)
        read_cut = array_reader(handoff_rows, dtype, batch, contiguous=contiguous)

        @wp.func
        def cut(
            zl: arr,
            zu: arr,
            bias: bias_arr,
            actual_l: arr,
            actual_u: arr,
            r: arr,
            al: arr,
            au: arr,
            handoff: arr,
            tid: wp.int32,
        ):
            x, a, lo, hi, admitted = load_cut(zl, zu, r, al, au, bias, actual_l, actual_u, tid)
            p = prepare(x, a, lo, hi, admitted)
            packet = elemental(p)
            packed = handoff_t()
            for i in range(wp.static(packet_rows)):
                packed[i] = packet[i]
            if wp.static(offset_row >= 0):
                packed[wp.static(offset_row)] = p.offset[0]
                packed[wp.static(offset_row + 1)] = p.offset[1]
            if wp.static(v_row >= 0):
                packed[wp.static(v_row)] = p.V[0]
                packed[wp.static(v_row + 1)] = p.V[1]
            if wp.static(u_row >= 0):
                packed[wp.static(u_row)] = p.U[0]
                packed[wp.static(u_row + 1)] = p.U[1]
            if wp.static(natural_row >= 0):
                packed[wp.static(natural_row)] = p.natural_range[0]
                packed[wp.static(natural_row + 1)] = p.natural_range[1]
            write_cut(handoff, packed, tid)

        @wp.func
        def evaluate(
            r: real_t,
            a: top_t,
            lo: region_t,
            hi: region_t,
            supplied: interval,
            handoff: arr,
            tid: wp.int32,
        ):
            packed = read_cut(handoff, handoff_t(), tid)
            packet = packet_t()
            for i in range(wp.static(packet_rows)):
                packet[i] = packed[i]
            offset = interval()
            if wp.static(offset_row >= 0):
                offset = interval(packed[wp.static(offset_row)], packed[wp.static(offset_row + 1)])
            v = interval()
            if wp.static(v_row >= 0):
                v = interval(packed[wp.static(v_row)], packed[wp.static(v_row + 1)])
            u = interval()
            if wp.static(u_row >= 0):
                u = interval(packed[wp.static(u_row)], packed[wp.static(u_row + 1)])
            natural = interval()
            if wp.static(natural_row >= 0):
                natural = interval(
                    packed[wp.static(natural_row)], packed[wp.static(natural_row + 1)]
                )
            p = prepared_t(r, a, lo, hi, offset, v, u, natural)
            return p, packet, failed_range(p)

        argnames = shared + ["r"] + (["al", "au"] if stored[1] else [])
        enclose_kernel = _group_kernel("enclose_kernel", [*argnames, "handoff"], cut, arr, bias_arr)
        enclose_launch = allocated_kernel(
            enclose_kernel, batch, {"handoff": (handoff_rows, batch)}, contiguous
        )

    prepared_factors = None
    if prepare_matmul:
        from jnp_bounds.interval_arithmetic import midpoint_radius_matmul_factors

        prepared_factors = midpoint_radius_matmul_factors(prepare_matmul, plan.dtype)
    store = coefficient_writer(
        dtype,
        layout,
        batch,
        interval_representation=interval_representation,
        contiguous=contiguous,
        prepared_matmul=prepared_factors,
    )
    store_range = interval_writer(dtype, batch, contiguous=contiguous) if plan.image else None
    radii_t = wp.types.vector(length=n, dtype=dtype)
    max_radius = radius_maximum(dtype, n) if codec.compact else None
    store_radius = array_writer(n, dtype, groups, contiguous=contiguous) if codec.compact else None

    @wp.struct
    class ThreadInputs:
        zl: arr
        zu: arr
        bias: bias_arr
        actual_l: arr
        actual_u: arr
        handoff: arr
        r: arr
        al: arr
        au: arr
        tid: wp.int32
        out_r: arr
        out_y_l: arr
        out_y_u: arr

    @wp.func
    def read_input(x: ThreadInputs):
        r, a, lo, hi, admitted = load(
            x.zl, x.zu, x.r, x.al, x.au, x.bias, x.actual_l, x.actual_u, x.tid
        )
        return evaluate(r, a, lo, hi, admitted, x.handoff, x.tid)

    @wp.func
    def reload_input(x: ThreadInputs):
        return reload(x.zl, x.zu, x.r, x.al, x.au, x.bias, x.actual_l, x.actual_u, x.tid)

    propagate = fast.image

    @wp.func
    def emit(x: ThreadInputs, fixed: real_t, result: top_t, u: interval):
        if wp.static(plan.image):
            store_range(x.out_y_l, x.out_y_u, propagate(u), x.tid)
        return store(x.out_r, x.al, x.au, fixed, result, x.tid)

    compose_thread = thread_graph(
        fast, checked, ThreadInputs, read_input, reload_input if two_pass else None, emit
    )

    @wp.func
    def compose_group(
        zl: arr,
        zu: arr,
        bias: bias_arr,
        actual_l: arr,
        actual_u: arr,
        handoff: arr,
        in_r: arr,
        out_r: arr,
        al: arr,
        au: arr,
        out_y_l: arr,
        out_y_u: arr,
        group: wp.int32,
    ):
        radius = radii_t()
        for feature in range(wp.static(features)):
            tid = group * wp.int32(wp.static(features)) + feature
            current = compose_thread(
                ThreadInputs(
                    zl,
                    zu,
                    bias,
                    actual_l,
                    actual_u,
                    handoff,
                    in_r,
                    al,
                    au,
                    tid,
                    out_r,
                    out_y_l,
                    out_y_u,
                )
            )
            if wp.static(codec.compact):
                radius = max_radius(radius, current)
        if wp.static(codec.compact):
            store_radius(au, radius, group)

    separate_real = stored[0] != num_real
    reader_inputs = (
        shared[:-2] if plan.supplied_range and not composition_reads_supplied(plan) else shared
    )
    argnames = reader_inputs + ([] if fused else ["handoff"])
    argnames += ["in_r", "out_r"] if separate_real else ["r"]
    argnames += ["al", "au"]
    outputs = ["out_r" if separate_real else "r", "al", "au"]
    shapes = {"out_r": (num_real, batch)} if separate_real else {}
    if not stored[1]:
        shapes.update(al=(n, batch), au=(n, groups))
    if plan.image:
        outputs += ["out_y_l", "out_y_u"]
        argnames += ["out_y_l", "out_y_u"]
        shapes.update(out_y_l=(1, batch), out_y_u=(1, batch))
    kernel = _group_kernel("compose_kernel", argnames, compose_group, arr, bias_arr)
    launch = wrap_ffi(kernel, (groups,), outputs, contiguous, output_only_shapes=shapes or None)
    return launch if fused else (enclose_launch, launch)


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
    interval_representation: str | type = "endpoints",
    return_jax_ffi_flag: bool = True,
    vector_features: int = 1,
    operand_features: tuple[int, ...] = (),
    region_representation: str | type | None = None,
    region_radius_dim: int | None = None,
    region_radius_features: int = 1,
) -> Any:
    """Build an array kernel for one register stage."""
    codec = interval_codec(interval_representation)
    region_codec = codec if region_representation is None else interval_codec(region_representation)
    radius_dim = region_radius_dim if region_codec.compact and region_radius_dim != dim else None
    return _build_stage_kernel(
        stage,
        as_warp_dtype(dtype),
        dim,
        batch,
        stored,
        columns,
        region_columns,
        interval_representation=codec.representation,
        return_jax_ffi_flag=return_jax_ffi_flag,
        features=vector_features if codec.compact else 1,
        operand_features=operand_features if codec.compact else (),
        region_representation=region_codec.representation,
        region_radius_dim=radius_dim,
        region_radius_features=region_radius_features if region_codec.compact else 1,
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
    interval_representation: str | type = "endpoints",
    return_jax_ffi_flag: bool = True,
    features: int = 1,
    operand_features: tuple[int, ...] = (),
    region_representation: type = Interval,
    region_radius_dim: int | None = None,
    region_radius_features: int = 1,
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
    codec = interval_codec(interval_representation)
    groups = shared_columns(batch, "vector_features", features)
    storage: dict[str, Any] = {
        "interval_representation": interval_representation,
        "contiguous": return_jax_ffi_flag,
    }
    reads, maps = [], []
    for i, (layout, target, mapping) in enumerate(
        zip(stored, stage.operands, columns, strict=True)
    ):
        count, column = input_columns(batch, mapping)
        reads.append(
            coefficient_reader(
                dtype,
                layout,
                target,
                count,
                vector_features=operand_features[i] if operand_features else features,
                **storage,
            )
        )
        maps.append(column)
    count, region_column = input_columns(batch, region_columns)
    read_region = region_reader(
        dtype,
        dim,
        count,
        interval_representation=region_representation,
        radius_dim=region_radius_dim,
        radius_features=region_radius_features,
        contiguous=return_jax_ffi_flag,
    )
    apply = stage.function
    arr = wp.array2d(dtype=dtype)
    read_a, column_a = reads[0], maps[0]
    # Kernel signatures are fixed, so each operand count/output kind needs a
    # template; add one when a stage needs it.
    if stage.output is None:
        write = interval_writer(dtype, batch, **storage)
        shapes = {"lower": (1, batch), "upper": (1, groups)}
        radii_t: Any = None
        max_radius: Any = None
        write_radius: Any = None
        if codec.compact:
            radii_t = wp.types.vector(length=1, dtype=dtype)
            max_radius = radius_maximum(dtype, 1)
            write_radius = array_writer(1, dtype, groups, contiguous=return_jax_ffi_flag)

        @wp.kernel(enable_backward=False, module="unique", grid_stride=False)
        def unary_interval_stage(
            zl: arr, zu: arr, ar: arr, al: arr, au: arr, lower: arr, upper: arr
        ):
            group = wp.tid()
            if wp.static(codec.compact):
                radius = radii_t()
            for feature in range(wp.static(features)):
                tid = group * wp.int32(wp.static(features)) + feature
                r1, a1 = read_a(ar, al, au, column_a(tid))
                lo, hi = read_region(zl, zu, region_column(tid))
                current = write(lower, upper, apply(r1, a1, lo, hi), tid)
                if wp.static(codec.compact):
                    radius = max_radius(radius, current)
            if wp.static(codec.compact):
                write_radius(upper, radius, group)

        kernel = unary_interval_stage
    else:
        read_b, column_b = reads[1], maps[1]
        write = coefficient_writer(dtype, stage.output, batch, **storage)
        fixed, count = stage.output
        shapes = {"out_r": (fixed, batch), "out_l": (count, batch), "out_u": (count, groups)}
        radii_t = None
        max_radius = None
        write_radius = None
        if codec.compact:
            radii_t = wp.types.vector(length=count, dtype=dtype)
            max_radius = radius_maximum(dtype, count)
            write_radius = array_writer(count, dtype, groups, contiguous=return_jax_ffi_flag)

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
            group = wp.tid()
            if wp.static(codec.compact):
                radius = radii_t()
            for feature in range(wp.static(features)):
                tid = group * wp.int32(wp.static(features)) + feature
                r1, a1 = read_a(ar, al, au, column_a(tid))
                r2, a2 = read_b(br, bl, bu, column_b(tid))
                lo, hi = read_region(zl, zu, region_column(tid))
                real, top = apply(r1, a1, r2, a2, lo, hi)
                current = write(out_r, out_l, out_u, real, top, tid)
                if wp.static(codec.compact):
                    radius = max_radius(radius, current)
            if wp.static(codec.compact):
                write_radius(out_u, radius, group)

        kernel = binary_enclosure_stage
    return allocated_kernel(kernel, groups, shapes, return_jax_ffi_flag)


def build_enclosure_kernel(
    primitive: str,
    dtype: Any,
    degree: int,
    provider: str | None = None,
    params: tuple[tuple[str, Any], ...] = (),
    *,
    interval_representation: str | type = "endpoints",
    vector_features: int = 1,
) -> wp.Kernel:
    """Standalone array wrapper for any registered scalar enclosure factory.

    Raw Warp arrays: center/lower/upper [N], fixed coefficients [degree,N],
    and top coefficient buffers [1,N]. Scalar-radius input/output radius buffers have
    N/vector_features columns; launch N/vector_features threads. A thread
    computes a vector and reduces its radii without an expanded scratch buffer.
    The same mathematical factory can be embedded without arrays.
    """
    codec = interval_codec(interval_representation)
    features = vector_features if codec.compact else 1
    if features < 1:
        raise ValueError("vector_features must be positive")
    return _build_enclosure_kernel(
        primitive, as_warp_dtype(dtype), degree, provider, params, codec.representation, features
    )


@cache
def _build_enclosure_kernel(
    primitive: str,
    dtype: type,
    degree: int,
    provider: str | None,
    params: tuple[tuple[str, Any], ...],
    interval_representation: type,
    features: int,
) -> wp.Kernel:
    from .registry import get_enclosure

    enclose = get_enclosure(primitive, dtype, degree, provider, params)
    codec = interval_codec(interval_representation)
    converted = codec.requires_conversion
    pack: Any
    unpack: Any
    pack, unpack = codec.device_functions(dtype) if converted else (None, None)
    radii_t = wp.types.vector(length=1, dtype=dtype)
    max_radius: Any = radius_maximum(dtype, 1) if codec.compact else None
    interval = dtype_to_vec2_map[dtype]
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
        group = wp.tid()
        radius = radii_t()
        for feature in range(wp.static(features)):
            tid = group * wp.int32(wp.static(features)) + feature
            radius_column = tid
            if wp.static(codec.compact):
                radius_column = group
            bounds = interval(lower[tid], upper[radius_column])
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
            if wp.static(codec.compact):
                radius = max_radius(radius, radii_t(top[1]))
            else:
                top_upper[0, tid] = top[1]
        if wp.static(codec.compact):
            top_upper[0, group] = radius[0]

    return cast(wp.Kernel, enclosure_kernel)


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
    vector_features: int = 1,
    return_jax_ffi_flag: bool = True,
) -> Any:
    """Build a ray restriction and root solver for the selected storage and layout."""
    codec = interval_codec(interval_representation)
    return _build_ray_roots_kernel(
        as_warp_dtype(dtype),
        dim,
        degree,
        batch,
        stored,
        direction_features,
        codec.representation,
        lower_open,
        vector_features=vector_features if codec.compact and stored[1] else 1,
        return_jax_ffi_flag=return_jax_ffi_flag,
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
    vector_features: int = 1,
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
        vector_features=vector_features,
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
            result = root_t(dtype(wp.nan))
            code = wp.int32(wp.static(invalid_status))
        write_roots(roots, result, tid)
        write_status(status, status_t(code), tid)

    return allocated_kernel(
        ray_roots, batch, {"roots": (3, batch), "status": (1, batch)}, return_jax_ffi_flag
    )


def build_cubic_bound_kernel(
    dtype: Any, batch: int, steps: int, *, return_jax_ffi_flag: bool = True
) -> Any:
    """Build the register-local cubic bound solver for a flattened batch."""
    return _build_cubic_bound_kernel(
        as_warp_dtype(dtype),
        batch,
        steps,
        return_jax_ffi_flag=return_jax_ffi_flag,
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
        dim,
        batch,
        steps,
        return_jax_ffi_flag=return_jax_ffi_flag,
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
