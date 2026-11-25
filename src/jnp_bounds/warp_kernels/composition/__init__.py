"""Bind a static CompositionPlan to a register-local Warp graph."""

from dataclasses import dataclass, replace
from functools import cache

import warp as wp

from jnp_bounds.primitives import catalog
from jnp_bounds.warp_kernels.composition import nodes
from jnp_bounds.warp_kernels.protocols import as_warp_dtype
from jnp_bounds.warp_kernels.registry import get_enclosure


@dataclass(frozen=True)
class Graph:
    types: nodes.Layout
    parts: wp.Function
    elemental: wp.Function
    execute: wp.Function
    probe: wp.Function
    packet: type
    packet_rows: int
    handoff_ranges: tuple[str, ...]
    enclose: wp.Function
    image: wp.Function | None


def bind(plan, provider, unchecked=False):
    """Share register graphs across storage layouts and launch modes."""
    plan = replace(plan, stored=(0, 0), launch="unfused", epilogue=None, arithmetic="checked")
    return _bind(plan, provider, unchecked)


@cache
def _bind(plan, provider, unchecked):
    """Resolve the complete register graph and its elemental cut before tracing."""
    dtype, dim, degree = as_warp_dtype(plan.dtype), plan.dim, plan.degree
    types = nodes.layout(dtype, dim, degree)
    real, interval = types.real, types.interval
    prepared = types.prepared
    implementation = catalog.warp_implementation(provider)
    hooks = implementation.hooks
    if hooks is None:
        raise ValueError(f"{provider.id} has no Warp composition hooks")
    params = dict(plan.params)
    native = hooks.fixed(dtype, degree, **params)
    enclose = get_enclosure(plan.primitive, dtype, degree, plan.provider, plan.params)
    image_function = implementation.value_range(dtype, **params) if plan.image else None
    propagate = None if image_function is None else nodes.image(dtype, image_function)
    prepare = nodes.parts(
        dtype, dim, degree, supplied_range=plan.supplied_range, unchecked=unchecked
    )
    assemble = nodes.fixed(dtype, dim, degree)
    include_center = nodes.hull(dtype)
    weights_t = types.weights
    registered = {candidate.name: candidate for candidate in hooks.candidates}
    specs = tuple(registered[name] for name in plan.candidates)
    if unchecked and (plan.base != "path" or any(not spec.unchecked_safe for spec in specs)):
        raise ValueError("Unchecked composition requires a path with NaN-probed candidates")
    coefficient_specs = tuple(spec for spec in specs if spec.coefficientwise)
    if coefficient_specs and (
        len(coefficient_specs) != 1 or plan.base != "path" or specs[0] is not coefficient_specs[0]
    ):
        raise ValueError("A coefficient-local alternative must come first on a path transfer")
    coefficient = (
        coefficient_specs[0].factory(dtype, dim, unchecked=unchecked, **params)
        if coefficient_specs
        else None
    )
    specs = tuple(spec for spec in specs if not spec.coefficientwise)
    select = nodes.select(dtype, dim, degree) if specs else None
    weights = nodes.extents(dtype, dim, degree) if specs else None
    candidates = tuple(spec.factory(dtype, dim, unchecked=unchecked, **params) for spec in specs)
    # The base needs either one elemental enclosure or no enclosure. Extra
    # centered curves are shared by all candidates requesting them.
    base_domain = {
        "generic": "admitted",
        "path": "linear",
        "centered": "centered",
        "reciprocal": None,
        "cubic": "centered",
    }[plan.base]
    domains = tuple(
        dict.fromkeys(
            domain
            for domain in (base_domain, *(spec.input for spec in specs))
            if domain in ("admitted", "linear", "centered")
        )
    )
    count = len(domains)
    has_path_slope = plan.base == "path"
    factor_row = degree + 2 * count
    rows = factor_row + 2 * has_path_slope
    packet = wp.types.vector(length=rows, dtype=dtype)
    primary = domains.index(base_domain) if base_domain is not None else -1
    curve_ids = tuple(
        primary
        if spec.input == "base"
        else domains.index(spec.input)
        if spec.input in domains
        else -1
        for spec in specs
    )

    @wp.func
    def admitted(p: prepared) -> interval:
        return p.U

    @wp.func
    def on_linear(p: prepared) -> interval:
        return include_center(p.r[0], p.V)

    @wp.func
    def on_full(p: prepared) -> interval:
        return include_center(p.r[0], p.U)

    domain_functions = {"admitted": admitted, "linear": on_linear, "centered": on_full}
    evaluate_domains = tuple(domain_functions[domain] for domain in domains)

    uses_inverse_center_square = tuple(spec.input == "inverse_center_square" for spec in specs)
    required_ranges = {name for spec in specs for name in spec.ranges}
    if plan.image or unchecked:
        required_ranges.add("U")
    if unchecked:
        required_ranges.add("V")
    if plan.base == "generic":
        generic = nodes.generic(dtype, dim, degree)

        @wp.func
        def transfer(
            p: prepared, curve: interval, slope: interval, s: dtype, k: dtype, output: real
        ):
            return generic(p, curve, s, k), dtype(0), interval()

    elif plan.base == "path":
        path_hooks = hooks.path(dtype, dim, unchecked=unchecked, **params)
        if unchecked and not path_hooks.unchecked_safe:
            raise ValueError("Unchecked composition requires a NaN-probed path hook")
        if coefficient is not None and path_hooks.finish is not None:
            raise ValueError("Coefficient-local candidates require the finished base coefficient")
        path = nodes.path(dtype, dim, path_hooks, coefficient)
        path_slope = path_hooks.slope
        if path_hooks.finish is not None:
            required_ranges.update(("V", "U"))

        @wp.func
        def transfer(
            p: prepared, curve: interval, slope: interval, s: dtype, k: dtype, output: real
        ):
            value, probe = path(p, curve, slope, s, output)
            return value, probe, interval()

    elif plan.base == "centered":
        centered_hooks = hooks.centered(dtype, dim, unchecked=unchecked, **params)
        required_ranges.update(("U", centered_hooks.offset_field))
        centered = nodes.centered(dtype, dim, centered_hooks)

        @wp.func
        def transfer(
            p: prepared, curve: interval, slope: interval, s: dtype, k: dtype, output: real
        ):
            value, _ = centered(p, curve, s, output)
            return value, dtype(0), interval()

    elif plan.base == "reciprocal":
        required_ranges.update(("offset", "U"))
        reciprocal = nodes.reciprocal(dtype, dim, hooks.reciprocal_valid(dtype, dim, **params))

        @wp.func
        def transfer(
            p: prepared, curve: interval, slope: interval, s: dtype, k: dtype, output: real
        ):
            value, inverse_center_square = reciprocal(p, s, output)
            return value, dtype(0), inverse_center_square

    else:
        cubic = nodes.cubic(dtype, dim)

        @wp.func
        def transfer(
            p: prepared, curve: interval, slope: interval, s: dtype, k: dtype, output: real
        ):
            return cubic(p, curve, s, k), dtype(0), interval()

    has_coefficient_candidate = coefficient is not None
    needs_fixed = plan.base in ("centered", "reciprocal") or (
        plan.base == "path" and path_hooks.finish is not None
    )

    @wp.func(module="unique")
    def failed_range(p: prepared) -> bool:
        if wp.static(unchecked):
            return wp.isnan(p.V[0]) or wp.isnan(p.V[1]) or wp.isnan(p.U[0]) or wp.isnan(p.U[1])
        return False

    @wp.func(module="unique")
    def elemental(p: prepared) -> packet:
        output = packet()
        if wp.static(has_path_slope):
            value = path_slope(p.V, p.U)
            output[wp.static(factor_row)] = value[0]
            output[wp.static(factor_row + 1)] = value[1]
        for i in range(wp.static(count)):
            domain = wp.static(evaluate_domains[i])(p)
            value = enclose(p.r[0], domain[0], domain[1]).top
            output[degree + 2 * i] = value[0]
            output[degree + 2 * i + 1] = value[1]
        f, s, k = native(p.r[0])
        output[0] = f
        if wp.static(degree > 1):
            output[1] = s
        if wp.static(degree > 2):
            output[2] = k
        return output

    @wp.func(module="unique")
    def execute(p: prepared, scalars: packet, failed: bool):
        s, k = dtype(0), dtype(0)
        if wp.static(degree > 1):
            s = scalars[1]
        if wp.static(degree > 2):
            k = scalars[2]
        output = real()
        if wp.static(needs_fixed):
            output = assemble(p.r, scalars[0], s, k)
        curve = interval()
        if wp.static(primary >= 0):
            row = wp.static(degree + 2 * primary)
            curve = interval(scalars[row], scalars[row + 1])
        slope = interval()
        if wp.static(has_path_slope):
            slope = interval(scalars[wp.static(factor_row)], scalars[wp.static(factor_row + 1)])
        result, probe, inverse_center_square = transfer(p, curve, slope, s, k, output)

        if wp.static(unchecked) and wp.static(not has_coefficient_candidate):
            for i in range(wp.static(2 * types.count)):
                probe += result[i]
        region = weights_t()
        if wp.static(weights is not None):
            region = weights(p.lo, p.hi)
        for i in range(wp.static(len(candidates))):
            coefficient = interval()
            if wp.static(uses_inverse_center_square[i]):
                coefficient = inverse_center_square
            elif wp.static(curve_ids[i] >= 0):
                row = wp.static(degree + 2 * curve_ids[i])
                coefficient = interval(scalars[row], scalars[row + 1])
            alternative = wp.static(candidates[i])(p, coefficient, s, output, result)
            if wp.static(unchecked):
                for j in range(wp.static(2 * types.count)):
                    probe += alternative[j]
            result = select(result, alternative, region)
        if wp.static(not needs_fixed):
            output = assemble(p.r, scalars[0], s, k)
        return output, result, failed or wp.isnan(probe)

    handoff_ranges = tuple(
        name for name in ("offset", "V", "U", "natural_range") if name in required_ranges
    )
    return Graph(
        types,
        prepare,
        elemental,
        execute,
        failed_range,
        packet,
        rows,
        handoff_ranges,
        enclose,
        propagate,
    )


@cache
def evaluate_thread(graph):
    """Prepare and evaluate the elemental packet from register inputs."""
    types = graph.types
    real, top, region, interval = types.real, types.top, types.region, types.interval
    parts, elemental, probe = graph.parts, graph.elemental, graph.probe

    @wp.func(module="unique")
    def evaluate(r: real, a: top, lo: region, hi: region, supplied: interval):
        p = parts(r, a, lo, hi, supplied)
        failed = probe(p)
        return p, elemental(p), failed

    return evaluate


@cache
def thread_graph(first, checked, context, read, reload, emit):
    """Execute and emit one thread with statically bound I/O adapters."""
    execute = first.execute
    retry_evaluate, retry_execute = evaluate_thread(checked), checked.execute

    @wp.func(module="unique")
    def compose(inputs: context):
        p, scalar, failed = read(inputs)
        output, result, retry = execute(p, scalar, failed)
        if wp.static(reload is not None):  # noqa: SIM102
            if retry:
                # Reload and emit directly so fast-path values die on retry.
                r, a, lo, hi, supplied = reload(inputs)
                p2, scalar2, _ = retry_evaluate(r, a, lo, hi, supplied)
                checked_output, checked_result, _ = retry_execute(p2, scalar2, False)
                return emit(inputs, checked_output, checked_result, p2.U)
        return emit(inputs, output, result, p.U)

    return compose


def get_composition_thread(plan):
    """Return (compose, enclose, image) register functions for external embedding."""
    provider = catalog.get(plan.primitive, plan.provider)
    checked = bind(plan, provider)
    recover = plan.arithmetic == "fast_then_checked"
    first = bind(plan, provider, True) if recover else checked
    types = checked.types
    real, top, region, interval = types.real, types.top, types.region, types.interval

    @wp.struct
    class Inputs:
        r: real
        a: top
        lo: region
        hi: region
        supplied: interval

    evaluate = evaluate_thread(first)

    @wp.func
    def read(inputs: Inputs):
        return evaluate(inputs.r, inputs.a, inputs.lo, inputs.hi, inputs.supplied)

    @wp.func
    def reload(inputs: Inputs):
        return inputs.r, inputs.a, inputs.lo, inputs.hi, inputs.supplied

    propagate = first.image

    @wp.func
    def emit(inputs: Inputs, output: real, result: top, u: interval):
        image = interval()
        if wp.static(propagate is not None):
            image = propagate(u)
        return output, result, image

    thread = thread_graph(first, checked, Inputs, read, reload if recover else None, emit)

    @wp.func(module="unique")
    def compose(r: real, a: top, lo: region, hi: region, supplied: interval):
        return thread(Inputs(r, a, lo, hi, supplied))

    return compose, checked.enclose, checked.image
