"""Audit degree-two scalar composition through registered JAX entry points.

Run the same script by absolute path from the base and candidate checkouts,
with identical device settings and PYTHONPATH=src:. in each checkout.
Use --output /tmp/base.json at the base and --baseline /tmp/base.json at the candidate.
"""

import argparse
import json
import statistics
import subprocess
import time
from itertools import product
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from mpmath import mp

from jnp_bounds import autobounds
from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.primitives import dispatch
from jnp_bounds.types import Interval, MixedIntervalPolynomial
from tests._primitive_cases import settings
from tests._primitive_references import PRIMITIVES

CASES = (
    "softplus",
    "exp",
    "log",
    "sqrt",
    "pow_5_2",
    "reciprocal",
    "sigmoid",
    "tanh",
    "gelu",
    "swish",
)


def _measure(fun, args):
    compiled = jax.jit(fun)
    start = time.perf_counter()
    stage = compiled.trace(*args)
    trace = time.perf_counter() - start
    start = time.perf_counter()
    executable = stage.lower().compile()
    compilation = time.perf_counter() - start
    out = jax.block_until_ready(executable(*args))
    samples = []
    for _ in range(20):
        start = time.perf_counter()
        jax.block_until_ready(executable(*args))
        samples.append(time.perf_counter() - start)
    return out, [1e3 * x for x in (trace, compilation, statistics.median(samples))]


def _scalar_data(name, dtype):
    ref = PRIMITIVES[name]
    cases = settings()["quadratic_composition"]
    profiles = cases["primitives"]
    profile = cases | profiles.get(ref.primitive, {}) | profiles.get(name, {})
    cases = [
        (c, g, a, a + width, l, u)
        for c, (g, a, width), (l, u) in product(
            profile["centers"], profile["states"], profile["boxes"]
        )
    ]
    return np.asarray(cases, dtype=dtype).T


def _levels(c, dtype, clip):
    radius = np.linspace(0.2, 0.4, len(c), dtype=dtype)
    if clip:
        return c - radius, c + radius
    return np.full_like(c, -np.inf), np.full_like(c, np.inf)


def _reference(name, dtype, clip):
    """Dense native float64 search with golden-section refinement.

    Near the center use the integral of the native second derivative. At
    promising offsets, re-evaluate the exact-real quotient on stored inputs
    with mpmath to remove float64 cancellation from ULP comparisons.
    """
    ref = PRIMITIVES[name]
    c, g, al, au, lo, hi = _scalar_data(name, dtype)
    yl, yu = _levels(c, dtype, clip)
    c, g, al, au, lo, hi, yl, yu = (
        np.asarray(v, dtype=np.float64) for v in (c, g, al, au, lo, hi, yl, yu)
    )
    turns = tuple(map(float, ref.extrema.get(0, ())))
    absolute_step = name not in ("log", "sqrt", "pow_5_2", "reciprocal")
    reflected = name in ("softplus", "sigmoid", "tanh", "gelu", "swish")
    # The normalized remainder ignores the additive constant. In the
    # reflected tanh tail, use tanh(x)+1=2*sigmoid(2*x) to retain tiny values.
    native = (lambda x: 2 * jax.nn.sigmoid(2 * x)) if name == "tanh" else ref.native
    first = lambda x: jax.jvp(native, (x,), (jnp.ones_like(x),))[1]
    second = lambda x: jax.jvp(first, (x,), (jnp.ones_like(x),))[1]
    nodes, weights = np.polynomial.legendre.leggauss(12)
    nodes, weights = (1 + nodes) / 2, weights / 2

    @jax.jit
    def samples(t):
        center, slope, low, high, ylo, yhi = (
            jnp.asarray(x[:, None]) for x in (c, g, al, au, yl, yu)
        )
        h_lower, h_upper = slope + low * t, slope + high * t
        pl, pu = t * h_lower, t * h_upper
        dl, du = jnp.maximum(pl, ylo - center), jnp.minimum(pu, yhi - center)
        candidates = [dl, du, *(jnp.full_like(dl, level) - center for level in turns)]
        delta = jnp.stack(candidates)
        offset = jnp.where(t == 0, 1, t)
        h = jnp.where(t == 0, slope, delta / offset)
        # Preserve the inherited coefficient exactly on each quadratic branch.
        a = jnp.concatenate(
            (
                jnp.where(dl == pl, low, (h[0] - slope) / offset)[None],
                jnp.where(du == pu, high, (h[1] - slope) / offset)[None],
                (h[2:] - slope) / offset,
            )
        )
        flip = (center > 0) if reflected else jnp.zeros_like(center, dtype=bool)
        u, d = jnp.where(flip, -center, center), jnp.where(flip, -delta, delta)
        polarity = jnp.where(flip, -1, 1) if name in ("sigmoid", "tanh") else 1
        small = jnp.abs(d) <= (0.25 if absolute_step else 0.2 * jnp.abs(u))
        safe = jnp.where(small, 1, d)
        quotient = ((native(u + safe) - native(u)) / safe - first(u)) / safe
        local = jnp.where(small, d, 0)

        # A compiler loop keeps the large sample grid out of a quadrature axis.
        def term(i, result):
            step = jnp.asarray(nodes)[i]
            weight = jnp.asarray(weights)[i]
            return result + weight * (1 - step) * second(u + step * local)

        integral = jax.lax.fori_loop(0, len(nodes), term, jnp.zeros_like(d))
        slope_center = first(-jnp.abs(center)) if name == "tanh" else first(center)
        response = polarity * jnp.where(small, integral, quotient) * h**2 + slope_center * a
        valid = (dl <= delta) & (delta <= du)
        if turns:
            valid = valid.at[2:].set(valid[2:] & (t != 0))
        return (
            jnp.min(jnp.where(valid, response, jnp.inf), axis=0),
            jnp.max(jnp.where(valid, response, -jnp.inf), axis=0),
        )

    grid = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, 4097)
    grid = np.column_stack((grid, np.zeros_like(c)))
    # Sample both sides of every clipping and turning boundary, including
    # the isolated feasible offsets of a singleton polynomial.
    bounds = []
    for level, a in product(([yl, yu] if clip else []) + list(turns), (al, au)):
        d = c - level
        disc = g**2 - 4 * a * d
        q = -0.5 * (g + np.copysign(np.sqrt(np.maximum(disc, 0)), g))
        with np.errstate(divide="ignore", invalid="ignore"):
            roots = (np.where(a != 0, q / a, -d / g), d / q)
        for root in roots:
            root = np.where((disc >= 0) & np.isfinite(root), np.clip(root, lo, hi), 0)
            bounds.extend(
                (
                    root,
                    np.maximum(lo, np.nextafter(root, -np.inf)),
                    np.minimum(hi, np.nextafter(root, np.inf)),
                )
            )
    if bounds:
        grid = np.column_stack((grid, *bounds))
    # The probes next to zero can be subnormal. Native kernels may flush
    # them, and the subsequent finite-precision MP quotient is meaningless
    # when the displacement vanishes on addition to its center.
    grid = np.where(np.abs(grid) >= np.finfo(np.float64).tiny, grid, 0)
    grid.sort(axis=1)
    hull = np.asarray(samples(grid))
    indices = np.stack((hull[0].argmin(axis=1), hull[1].argmax(axis=1)), axis=1)
    targets = np.take_along_axis(grid, indices, axis=1)
    left = np.take_along_axis(grid, np.maximum(0, indices - 1), axis=1)
    right = np.take_along_axis(grid, np.minimum(grid.shape[1] - 1, indices + 1), axis=1)
    phi = (np.sqrt(5) - 1) / 2
    for _ in range(45):
        x1 = right - phi * (right - left)
        x2 = left + phi * (right - left)
        result = np.asarray(samples(np.column_stack((x1, x2))))
        move_left = np.column_stack(
            (result[0, :, 0] > result[0, :, 2], result[1, :, 1] < result[1, :, 3])
        )
        left, right = np.where(move_left, x1, left), np.where(move_left, right, x2)

    hull = np.empty((2, len(c)))
    width = np.empty(len(c))
    with mp.workdps(145):
        for i, row in enumerate(zip(c, g, al, au, yl, yu, strict=True)):
            center, s, a, b, ylo, yhi = (mp.mpf(float(x)) for x in row)
            _, derivative, curvature = ref.coefficients(center)[:3]
            points = [mp.mpf(float(t)) for t in (lo[i], 0, hi[i], *targets[i], *left[i], *right[i])]
            for level, coeff in product([ylo, yhi, *ref.extrema.get(0, ())], (a, b)):
                if not mp.isfinite(level):
                    continue
                d = center - level
                if coeff:
                    disc = s * s - 4 * coeff * d
                    if disc >= 0:
                        points.extend(
                            ((-s - mp.sqrt(disc)) / (2 * coeff), (-s + mp.sqrt(disc)) / (2 * coeff))
                        )
                elif s:
                    points.append(-d / s)
            extrema = []
            for t in points:
                if not lo[i] <= t <= hi[i]:
                    continue
                if not t:
                    extrema.extend(derivative * coeff + curvature * s * s for coeff in (a, b))
                    continue
                low = max(ylo, center + t * (s + a * t))
                high = min(yhi, center + t * (s + b * t))
                if low > high:
                    continue
                for y in (low, high, *ref.extrema.get(0, ())):
                    if low <= y <= high:
                        extrema.append((ref.difference(center, y) - derivative * s * t) / (t * t))
            lower, upper = min(extrema), max(extrema)
            hull[:, i] = float(lower), float(upper)
            width[i] = float(upper - lower)
    return hull, width


def _scalar(name, dtype, clip):
    c, g, al, au, l, u = _scalar_data(name, dtype)
    yl, yu = _levels(c, dtype, clip)
    p = MixedIntervalPolynomial(
        jnp.asarray([c, g]), Interval(jnp.asarray(al[None]), jnp.asarray(au[None])), dim=1
    )
    x = Interval(jnp.asarray(l[None]), jnp.asarray(u[None]))
    y = Interval(jnp.asarray(yl), jnp.asarray(yu)) if clip else None
    ref = PRIMITIVES[name]
    plan = dispatch.plan(
        ref.primitive, p, dispatch.Selection(2, 1, "specialized", "jax"), ref.params
    )
    out, timing = _measure(lambda p, x, y: plan.launch(p, x, y)[0], (p, x, y))
    return {
        "rule": plan.composition.factory.jax.__name__,
        "endpoints": np.asarray(ia.endpoints(out.interval_coeffs))[:, 0].tolist(),
        "milliseconds": timing,
    }


def _chain(dtype, depth):
    def forward(x):
        for _ in range(depth):
            x = jax.nn.softplus(1.7 * x - 1.4)
        return x

    bound = autobounds.taylor_bounds(
        forward,
        2,
        composition_algorithm="specialized",
        composition_implementation="jax",
        batched=True,
    )
    c = jnp.linspace(-2, 2, 4096, dtype=dtype)[:, None]
    x = Interval(c - 0.5, c + 0.5)
    result, timing = _measure(lambda c, x: bound(c, x_trust_region=x), (c, x))
    lo, hi = ia.endpoints(result.polynomial_enclosure.interval_coeffs)
    samples = jnp.clip(
        c + jnp.linspace(-0.5, 0.5, 21, dtype=dtype)[:, None, None], x.lower, x.upper
    )
    values = jax.jit(jax.vmap(forward))(samples)
    lower, upper = ia.endpoints(jax.jit(jax.vmap(result))(samples))
    error = jnp.maximum(0, jnp.maximum(lower - values, values - upper))
    ulps = jnp.abs(jnp.nextafter(values, jnp.inf) - values)
    value, slope = jax.jit(lambda c: jax.jvp(forward, (c,), (jnp.ones_like(c),)))(c)
    fixed = result.polynomial_enclosure.real_coeffs
    return {
        "max_top_width": float(jnp.max(hi - lo)),
        "median_top_width": float(jnp.median(hi - lo)),
        "sample_max_abs_miss": float(jnp.maximum(0, jnp.max(error))),
        "sample_max_rel_miss": float(jnp.max(error / jnp.abs(values))),
        "sample_max_output_ulp_miss": float(jnp.max(error / ulps)),
        "center_value_max_abs_error": float(jnp.max(jnp.abs(fixed[0] - value))),
        "center_slope_max_abs_error": float(jnp.max(jnp.abs(fixed[1] - slope))),
        "milliseconds": timing,
    }


def _comparison(old, new, reference, dtype):
    reference, sampled_width = reference
    old, new = (np.array(row["endpoints"], dtype=dtype) for row in (old, new))
    with np.errstate(over="ignore", invalid="ignore"):
        ulp = np.abs(np.nextafter(new, np.where(new >= 0, np.inf, -np.inf).astype(dtype)) - new)
        old_ulp = np.abs(np.nextafter(old, np.where(old >= 0, np.inf, -np.inf).astype(dtype)) - old)
    new, old, ulp, old_ulp = (x.astype(np.float64) for x in (new, old, ulp, old_ulp))
    miss = np.maximum(0, (new - reference) * np.array([[1], [-1]]))
    old_miss = np.maximum(0, (old - reference) * np.array([[1], [-1]]))
    overshoot = np.maximum(0, (old - new) * np.array([[1], [-1]]))
    scale = np.abs(reference)
    widths = {"old": old[1] - old[0], "new": new[1] - new[0], "sampled": sampled_width}
    positive = sampled_width > 0
    # A sampled width smaller than the spacing of either endpoint cannot be
    # recovered as a relative statistic from endpoint storage.
    resolved = sampled_width >= np.max(ulp, axis=0)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        gap = widths["new"][positive] / widths["sampled"][positive] - 1
        misses = np.any(miss > 4 * ulp, axis=0)
        dominance = np.any(overshoot > 4 * old_ulp, axis=0)
        return {
            "lanes": new.shape[1],
            "nonfinite": int(np.count_nonzero(~np.all(np.isfinite(new), axis=0))),
            "miss_lanes_over_4ulp": np.flatnonzero(misses).tolist(),
            "miss_lanes_within_4ulp": int(np.count_nonzero(np.any(miss > 0, axis=0) & ~misses)),
            "baseline_miss_lanes_over_4ulp": np.flatnonzero(
                np.any(old_miss > 4 * old_ulp, axis=0)
            ).tolist(),
            "max_miss_ulps": float(np.nanmax(miss / ulp)),
            "max_miss_abs": float(np.nanmax(miss)),
            "max_miss_rel_normal": float(
                np.nanmax(np.where(scale >= np.finfo(dtype).tiny, miss / scale, 0))
            ),
            "dominance_lanes_over_4ulp": np.flatnonzero(dominance).tolist(),
            "dominance_abs_max": float(np.nanmax(overshoot)),
            "median_width": {label: float(np.nanmedian(w)) for label, w in widths.items()},
            "max_width": {label: float(np.nanmax(w)) for label, w in widths.items()},
            "median_gap": float(np.nanmedian(gap)),
            "max_gap": float(np.nanmax(gap)),
            "median_resolvable_gap": float(
                np.median(widths["new"][resolved] / sampled_width[resolved] - 1)
            ),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--primitives", nargs="+", choices=CASES, default=CASES)
    task = parser.add_mutually_exclusive_group()
    task.add_argument("--skip-chain", action="store_true")
    task.add_argument("--chain-only", action="store_true")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_enable_compilation_cache", False)
    (device,) = jax.local_devices()[:1]
    result = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "device": device.device_kind,
        "jax": jax.__version__,
        "dirty": subprocess.run(["git", "diff", "--quiet"], check=False).returncode == 1,
        "scalar": {},
        "chain": {},
    }
    base = json.loads(args.baseline.read_text()) if args.baseline else None

    def save():
        if args.output:
            args.output.write_text(json.dumps(result, indent=2))

    for dtype in (np.float32, np.float64):
        names = () if args.chain_only else args.primitives
        for name, clip in product(names, (False, True)):
            key = f"{name}/{dtype.__name__}/{clip}"
            row = _scalar(name, dtype, clip)
            if base is not None:
                old = base["scalar"][key]
                row["comparison"] = _comparison(old, row, _reference(name, dtype, clip), dtype)
                print(
                    key,
                    old["rule"],
                    row["rule"],
                    old["milliseconds"],
                    row["milliseconds"],
                    row["comparison"],
                    flush=True,
                )
            result["scalar"][key] = row
            save()
        for depth in () if args.skip_chain else (2, 6):
            key = f"depth={depth}/{dtype.__name__}"
            row = _chain(dtype, depth)
            if base is not None:
                print(key, base["chain"][key], row, flush=True)
            result["chain"][key] = row
            save()
    if base is None and not args.output:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
