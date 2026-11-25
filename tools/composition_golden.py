"""Capture and compare a deterministic composition grid.

Run with PYTHONPATH=src, CUDA visible, and XLA_PYTHON_CLIENT_PREALLOCATE=false.

The extended grid supplements the standard grid with affine, padded, fixed-only and
compact-storage cases. It captures coefficients without requesting an image.
Its image is the public propagated range from a separate image-enabled call,
or the primary output polynomial's range if the provider supplies no image.
The separate call keeps historical image propagation from changing which
argument range the primary composition receives.

Capture once with the save command. The diff command can evaluate the working
tree or read an existing capture with --actual-label. Use --reference-backend
to compare matching cases across backends.
"""

import argparse
from itertools import product
from math import comb
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic
from jnp_bounds.primitives import catalog
from jnp_bounds.types import Interval, MidpointRadius, MixedIntervalPolynomial, ScalarRadius

ROOT = Path("/system/user/publicwork/volkmann/composition_redesign/golden")
POWERS = (-1, -0.5, 0.5, 1.5, 2, 2.7, 3)
BACKENDS = ("jax", "warp", "warp_fused")
ALGORITHMS = ("generic", "specialized")


def primitive_cases(dtype):
    for name in sorted(catalog.primitives() - {"pow", "ipow"}):
        yield name, name, ()
    for name, exponents in (("pow", POWERS), ("ipow", (2, 3))):
        for exponent in exponents:
            stored = exponent if name == "ipow" else float(np.dtype(dtype).type(exponent))
            params = (("exponent", stored),)
            if name == "pow":
                params += (("native", name),)
            yield f"{name}={exponent:g}", name, params


def polynomial(degree, dim, dtype):
    rng = np.random.Generator(np.random.PCG64(20261124))
    fixed = comb(dim + degree - 1, dim)
    top = comb(dim + degree - 1, dim - 1)
    # Lanes span signed centers (including domain edges for log/pow) and
    # small to large perturbations with asymmetric coefficients.
    scales = np.array([0.01, 0.07, 0.16, 0.25, 0.6, 1.5, 0.3, 2.5])
    lanes = scales.size
    real = rng.uniform(-1, 1, (fixed, lanes)) * scales
    real[0] = [0.75, 1.5, 2, 3, -0.4, -2.5, 0.2, 6]
    middle = rng.uniform(-1, 1, (top, lanes)) * scales
    radius = rng.uniform(0.1, 1, (top, lanes)) * scales
    inner = MixedIntervalPolynomial.create(
        jnp.asarray(real, dtype),
        Interval(jnp.asarray(middle - radius, dtype), jnp.asarray(middle + radius, dtype)),
        dim=dim,
    )
    region = Interval(jnp.full(dim, -0.4, dtype), jnp.full(dim, 0.6, dtype))
    # An independent range for the target with the midpoint top coefficients.
    # Bound the midpoint polynomial by the triangle inequality and pad for rounding.
    error = np.sum(np.abs(real[1:]), axis=0) * 0.6
    error += np.sum(np.abs(middle), axis=0) * 0.6**degree + 1e-6
    supplied = Interval(jnp.asarray(real[0] - error, dtype), jnp.asarray(real[0] + error, dtype))
    return inner, region, supplied


def inputs(grid):
    if grid in ("standard", "all"):
        for degree, dim, dtype in product((1, 2, 3), (1, 2, 3), ("float32", "float64")):
            yield degree, dim, dtype, None, None
        if grid == "standard":
            return
    layouts = ("affine", "fixed", "midpoint_radius", "scalar_radius")
    for dim, dtype, layout in product((1, 2, 3), ("float32", "float64"), layouts):
        # Check every primitive in the scalar layout matrix and representative
        # transfer families in the multivariate matrix.
        cases = (
            None
            if dim == 1
            else {"sin", "swish", "softplus", "exp", "log", "pow=-1", "pow=0.5", "ipow=2"}
        )
        yield 2, dim, dtype, layout, cases
    for dim, dtype in product((1, 2, 3), ("float32", "float64")):
        # Phase 1's generic composer cannot compose a degree-two enclosure
        # with a constant. The padded rows explicitly support that layout.
        yield 2, dim, dtype, "padded", {"exp", "log", "pow=-1", "pow=0.5", "ipow=2"}
    for dtype, layout in product(("float32", "float64"), ("midpoint_radius", "scalar_radius")):
        yield 3, 1, dtype, layout, {"softplus"}


def convert_layout(poly, region, layout):
    if layout in ("affine", "fixed", "padded"):
        real = poly.real_coeffs
        if layout == "fixed":
            lo, hi = ia.endpoints(poly.interval_coeffs)
            real = jnp.concatenate((real, (lo + hi) * 0.5))
        else:
            real = real[: 1 if layout == "padded" else poly.dim + 1]
        return MixedIntervalPolynomial.create(real, poly.interval_coeffs[:0], dim=poly.dim), region
    representation = MidpointRadius if layout == "midpoint_radius" else ScalarRadius
    top = ia.convert(poly.interval_coeffs, representation)
    region = ia.convert(region, MidpointRadius)
    if representation is ScalarRadius:
        # Coordinates are independent here. Only coefficient feature lanes
        # share a radius, never the axes of the trust region.
        region = ia.scalar_radius_compact(region, vector_axis=None)
    return MixedIntervalPolynomial.create(poly.real_coeffs, top, dim=poly.dim), region


def storage_metadata(top):
    if isinstance(top, ScalarRadius):
        axis = top.vector_axis if top.vector_axis is not None else 0
        return np.array([2, axis, *top.radius.shape], dtype=np.int64)
    if isinstance(top, MidpointRadius):
        return np.array([1, 0, *top.radius.shape], dtype=np.int64)
    return np.array([0, 0], dtype=np.int64)


def evaluate(backend, grid="standard"):
    for degree, dim, dtype, layout, cases in inputs(grid):
        inner, region, supplied = polynomial(degree, dim, dtype)
        if layout is not None:
            inner, region = convert_layout(inner, region, layout)
        algorithms = ("specialized",) if layout == "padded" else ALGORITHMS
        for algorithm in algorithms:
            arithmetic = TaylorEnclosureArithmetic(
                degree,
                region,
                composition_algorithm=algorithm,
                composition_implementation=backend,
            )
            for case, primitive, params in primitive_cases(dtype):
                if cases is not None and case not in cases:
                    continue
                with_image = arithmetic.get_elementwise_fun(
                    primitive, params=params, return_intermediate=True
                )
                if layout is not None:
                    compose = arithmetic.get_elementwise_fun(primitive, params=params)
                    captures_image = (
                        backend != "jax" or catalog.get(primitive).jax.value_range is not None
                    )
                for has_range, actual in ((False, None), (True, supplied)):
                    key = f"{case}/degree{degree}/dim{dim}/{dtype}/Y{int(has_range)}/{algorithm}/{backend}"
                    if layout is not None:
                        key += f"/{layout}"
                    try:
                        if layout is None:
                            result = with_image(inner, actual)
                            poly, image = result.enclosure, result.trust_region
                        else:
                            poly = compose(inner, actual)
                            image = (
                                with_image(inner, actual).trust_region if captures_image else None
                            )
                        if image is None:
                            image = arithmetic.value_range(poly)
                        arrays = {
                            "real": np.asarray(poly.real_coeffs),
                            "top": np.stack(ia.endpoints(poly.interval_coeffs)),
                            "image": np.stack(ia.endpoints(image)),
                        }
                        if layout is not None:
                            arrays["storage"] = storage_metadata(poly.interval_coeffs)
                        yield key, arrays
                    except Exception as exc:
                        raise RuntimeError(f"Composition case failed: {key}") from exc
        print(f"{backend}: degree {degree}, dimension {dim}, {dtype}, {layout or grid}", flush=True)


def ulp(a, b):
    # Map IEEE encodings to monotonically ordered unsigned integers.
    mask = np.isfinite(a) & np.isfinite(b)
    uint = np.dtype(f"uint{a.dtype.itemsize * 8}")
    sign = np.array(1 << (a.dtype.itemsize * 8 - 1), dtype=uint)

    def ordered(x):
        bits = x[mask].view(uint)
        return np.where(bits & sign, ~bits, bits ^ sign)

    x, y = ordered(a), ordered(b)
    return int(np.max(np.maximum(x, y) - np.minimum(x, y), initial=0))


def compare(key, actual, reference, reference_key=None):
    reference_key = key if reference_key is None else reference_key
    same_storage = "storage" not in actual or np.array_equal(
        actual["storage"], reference[f"{reference_key}/storage"]
    )
    equal = True
    for field, a in actual.items():
        b = reference[f"{reference_key}/{field}"]
        if field == "storage":
            same = np.array_equal(a, b)
            equal &= same
            print(
                f"{key}/{field} bitwise={same} metadata_mismatch={not same}"
                f" current={a.tolist()} reference={b.tolist()}"
            )
            continue
        if a.shape != b.shape or a.dtype != b.dtype:
            print(f"{key}/{field} shape or dtype changed")
            equal = False
            continue
        same = a.tobytes() == b.tobytes()
        equal &= same
        classification = np.array_equal(np.isfinite(a), np.isfinite(b))
        classification &= np.array_equal(np.isnan(a), np.isnan(b))
        classification &= np.array_equal(np.isposinf(a), np.isposinf(b))
        summary = f"bitwise={same} max_ulp={ulp(a, b)} classification_equal={classification}"
        if not classification:
            summary += (
                f" finite_to_nonfinite={np.count_nonzero(np.isfinite(b) & ~np.isfinite(a))}"
                f" nonfinite_to_finite={np.count_nonzero(np.isfinite(a) & ~np.isfinite(b))}"
            )
        if field == "image" or (field == "top" and same_storage):
            with np.errstate(invalid="ignore", divide="ignore"):
                wa, wb = (x[1].astype(np.longdouble) - x[0] for x in (a, b))
                ratio = wa / wb
                ratio = np.where((wa == 0) & (wb == 0), 1, ratio)
            valid = np.isfinite(wa) & np.isfinite(wb)
            if np.any(valid):
                summary += f" width_ratio_min/max={ratio[valid].min():.9g}/{ratio[valid].max():.9g}"
        print(f"{key}/{field} {summary}")
    top, old_top = actual["top"], reference[f"{reference_key}/top"]
    if top.shape == old_top.shape and top.dtype == old_top.dtype:
        bits = np.dtype(f"uint{top.dtype.itemsize * 8}")
        changed = np.any(top.view(bits) != old_top.view(bits), axis=(0, 1))
        finite, old_finite = (np.all(np.isfinite(x), axis=(0, 1)) for x in (top, old_top))
        real, old_real = actual["real"], reference[f"{reference_key}/real"]
        fixed_changed = (
            np.any(real.view(bits) != old_real.view(bits), axis=0)
            if real.shape == old_real.shape and real.dtype == old_real.dtype == top.dtype
            else np.ones_like(changed)
        )
        if np.any(changed | fixed_changed):
            both = changed & finite & old_finite & same_storage
            # Every axis in the golden grid has the same extent, so every
            # degree-d monomial has the same positive weight in this ratio.
            widths, old_widths = (x[1].astype(np.longdouble) - x[0] for x in (top, old_top))
            with np.errstate(invalid="ignore", divide="ignore"):
                old_score = np.sum(old_widths, axis=0)
                score = np.sum(widths, axis=0)
                score_ratio = np.where((score == 0) & (old_score == 0), 1, score / old_score)
                width_ratio = np.where((widths == 0) & (old_widths == 0), 1, widths / old_widths)
            print(
                f"{key} top_lane_audit"
                f" finite_losses={np.flatnonzero(old_finite & ~finite).tolist()}"
                f" finite_gains={np.flatnonzero(finite & ~old_finite).tolist()}"
                f" fixed_changes_on_finite={np.flatnonzero(old_finite & fixed_changed).tolist()}"
                f" changed_finite={np.flatnonzero(both).tolist()}"
                f" score_ratios={score_ratio[both].astype(float).tolist()}"
                f" coefficient_width_ratios={width_ratio[:, both].T.astype(float).tolist()}"
            )
    return equal


def _in_grid(case, grid):
    extended = len(case.split("/")) == 8
    return grid == "all" or extended == (grid == "extended")


def _captured_cases(path, grid):
    with np.load(path, allow_pickle=False) as data:
        keys = (name.removesuffix("/real") for name in data.files if name.endswith("/real"))
        for key in keys:
            if not _in_grid(key, grid):
                continue
            fields = ("real", "top", "image", "storage")
            yield (
                key,
                {field: data[f"{key}/{field}"] for field in fields if f"{key}/{field}" in data},
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("save", "diff"))
    parser.add_argument("label")
    parser.add_argument("--backend", choices=BACKENDS, action="append")
    parser.add_argument(
        "--grid",
        choices=("standard", "extended", "all"),
        default="standard",
        help="Use the standard matrix, its layout/storage supplement, or both.",
    )
    parser.add_argument(
        "--actual-label", help="Compare this saved capture instead of rerunning it."
    )
    parser.add_argument("--reference-backend", choices=BACKENDS)
    args = parser.parse_args()
    if args.mode != "diff" and (args.actual_label or args.reference_backend):
        parser.error("Capture comparisons require diff mode")
    for label in (args.label, args.actual_label):
        if label is not None and (Path(label).name != label or label in ("", ".", "..")):
            parser.error("label must be a single directory name")
    backends = args.backend or BACKENDS
    jax.config.update("jax_enable_x64", True)
    for backend in backends:
        reference_backend = args.reference_backend or backend
        path = ROOT / args.label / f"{reference_backend}.npz"
        cases = (
            _captured_cases(ROOT / args.actual_label / f"{backend}.npz", args.grid)
            if args.actual_label
            else evaluate(backend, args.grid)
        )
        if args.mode == "save":
            arrays = {
                f"{key}/{field}": value for key, case in cases for field, value in case.items()
            }
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                np.savez_compressed(stream, **arrays)
            print(f"Saved {sum(key.endswith('/real') for key in arrays)} cases to {path}")
        else:
            with np.load(path, allow_pickle=False) as reference:
                pending = {
                    name for name in reference.files if _in_grid(name.rsplit("/", 1)[0], args.grid)
                }
                differences = 0
                for key, case in cases:
                    key_parts = key.split("/")
                    key_parts[6] = reference_backend
                    reference_key = "/".join(key_parts)
                    fields = {f"{reference_key}/{field}" for field in case}
                    missing = fields - pending
                    if missing:
                        print(f"{key} missing fields in reference: {sorted(missing)}")
                        differences += 1
                    else:
                        differences += not compare(key, case, reference, reference_key)
                    pending -= fields
                print(
                    f"{backend}: {differences} differing cases, {len(pending)} reference-only arrays"
                )
                if pending:
                    print("\n".join(sorted(pending)))


if __name__ == "__main__":
    main()
