"""Capture and compare a deterministic composition grid.

Run with PYTHONPATH=src, CUDA visible, and XLA_PYTHON_CLIENT_PREALLOCATE=false.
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
from jnp_bounds.types import Interval, MixedIntervalPolynomial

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


def evaluate(backend):
    for degree, dim, dtype in product((1, 2, 3), (1, 2, 3), ("float32", "float64")):
        inner, region, supplied = polynomial(degree, dim, dtype)
        for algorithm in ALGORITHMS:
            arithmetic = TaylorEnclosureArithmetic(
                degree,
                region,
                composition_algorithm=algorithm,
                composition_implementation=backend,
            )
            for case, primitive, params in primitive_cases(dtype):
                get_fun = arithmetic.get_elementwise_fun
                if backend == "jax":
                    # Requesting an image through the current JAX composition API
                    # injects a range even when no Y was supplied.
                    compose = get_fun(primitive, params=params)
                    image_fn = catalog.get(primitive).jax.value_range
                else:
                    compose = get_fun(primitive, params=params, return_intermediate=True)
                for has_range, actual in ((False, None), (True, supplied)):
                    key = f"{case}/degree{degree}/dim{dim}/{dtype}/Y{int(has_range)}/{algorithm}/{backend}"
                    try:
                        if backend == "jax":
                            poly = compose(inner, actual)
                            domain = arithmetic.value_range(inner) if actual is None else actual
                            image = None if image_fn is None else image_fn(domain, **dict(params))
                        else:
                            result = compose(inner, actual)
                            poly, image = result.enclosure, result.trust_region
                        if image is None:
                            image = arithmetic.value_range(poly)
                        yield (
                            key,
                            {
                                "real": np.asarray(poly.real_coeffs),
                                "top": np.stack(ia.endpoints(poly.interval_coeffs)),
                                "image": np.stack(ia.endpoints(image)),
                            },
                        )
                    except Exception as exc:
                        raise RuntimeError(f"Composition case failed: {key}") from exc
        print(f"{backend}: degree {degree}, dimension {dim}, {dtype}", flush=True)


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


def compare(key, actual, reference):
    equal = True
    for field, a in actual.items():
        b = reference[f"{key}/{field}"]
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
        if field != "real":
            with np.errstate(invalid="ignore", divide="ignore"):
                wa, wb = (x[1].astype(np.longdouble) - x[0] for x in (a, b))
                ratio = wa / wb
                ratio = np.where((wa == 0) & (wb == 0), 1, ratio)
            valid = np.isfinite(wa) & np.isfinite(wb)
            if np.any(valid):
                summary += f" width_ratio_min/max={ratio[valid].min():.9g}/{ratio[valid].max():.9g}"
        print(f"{key}/{field} {summary}")
    return equal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("save", "diff"))
    parser.add_argument("label")
    parser.add_argument("--backend", choices=BACKENDS, action="append")
    args = parser.parse_args()
    if Path(args.label).name != args.label or args.label in ("", ".", ".."):
        parser.error("label must be a single directory name")
    jax.config.update("jax_enable_x64", True)
    for backend in args.backend or BACKENDS:
        path = ROOT / args.label / f"{backend}.npz"
        cases = evaluate(backend)
        if args.mode == "save":
            arrays = {
                f"{key}/{field}": value for key, case in cases for field, value in case.items()
            }
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                np.savez_compressed(stream, **arrays)
            print(f"Saved {len(arrays) // 3} cases to {path}")
        else:
            with np.load(path, allow_pickle=False) as reference:
                pending = set(reference.files)
                differences = 0
                for key, case in cases:
                    fields = {f"{key}/{field}" for field in case}
                    missing = fields - pending
                    if missing:
                        print(f"{key} missing fields in reference: {sorted(missing)}")
                        differences += 1
                    else:
                        differences += not compare(key, case, reference)
                    pending -= fields
                print(
                    f"{backend}: {differences} differing cases, {len(pending)} reference-only arrays"
                )
                if pending:
                    print("\n".join(sorted(pending)))


if __name__ == "__main__":
    main()
