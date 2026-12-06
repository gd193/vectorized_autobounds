"""Attribute interval-width growth to individual jaxpr ops in a softplus MLP.

Walks the bound pipeline eagerly with ``taylor_bounds(..., trace_hook=...)``
and records, per eqn, the enclosure width entering and leaving the op. Widths
are reported two ways:

  * ``total`` — width of ``eval(poly, trust_region)``, the realised bound width
    at that node (what the user ultimately cares about).
  * ``rem``   — max width of the degree-``max_degree`` interval coefficients,
    the part that survives into downstream matmuls.

Tests three predictions about growth in a nonlinearity/matmul chain:

  P1  ``dot_general`` multiplies ``rem`` by the weight row L1 norm.
      Measured ratio should track ``max_i sum_k |W_ki|``. Excess over the
      L2 norm is what a zonotope remainder would recover.
  P2  the softplus enclosure's output ``rem`` scales as ``w_in ** max_degree``.
      Fitted exponent should approach ``max_degree``.
  P3  the whole chain scales as ``r ** (max_degree + 1)`` in trust radius,
      until P2's superlinear term takes over and the exponent collapses.

Usage:
    python diagnostics/trace_interval_growth.py
    python diagnostics/trace_interval_growth.py --depths 1,3,5,7 --d-hidden 256
    python diagnostics/trace_interval_growth.py --radii 0.001,0.005,0.02,0.05
    python diagnostics/trace_interval_growth.py --degrees 1,2,3 --samples 8
    python diagnostics/trace_interval_growth.py --csv /tmp/growth.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from collections.abc import Callable
from typing import Any, NamedTuple

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.3")

import jax
import jax.numpy as jnp
import numpy as np

from jnp_bounds import autobounds as ab
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.interval_arithmetic import Interval

_ACT_PRIMITIVE = "__autobound_softplus__"


# ── softplus MLP ───────────────────────────────────────────────────


def init_params(layer_sizes: list[int], key: jax.Array) -> list[tuple]:
    """He-initialised (W, b) pairs for the given layer widths."""
    params = []
    for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
        key, wk = jax.random.split(key)
        w = jax.random.normal(wk, (fan_in, fan_out), jnp.float32)
        params.append((w * math.sqrt(2.0 / fan_in), jnp.zeros((fan_out,), jnp.float32)))
    return params


def mlp(params: list[tuple], x: jnp.ndarray) -> jnp.ndarray:
    """Softplus MLP; final layer linear."""
    for w, b in params[:-1]:
        x = jax.nn.softplus(x @ w + b)
    w, b = params[-1]
    return x @ w + b


# ── width extraction ───────────────────────────────────────────────


class Record(NamedTuple):
    depth: int
    d_hidden: int
    radius: float
    degree: int
    sample: int
    order: int
    op: str
    w_in_total: float
    w_out_total: float
    w_in_rem: float
    w_out_rem: float
    l1_pred: float
    l2_pred: float


def _widths(poly: Any, trust_region: Interval) -> tuple[float, float]:
    """Returns (total bound width, max interval-coeff width) for one enclosure."""
    val = ipoly.eval(poly, trust_region)
    if isinstance(val, Interval):
        total = float(jnp.max(val.upper - val.lower))
    else:
        total = 0.0
    if poly.num_interval_coeffs:
        rem = float(jnp.max(poly.interval_coeffs.upper - poly.interval_coeffs.lower))
    else:
        rem = 0.0
    return total, rem


def _classify(name: str) -> str:
    if name == "dot_general":
        return "gemm"
    if name == _ACT_PRIMITIVE:
        return "softplus"
    if name in ("add", "add_any", "sub"):
        return "bias"
    return name


def _gemm_predictions(invars: list) -> tuple[float, float]:
    """Predicted max output remainder width of a gemm under two representations.

    ``l1`` is what the current per-coefficient interval remainder gives,
    ``|W|^T w``. ``l2`` is what an affine/zonotope remainder would give,
    ``sqrt((W*W)^T w^2)`` — correlated noise symbols cancel instead of summing.
    Their ratio is the per-layer tightening a zonotope remainder would buy.
    """
    w = None
    widths = None
    for inter in invars:
        if inter.is_constant():
            v = jnp.asarray(inter.constant_value())
            if v.ndim == 2:
                w = v
        else:
            poly = inter.enclosure
            if poly.num_interval_coeffs:
                widths = poly.interval_coeffs.upper - poly.interval_coeffs.lower
    if w is None or widths is None:
        return (float("nan"), float("nan"))
    l1 = widths @ jnp.abs(w)
    l2 = jnp.sqrt((widths * widths) @ (w * w))
    return float(jnp.max(l1)), float(jnp.max(l2))


def make_hook(records: list[Record], meta: dict) -> Callable:
    """Returns a trace_hook appending one Record per non-constant eqn."""
    counter = [0]

    def hook(operation, invar_intermediates, outvar_intermediates, trust_region):
        if all(i.is_constant() for i in invar_intermediates):
            return
        in_w = [
            _widths(i.enclosure, trust_region)
            for i in invar_intermediates
            if not i.is_constant()
        ]
        out_w = [_widths(o.enclosure, trust_region) for o in outvar_intermediates]
        name = _classify(
            operation.binding.primitive
            if operation.binding is not None
            else operation.eqns[0].primitive.name
        )
        l1, l2 = (
            _gemm_predictions(invar_intermediates)
            if name == "gemm"
            else (float("nan"), float("nan"))
        )
        records.append(
            Record(
                order=counter[0],
                op=name,
                w_in_total=max(w[0] for w in in_w),
                w_out_total=max(w[0] for w in out_w),
                w_in_rem=max(w[1] for w in in_w),
                w_out_rem=max(w[1] for w in out_w),
                l1_pred=l1,
                l2_pred=l2,
                **meta,
            )
        )
        counter[0] += 1

    return hook


# ── sweep ──────────────────────────────────────────────────────────


def run_case(
    depth: int,
    d_hidden: int,
    radius: float,
    degree: int,
    samples: int,
    d_in: int,
    seed: int,
) -> list[Record]:
    """Traces `samples` eager bound walks for one configuration."""
    key = jax.random.PRNGKey(seed)
    key, pk = jax.random.split(key)
    layers = [d_in] + [d_hidden] * depth + [1]
    params = init_params(layers, pk)

    out: list[Record] = []
    for s in range(samples):
        key, xk = jax.random.split(key)
        x0 = jax.random.normal(xk, (d_in,), jnp.float32)
        meta = dict(
            depth=depth, d_hidden=d_hidden, radius=radius, degree=degree, sample=s
        )
        bound_fn = ab.taylor_bounds(
            mlp,
            max_degree=degree,
            trace_hook=make_hook(out, meta),
            optimize=False,
            composition_implementation="jax",
            composition_algorithm="generic",
            interval_representation="endpoints",
        )
        bound_fn(params, x0, trust_region_size=jnp.asarray(radius, jnp.float32))
    return out


def _ratio(rec: Record, field: str) -> float:
    lo = getattr(rec, f"w_in_{field}")
    hi = getattr(rec, f"w_out_{field}")
    return hi / lo if lo > 0 else float("nan")


def _fit_loglog(xs: list[float], ys: list[float]) -> float:
    """Slope of log(y) vs log(x); nan if fewer than two usable points."""
    pts = [(math.log(x), math.log(y)) for x, y in zip(xs, ys) if x > 0 and y > 0]
    if len(pts) < 2:
        return float("nan")
    a = np.array(pts)
    return float(np.polyfit(a[:, 0], a[:, 1], 1)[0])


def report_p1(recs: list[Record]) -> None:
    """Measured gemm remainder width vs L1 and zonotope-L2 predictions."""
    print("\nP1  gemm remainder propagation")
    print(
        f"{'depth':>5} {'d_hid':>6} {'deg':>4} {'r':>7} "
        f"{'measured':>10} {'L1 pred':>10} {'meas/L1':>8} "
        f"{'L2 pred':>10} {'L1/L2':>7}"
    )
    keys = sorted(
        {(r.depth, r.d_hidden, r.degree, r.radius) for r in recs if r.op == "gemm"}
    )
    for depth, dh, deg, rad in keys:
        sel = [
            r
            for r in recs
            if r.op == "gemm"
            and r.w_in_rem > 0
            and (r.depth, r.d_hidden, r.degree, r.radius) == (depth, dh, deg, rad)
        ]
        if not sel:
            continue
        meas = float(np.mean([r.w_out_rem for r in sel]))
        l1 = float(np.mean([r.l1_pred for r in sel]))
        l2 = float(np.mean([r.l2_pred for r in sel]))
        print(
            f"{depth:>5} {dh:>6} {deg:>4} {rad:>7.4f} "
            f"{meas:>10.3e} {l1:>10.3e} {meas / l1:>8.3f} "
            f"{l2:>10.3e} {l1 / l2:>7.2f}"
        )
    print("  meas/L1 ≈ 1 confirms L1 propagation; L1/L2 is the per-layer")
    print("  tightening an affine/zonotope remainder would buy.")


def report_p2(recs: list[Record]) -> None:
    """softplus output remainder vs incoming total width, fitted exponent."""
    print("\nP2  softplus remainder exponent in incoming width")
    print(f"{'d_hid':>6} {'deg':>4} {'points':>7} {'exponent':>9} {'expected':>9}")
    for dh, deg in sorted({(r.d_hidden, r.degree) for r in recs}):
        sel = [
            r
            for r in recs
            if r.op == "softplus" and (r.d_hidden, r.degree) == (dh, deg)
        ]
        slope = _fit_loglog([r.w_in_total for r in sel], [r.w_out_rem for r in sel])
        print(f"{dh:>6} {deg:>4} {len(sel):>7} {slope:>9.2f} {deg:>9}")
    print("  exponent → max_degree means remainder is superlinear in incoming width.")


def report_p3(recs: list[Record]) -> None:
    """Final-node total width vs trust radius, fitted exponent."""
    print("\nP3  end-to-end width exponent in trust radius")
    print(f"{'depth':>5} {'d_hid':>6} {'deg':>4} {'exponent':>9} {'expected':>9}")
    for depth, dh, deg in sorted({(r.depth, r.d_hidden, r.degree) for r in recs}):
        by_r: dict[float, list[tuple[int, float]]] = {}
        for r in recs:
            if (r.depth, r.d_hidden, r.degree) != (depth, dh, deg):
                continue
            by_r.setdefault(r.radius, []).append((r.order, r.w_out_total))
        xs, ys = [], []
        for rad, pairs in sorted(by_r.items()):
            last = max(p[0] for p in pairs)
            finals = [w for o, w in pairs if o == last]
            xs.append(rad)
            ys.append(float(np.mean(finals)))
        print(f"{depth:>5} {dh:>6} {deg:>4} {_fit_loglog(xs, ys):>9.2f} {deg + 1:>9}")
    print("  exponent below max_degree+1 means the superlinear term dominates.")


def report_chain(recs: list[Record]) -> None:
    """Per-op width trace for one representative configuration."""
    if not recs:
        return
    depth = max(r.depth for r in recs)
    dh = max(r.d_hidden for r in recs)
    deg = max(r.degree for r in recs)
    rad = max(r.radius for r in recs)
    sel = sorted(
        [
            r
            for r in recs
            if (r.depth, r.d_hidden, r.degree, r.radius, r.sample)
            == (depth, dh, deg, rad, 0)
        ],
        key=lambda r: r.order,
    )
    if not sel:
        return
    print(f"\nchain trace  depth={depth} d_hidden={dh} degree={deg} r={rad}")
    print(
        f"{'#':>3} {'op':>12} {'w_in':>11} {'w_out':>11} {'x_tot':>8} "
        f"{'rem_in':>11} {'rem_out':>11} {'x_rem':>8}"
    )
    for r in sel:
        print(
            f"{r.order:>3} {r.op:>12} {r.w_in_total:>11.3e} {r.w_out_total:>11.3e} "
            f"{_ratio(r, 'total'):>8.2f} {r.w_in_rem:>11.3e} "
            f"{r.w_out_rem:>11.3e} {_ratio(r, 'rem'):>8.2f}"
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--depths", default="1,3,5")
    p.add_argument("--d-hidden", default="32,256")
    p.add_argument("--radii", default="0.001,0.005,0.02,0.05")
    p.add_argument("--degrees", default="1,2,3")
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--d-in", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--csv", default=None, help="write raw per-eqn records here")
    args = p.parse_args()

    depths = [int(v) for v in args.depths.split(",")]
    hiddens = [int(v) for v in args.d_hidden.split(",")]
    radii = [float(v) for v in args.radii.split(",")]
    degrees = [int(v) for v in args.degrees.split(",")]

    # Written incrementally: an eager walk costs tens of seconds, so a run
    # cut short still leaves usable data on disk.
    sink = None
    if args.csv:
        sink = csv.writer(open(args.csv, "w", newline="", buffering=1))
        sink.writerow(Record._fields)

    recs: list[Record] = []
    for deg in degrees:
        for dh in hiddens:
            for depth in depths:
                for rad in radii:
                    case = run_case(
                        depth, dh, rad, deg, args.samples, args.d_in, args.seed
                    )
                    recs.extend(case)
                    if sink is not None:
                        sink.writerows(case)
                    print(
                        f"traced depth={depth} d_hidden={dh} "
                        f"deg={deg} r={rad} ({len(recs)} eqns)",
                        flush=True,
                    )

    report_chain(recs)
    report_p1(recs)
    report_p2(recs)
    report_p3(recs)

    if args.csv:
        print(f"\nwrote {len(recs)} records to {args.csv}")


if __name__ == "__main__":
    main()
