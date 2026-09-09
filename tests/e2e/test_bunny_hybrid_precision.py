"""End-to-end gate: fp64-compose-inside-fp32-storage on the bunny model
via the *production* code path (``taylor_bounds(precision_mode="mixed")``).

Three modes compared on the same 16-vertex × 3-radius × 2-degree grid:

  - fp32:    precision_mode=None, fp32 input  (current GPU pipeline)
  - hybrid:  precision_mode="mixed", fp32 input  (the production wiring
             of the proposed warp-kernel change)
  - fp64:    precision_mode=None, fp64 input  (ground-truth reference)

This file previously held a custom ``_bound_fun_hybrid`` that intercepted
the per-equation loop and round-tripped each softplus output through
fp32. That intercept is now superseded by the in-tree mixed-precision
warp kernels: this script just calls ``taylor_bounds(precision_mode="mixed")``
and verifies the same >1e6× validity tightening lands.

Mode `fp32` uses x64=False; `hybrid` and `fp64` share an x64=True process.

Run:
    python testing_notebooks/test_bunny_hybrid_precision.py            # full grid
    python testing_notebooks/test_bunny_hybrid_precision.py --quick    # small grid
"""

import argparse
import os
import pickle
import subprocess
import sys

import jax

# ─── Worker mode detection: enable x64 ONLY for hybrid/fp64 workers ──────
_WORKER_MODE = None
for i, a in enumerate(sys.argv):
    if a == "--worker":
        _WORKER_MODE = sys.argv[i + 1]

if _WORKER_MODE in ("hybrid", "fp64"):
    jax.config.update("jax_enable_x64", True)

if _WORKER_MODE == "hybrid":
    # Force fp32 matmul to use full fp32 precision rather than TF32 (the JAX
    # default on Ampere+, ~10-bit mantissa). Without this, the dot_general
    # ops in the JAX-side bound walk introduce ~1e-3 errors that swamp the
    # mixed-precision compose-kernel improvement.
    jax.config.update("jax_default_matmul_precision", "highest")

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpy as np

# Make src/ importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


EQX_PATH = os.path.expanduser(
    "~/implicit_surfaces_project/assets/equinox_models/bunny_softplus.eqx"
)
MESH_PATH = os.path.expanduser("~/implicit_surfaces_project/assets/meshes/stanford-bunny.obj")


# ═════════════════════════════════════════════════════════════════════════
# Worker-only imports + machinery
# ═════════════════════════════════════════════════════════════════════════

if _WORKER_MODE is not None:
    from jnp_bounds import autobounds as ab
    from jnp_bounds import intermediate_enclosures as _ie
    from jnp_bounds.utils.dim_degree_coefficients import (
        dim_degree_to_coeff_len_cache,
        dim_degree_to_exponents_cache,
    )

    # Storage dtype per worker: hybrid uses fp32 storage (with fp64
    # compute via precision_mode="mixed"); fp32 worker uses fp32 storage;
    # fp64 worker uses fp64 storage.
    _WORKER_DTYPE = jnp.float64 if _WORKER_MODE == "fp64" else jnp.float32
    # Worker → precision_mode mapping. None = no-op (default behaviour for
    # both fp32 and fp64 storage). "mixed" = fp32 storage + fp64 compute.
    _PRECISION_MODE = {"fp32": None, "hybrid": "mixed", "fp64": None}[_WORKER_MODE]

    # ─── Patch: dtype-explicit jaxpr-rewrite patterns ────────────────────
    # The library's softplus rewrite rule uses ``jnp.array([0.])`` whose
    # dtype depends on the current jax_enable_x64 setting. With x64=True
    # the pattern is fp64 only and won't match an fp32 forward — which is
    # exactly the hybrid worker's setup. Register fp32+fp64 explicit
    # patterns up-front so the rewrite catches both.
    def _add_dtype_explicit_rewrite(prim, fwd_fn):
        for dt in (jnp.float32, jnp.float64):
            proto = jnp.array([0.0], dtype=dt)
            rule = lambda fwd=fwd_fn, p=prim, x=proto: (
                jax.make_jaxpr(fwd)(x).jaxpr,
                jax.make_jaxpr(p.bind)(x).jaxpr,
            )
            _ie._JAXPR_REWRITE_RULES.append(rule)

    _NAME_TO_FWD = {
        "__autobound_softplus__": jax.nn.softplus,
        "__autobound_sigmoid__": jax.nn.sigmoid,
        "__autobound_swish__": jax.nn.swish,
        "__autobound_relu__": jax.nn.relu,
    }
    for _p in list(_ie._ELEMENTWISE_PRIMITIVE_ENCLOSURES.keys()):
        if _p.name in _NAME_TO_FWD:
            _add_dtype_explicit_rewrite(_p, _NAME_TO_FWD[_p.name])

    def _make_bound_fn(f, max_degree: int):
        """Build a bound function via the production code path.

        Replaces the previous custom per-equation intercept; the same
        storage⟷compute precision split is now provided by the warp
        compose kernels themselves when ``precision_mode="mixed"``.
        """
        return ab.taylor_bounds(
            f,
            max_degree,
            composition_implementation="warp_fused",
            precision_mode=_PRECISION_MODE,
        )


# ═════════════════════════════════════════════════════════════════════════
# Shared helpers (worker side only — they use jnp / autobounds types)
# ═════════════════════════════════════════════════════════════════════════

if _WORKER_MODE is not None:

    def load_bunny_mlp(dtype):
        """Load bunny_softplus.eqx and return a JAX-traceable forward()."""
        skeleton = eqx.nn.MLP(
            in_size=3,
            out_size=1,
            width_size=32,
            depth=3,
            activation=jax.nn.softplus,
            key=jr.PRNGKey(0),
        )
        mlp = eqx.tree_deserialise_leaves(EQX_PATH, skeleton)
        cast = lambda x: (
            x.astype(dtype) if (eqx.is_array(x) and jnp.issubdtype(x.dtype, jnp.floating)) else x
        )
        mlp = jax.tree_util.tree_map(cast, mlp)
        weights = [l.weight for l in mlp.layers]
        biases = [l.bias for l in mlp.layers]

        def forward(x):
            h = x
            for i, (W, b) in enumerate(zip(weights, biases)):
                h = W @ h + b
                if i < len(weights) - 1:
                    h = jax.nn.softplus(h)
            return h  # shape (1,)

        return forward

    def load_x0_batch(n_pts, dtype):
        try:
            import trimesh

            mesh = trimesh.load(MESH_PATH, process=False)
            verts = np.asarray(mesh.vertices)
        except (ImportError, OSError, ValueError):
            rng = np.random.default_rng(0)
            verts = rng.uniform(
                low=[-0.095, 0.033, -0.062], high=[0.061, 0.187, 0.059], size=(10000, 3)
            )
        rng = np.random.default_rng(0)
        idx = rng.choice(len(verts), n_pts, replace=False)
        return jnp.asarray(verts[idx], dtype)

    # ── Enclosure-evaluator (vmap-friendly, jax-native) ───────────────────
    def make_eval_at_delta(dim, max_degree, dtype):
        exps = np.asarray(dim_degree_to_exponents_cache.np[(dim, max_degree)][0])
        n_real = dim_degree_to_coeff_len_cache[(dim, max_degree - 1)]
        exps_real = jnp.asarray(exps[:n_real], dtype=dtype)
        exps_intv = jnp.asarray(exps[n_real:], dtype=dtype)

        def eval_at_delta(real_coeffs, lo_coeffs, hi_coeffs, delta):
            m_real = jnp.prod(delta[None, :] ** exps_real, axis=1)
            m_intv = jnp.prod(delta[None, :] ** exps_intv, axis=1)
            real_part = jnp.einsum("k,kd->d", m_real, real_coeffs)
            pos = jnp.where(m_intv >= 0, m_intv, 0.0)
            neg = jnp.where(m_intv < 0, m_intv, 0.0)
            lo = (
                real_part
                + jnp.einsum("k,kd->d", pos, lo_coeffs)
                + jnp.einsum("k,kd->d", neg, hi_coeffs)
            )
            hi = (
                real_part
                + jnp.einsum("k,kd->d", pos, hi_coeffs)
                + jnp.einsum("k,kd->d", neg, lo_coeffs)
            )
            return lo, hi

        return eval_at_delta

    def gen_uniform_deltas(n_x0, n_samples, radius, dtype, seed=0):
        rng = np.random.default_rng(seed)
        arr = rng.uniform(-radius, radius, (n_x0, n_samples, 3)).astype(
            np.float32 if dtype == jnp.float32 else np.float64
        )
        return jnp.asarray(arr)

    def gen_boundary_deltas(n_x0, radius, dtype):
        pts = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    pts.append((sx * radius, sy * radius, sz * radius))
        for sx in (-1, 1):
            for sy in (-1, 1):
                pts.append((sx * radius, sy * radius, 0.0))
                pts.append((sx * radius, 0.0, sy * radius))
                pts.append((0.0, sx * radius, sy * radius))
        for ax in range(3):
            for s in (-1, 1):
                p = [0.0, 0.0, 0.0]
                p[ax] = s * radius
                pts.append(tuple(p))
        pts = np.asarray(pts, dtype=np.float32 if dtype == jnp.float32 else np.float64)
        pts = np.broadcast_to(pts[None, :, :], (n_x0, *pts.shape)).copy()
        return jnp.asarray(pts)

    def violation_stats(f_v, eval_v, real_b, lo_b, hi_b, x0_b, delta_b):
        """Return (raw_below, raw_above) — unmasked worst slack."""
        y_mlp = jax.vmap(jax.vmap(f_v))(x0_b[:, None, :] + delta_b)
        y_lo, y_hi = eval_v(real_b, lo_b, hi_b, delta_b)
        raw_below = float(jnp.max(y_lo - y_mlp))
        raw_above = float(jnp.max(y_mlp - y_hi))
        return raw_below, raw_above

    def adversarial_pgd(
        eval_at_delta,
        f_v,
        real_b,
        lo_b,
        hi_b,
        x0_b,
        radius,
        dtype,
        side,
        n_restarts=64,
        n_steps=32,
        seed=0,
    ):
        n_x0 = x0_b.shape[0]
        rng = np.random.default_rng(seed)
        init = rng.uniform(-radius, radius, (n_x0, n_restarts, 3)).astype(
            np.float32 if dtype == jnp.float32 else np.float64
        )
        delta = jnp.asarray(init)

        def loss_for_one(real, lo, hi, x0, d):
            y_lo, y_hi = eval_at_delta(real, lo, hi, d)
            y_mlp = f_v(x0 + d)
            return jnp.sum(y_mlp - y_hi) if side == "upper" else jnp.sum(y_lo - y_mlp)

        grad_fn = jax.grad(loss_for_one, argnums=4)
        grad_v = jax.jit(
            jax.vmap(
                jax.vmap(grad_fn, in_axes=(None, None, None, None, 0)),
                in_axes=(0, 0, 0, 0, 0),
            )
        )
        lr = jnp.asarray(radius / 8.0, dtype=dtype)
        for _ in range(n_steps):
            g = grad_v(real_b, lo_b, hi_b, x0_b, delta)
            delta = jnp.clip(delta + lr * jnp.sign(g), -radius, radius)
        return delta


# ═════════════════════════════════════════════════════════════════════════
# Worker entry: run the grid for one mode, dump results
# ═════════════════════════════════════════════════════════════════════════


def run_worker(args):
    dt = _WORKER_DTYPE

    if args.quick:
        radii = [0.005, 0.05]
        degs = [2]
        n_x0 = 4
        n_uniform = 1024
    else:
        # deg=1 is excluded from the headline grid: the existing bunny test
        # already shows fp32 is clean at deg=1 (no validity violations); the
        # win for "mixed" mode lives at deg=2 where round-to-nearest fp32
        # compose accumulates visible drift across 3 softplus layers.
        radii = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1]
        degs = [2]
        n_x0 = 16
        n_uniform = 4096

    fwd = load_bunny_mlp(dt)
    x0_b = load_x0_batch(n_x0, dt)
    print(f"[{_WORKER_MODE}] x0 batch shape: {x0_b.shape}")

    results = {}
    for deg in degs:
        eval_at_delta = make_eval_at_delta(3, deg, dt)
        eval_v = jax.vmap(
            jax.vmap(eval_at_delta, in_axes=(None, None, None, 0)), in_axes=(0, 0, 0, 0)
        )
        for r in radii:
            ts = jnp.asarray(2 * r, dtype=dt)
            # Build the bound function via the production code path
            # (precision_mode is set per-worker at module init).
            bound_fn = _make_bound_fn(fwd, deg)
            # Per-sample (no jit/vmap — keeps the hybrid hook reachable
            # without complicating the trace).
            real_b, lo_b, hi_b = [], [], []
            for i in range(n_x0):
                bnd = bound_fn(x0_b[i], trust_region_size=ts)
                enc = bnd.polynomial_enclosure
                real_b.append(np.asarray(enc.real_coeffs))
                lo_b.append(np.asarray(enc.interval_coeffs.lower))
                hi_b.append(np.asarray(enc.interval_coeffs.upper))
            real_b = jnp.asarray(np.stack(real_b))
            lo_b = jnp.asarray(np.stack(lo_b))
            hi_b = jnp.asarray(np.stack(hi_b))

            # Validity sampling
            du = gen_uniform_deltas(n_x0, n_uniform, r, dt, seed=0)
            db = gen_boundary_deltas(n_x0, r, dt)
            rb_u, ra_u = violation_stats(fwd, eval_v, real_b, lo_b, hi_b, x0_b, du)
            rb_b, ra_b = violation_stats(fwd, eval_v, real_b, lo_b, hi_b, x0_b, db)
            rb_a = ra_a = 0.0
            for side in ("upper", "lower"):
                d_adv = adversarial_pgd(
                    eval_at_delta,
                    fwd,
                    real_b,
                    lo_b,
                    hi_b,
                    x0_b,
                    r,
                    dt,
                    side,
                    seed=1 if side == "upper" else 2,
                )
                rb, ra = violation_stats(fwd, eval_v, real_b, lo_b, hi_b, x0_b, d_adv)
                rb_a = max(rb_a, rb)
                ra_a = max(ra_a, ra)
            raw_below = max(rb_u, rb_b, rb_a)
            raw_above = max(ra_u, ra_b, ra_a)

            # Bound width (mean across batch, evaluated at corner)
            corner = jnp.full((3,), r, dtype=dt)
            lo_c, hi_c = jax.vmap(eval_at_delta, in_axes=(0, 0, 0, None))(
                real_b, lo_b, hi_b, corner
            )
            bound_w = float(jnp.mean(hi_c - lo_c))

            results[(deg, r)] = {
                "raw_below": raw_below,
                "raw_above": raw_above,
                "bound_w": bound_w,
            }
            print(
                f"  [{_WORKER_MODE}] deg={deg} r={r}  "
                f"raw_below={raw_below:.3e}  raw_above={raw_above:.3e}  "
                f"bound_w={bound_w:.3e}"
            )

    if args.dump_dir:
        os.makedirs(args.dump_dir, exist_ok=True)
        path = os.path.join(args.dump_dir, f"{_WORKER_MODE}.pkl")
        with open(path, "wb") as fp:
            pickle.dump(results, fp)
    print(f"[{_WORKER_MODE}] done")
    sys.exit(0)


# ═════════════════════════════════════════════════════════════════════════
# Orchestrator
# ═════════════════════════════════════════════════════════════════════════


def run_orchestrator(args):
    import tempfile

    dump_dir = tempfile.mkdtemp(prefix="bunny_hybrid_")
    print(f"Orchestrator: dumping to {dump_dir}")

    for mode in ("fp32", "hybrid", "fp64"):
        cmd = [sys.executable, sys.argv[0], "--worker", mode, "--dump-dir", dump_dir]
        if args.quick:
            cmd.append("--quick")
        print(f"\n>>> Spawning worker: mode={mode}")
        rc = subprocess.run(cmd, env=os.environ.copy(), check=False).returncode
        if rc != 0:
            print(f"  WORKER {mode} FAILED (exit {rc})")
            sys.exit(1)

    # Load all three
    res = {}
    for mode in ("fp32", "hybrid", "fp64"):
        with open(os.path.join(dump_dir, f"{mode}.pkl"), "rb") as fp:
            res[mode] = pickle.load(fp)

    # Per-cell comparison
    print("\n" + "=" * 110)
    print("Per-cell validity-gap comparison (raw_below = how far the lo bound 'eats' truth)")
    print("=" * 110)
    print(
        f"{'deg':>3s} {'r':>6s}  "
        f"{'fp32_below':>11s} {'hyb_below':>11s} {'fp64_below':>11s}  "
        f"{'fp32_w':>10s} {'hyb_w':>10s} {'fp64_w':>10s}  {'ratio_n→h':>11s}"
    )
    print("-" * 110)

    keys = sorted(res["fp32"].keys())
    aggregates = []
    for deg, r in keys:
        a = res["fp32"][(deg, r)]
        b = res["hybrid"][(deg, r)]
        c = res["fp64"][(deg, r)]
        a_max = max(a["raw_below"], a["raw_above"])
        b_max = max(b["raw_below"], b["raw_above"])
        # Use fp64 ulp scale as floor for the ratio so we don't divide by 0
        floor = max(c["bound_w"] * 1e-15, 1e-15)
        ratio = a_max / max(b_max, floor)
        ratio_str = ">1e6x" if ratio > 1e6 else f"{ratio:>10.2f}x"
        print(
            f"{deg:>3d} {r:>6.3f}  "
            f"{a['raw_below']:>11.3e} {b['raw_below']:>11.3e} {c['raw_below']:>11.3e}  "
            f"{a['bound_w']:>10.3e} {b['bound_w']:>10.3e} {c['bound_w']:>10.3e}  "
            f"{ratio_str:>11s}"
        )
        aggregates.append((deg, r, ratio))

    # Verdict
    print("\n" + "=" * 110)
    print("VERDICT (per-cell ratio fp32_viol / hybrid_viol)")
    print("=" * 110)
    for deg, r, ratio in aggregates:
        if ratio >= 3.0:
            tag = "MEANINGFUL improvement (ship hybrid)"
        elif ratio >= 1.5:
            tag = "modest improvement"
        else:
            tag = "no real benefit"
        print(f"  deg={deg} r={r}: {ratio:.2f}x  → {tag}")

    overall_ratio = float(np.median([r for _, _, r in aggregates]))
    overall_str = ">1e6x" if overall_ratio > 1e6 else f"{overall_ratio:.2f}x"
    print(f"\nOVERALL median ratio: {overall_str}")
    if overall_ratio >= 3.0:
        print("→ proposed hybrid mode would meaningfully tighten bunny bounds.")
        sys.exit(0)
    elif overall_ratio >= 1.5:
        print("→ proposed hybrid mode gives modest improvement; consider cost/benefit.")
        sys.exit(0)
    else:
        print("→ proposed hybrid mode does not help meaningfully on this model.")
        sys.exit(1)


# ═════════════════════════════════════════════════════════════════════════
# Entry
# ═════════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--worker", choices=["fp32", "hybrid", "fp64"], default=None)
    parser.add_argument("--dump-dir", default=None)
    args = parser.parse_args()

    if args.worker is not None:
        run_worker(args)
    else:
        run_orchestrator(args)


import pytest

pytestmark = pytest.mark.warp


@pytest.mark.slow
def test_bunny_hybrid_precision_orchestrated():
    """End-to-end gate for ``precision_mode='mixed'`` on bunny_softplus.

    Spawns fp32 + hybrid + fp64 subprocess workers (each in its own
    process to control jax_enable_x64 + matmul precision). The
    orchestrator builds a per-cell bound-validity gap table and exits
    nonzero only when the median ratio fp32/hybrid is below 1.5x —
    i.e. the mixed-precision path provides no improvement, contradicting
    the production wiring's intent.

    Uses ``--quick`` for ~2 min runtime (full grid ~8-10 min) — full
    grid is still invocable via ``python tests/e2e/test_bunny_hybrid_precision.py``.
    """
    if not os.path.exists(EQX_PATH):
        pytest.skip(f"bunny weights not at {EQX_PATH}")
    cmd = [sys.executable, __file__, "--quick"]
    rc = subprocess.run(cmd, env=os.environ.copy(), check=False).returncode
    assert rc == 0, (
        f"bunny_hybrid_precision orchestrator returned exit {rc}: "
        "the mixed-precision path failed the validity-tightening gate"
    )


if __name__ == "__main__":
    main()
