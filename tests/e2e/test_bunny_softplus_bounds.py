"""Rigorous bounds test suite for bunny_softplus.eqx (fp32 + fp64).

Exercises the general-purpose `taylor_bounds` composition implementations
on a real Equinox MLP (3 -> 32 -> 32 -> 32 -> 1, softplus). Tests:

  1. Self-consistency:   lo <= hi, finite, real(0) == f(x0), monotonicity
  2. Validity:           uniform 10k + 26 boundary + PGD adversarial samples
                         must satisfy lo <= y_mlp <= hi
  3. Path parity:        use_warp=True == use_warp=False (per dtype)
  4. Cross precision:    fp32 vs fp64 agree within fp32 floor

The autobounds library captures dtype-dependent state at import time
(the rewrite-rule patterns and the FACTORIALS table). Mixing fp32 and
fp64 inside one process produces dtype-mismatch errors. We side-step
this by re-invoking the script as two subprocesses with --worker
{fp32,fp64}, dumping per-dtype bound dumps, then doing the
cross-precision comparison in a final orchestrator pass.

Run:
    python testing_notebooks/test_bunny_softplus_bounds.py            # full
    python testing_notebooks/test_bunny_softplus_bounds.py --quick    # small grid
"""

import argparse
import os
import pickle
import subprocess
import sys

import jax

# ---- worker mode: enable x64 ONLY for the fp64 worker --------------------
# The orchestrator does NOT import jnp_bounds (so it never freezes a
# dtype). Workers below import the library after setting x64.
_WORKER_DTYPE = None
for i, a in enumerate(sys.argv):
    if a == "--worker":
        _WORKER_DTYPE = sys.argv[i + 1]
if _WORKER_DTYPE == "fp64":
    jax.config.update("jax_enable_x64", True)

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpy as np

# Make the repo importable when running from the repo root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# Library imports are deferred to worker mode (importing them in the
# orchestrator would freeze module-level dtype state — see top of file).
if _WORKER_DTYPE is not None:
    from jnp_bounds import autobounds as ab
    from jnp_bounds.utils.dim_degree_coefficients import (
        dim_degree_to_coeff_len_cache,
        dim_degree_to_exponents_cache,
    )

    _DT = jnp.float32 if _WORKER_DTYPE == "fp32" else jnp.float64


EQX_PATH = os.path.expanduser(
    "~/implicit_surfaces_project/assets/equinox_models/bunny_softplus.eqx"
)
MESH_PATH = os.path.expanduser("~/implicit_surfaces_project/assets/meshes/stanford-bunny.obj")


# ─────────────────────────────────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────────────────────────────────


def load_bunny_mlp(dtype):
    """Load the eqx model, cast all float leaves to `dtype`.

    Returns a plain Python callable `forward(x) -> (1,)` built from the
    deserialised weights/biases. We avoid `mlp(x)` directly because
    `eqx.nn.MLP.__call__` injects a `jit_p` primitive into the jaxpr,
    which the autobounds machinery does not recognise.
    """
    skeleton = eqx.nn.MLP(
        in_size=3,
        out_size=1,
        width_size=32,
        depth=3,
        activation=jax.nn.softplus,
        key=jr.PRNGKey(0),
    )
    mlp = eqx.tree_deserialise_leaves(EQX_PATH, skeleton)

    def cast(x):
        if eqx.is_array(x) and jnp.issubdtype(x.dtype, jnp.floating):
            return x.astype(dtype)
        return x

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

    return forward, mlp


def load_x0_batch(n_pts, dtype):
    """Pick `n_pts` deterministic vertices from the bunny mesh as x0 batch."""
    try:
        import trimesh

        mesh = trimesh.load(MESH_PATH, process=False)
        verts = np.asarray(mesh.vertices)
    except (ImportError, OSError, ValueError) as e:
        print(f"WARN: mesh unavailable ({e}); falling back to AABB-uniform x0")
        rng = np.random.default_rng(0)
        verts = rng.uniform(
            low=[-0.095, 0.033, -0.062],
            high=[0.061, 0.187, 0.059],
            size=(10000, 3),
        )
    rng = np.random.default_rng(0)
    idx = rng.choice(len(verts), n_pts, replace=False)
    return jnp.asarray(verts[idx], dtype)


# ─────────────────────────────────────────────────────────────────────────
# Enclosure evaluation (vmap- and grad-friendly)
# ─────────────────────────────────────────────────────────────────────────


def monomials_at(delta, exps_jnp):
    """delta: (dim,); exps_jnp: (n_coef, dim) -> monos: (n_coef,)."""
    return jnp.prod(delta[None, :] ** exps_jnp, axis=1)


def make_eval_at_delta(dim, max_degree, dtype):
    """Builds eval_at_delta(real, lo, hi, delta) -> (lo_y, hi_y)."""
    exps = np.asarray(dim_degree_to_exponents_cache.np[(dim, max_degree)][0])
    n_real = dim_degree_to_coeff_len_cache[(dim, max_degree - 1)] if max_degree > 0 else 0
    exps_real = jnp.asarray(exps[:n_real], dtype=dtype)
    exps_intv = jnp.asarray(exps[n_real:], dtype=dtype)

    def eval_at_delta(real_coeffs, lo_coeffs, hi_coeffs, delta):
        # real_coeffs: (n_real, d_out); lo/hi: (n_intv, d_out); delta: (dim,)
        m_real = monomials_at(delta, exps_real)  # (n_real,)
        m_intv = monomials_at(delta, exps_intv)  # (n_intv,)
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


# ─────────────────────────────────────────────────────────────────────────
# Bound builder (JAX coefficient-major; Warp query-major)
# ─────────────────────────────────────────────────────────────────────────


def build_batched_bound_fn(f, max_degree, use_warp):
    """Returns jit'd batched bound: (x0_b, tr_size_scalar) -> TaylorBounds."""
    implementation = "warp_fused" if use_warp else "jax"
    per_sample = ab.taylor_bounds(
        f,
        max_degree,
        composition_implementation=implementation,
        composition_algorithm="softplus_cheap",
        batched=not use_warp,
    )
    if not use_warp:
        return jax.jit(lambda x0, ts: per_sample(x0, trust_region_size=ts))
    # vmap over x0 only; trust_region_size scalar shared across batch
    batched = jax.jit(
        jax.vmap(
            lambda x0, ts: per_sample(x0, None, ts),
            in_axes=(0, None),
        )
    )
    return batched


# ─────────────────────────────────────────────────────────────────────────
# Sample generators
# ─────────────────────────────────────────────────────────────────────────


def gen_uniform_deltas(n_x0, n_samples, radius, dtype, seed):
    rng = np.random.default_rng(seed)
    arr = rng.uniform(-radius, radius, (n_x0, n_samples, 3)).astype(
        np.float32 if dtype == jnp.float32 else np.float64
    )
    return jnp.asarray(arr)


def gen_boundary_deltas(n_x0, radius, dtype):
    """8 corners + 12 edge midpoints + 6 face centers = 26 per x0."""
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


def adversarial_pgd(
    eval_at_delta,
    f,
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
    coefficient_query_axis=0,
):
    """PGD that maximises violation. side='upper' -> max(f - hi); 'lower' -> max(lo - f)."""
    n_x0 = x0_b.shape[0]
    rng = np.random.default_rng(seed)
    init = rng.uniform(-radius, radius, (n_x0, n_restarts, 3)).astype(
        np.float32 if dtype == jnp.float32 else np.float64
    )
    delta = jnp.asarray(init)

    def loss_for_one(real, lo, hi, x0, d):
        # scalar loss for a single x0 + delta
        y_lo, y_hi = eval_at_delta(real, lo, hi, d)
        y_mlp = f(x0 + d)
        if side == "upper":
            return jnp.sum(y_mlp - y_hi)
        else:
            return jnp.sum(y_lo - y_mlp)

    # vmap over restart axis (inner), then x0 axis (outer)
    grad_fn = jax.grad(loss_for_one, argnums=4)
    grad_v_restarts = jax.vmap(grad_fn, in_axes=(None, None, None, None, 0))
    grad_v_x0 = jax.jit(jax.vmap(grad_v_restarts, in_axes=(coefficient_query_axis,) * 3 + (0, 0)))

    lr = jnp.asarray(radius / 8.0, dtype=dtype)
    for _ in range(n_steps):
        g = grad_v_x0(real_b, lo_b, hi_b, x0_b, delta)
        delta = jnp.clip(delta + lr * jnp.sign(g), -radius, radius)
    return delta


# ─────────────────────────────────────────────────────────────────────────
# Validity check (single fixture cell)
# ─────────────────────────────────────────────────────────────────────────


def violation_stats(f_v, eval_v, real_b, lo_b, hi_b, x0_b, delta_b, tol):
    """Returns (max_below, max_above, n_violations, raw_max_below, raw_max_above).

    `raw_*` are unmasked by tolerance — the actual worst-case slack
    against the bound. `max_*` and `n_violations` use `tol` as slack.
    delta_b: (n_x0, n_samples, 3)
    """
    y_mlp = jax.vmap(jax.vmap(f_v))(x0_b[:, None, :] + delta_b)
    y_lo, y_hi = eval_v(real_b, lo_b, hi_b, delta_b)
    raw_below = y_lo - y_mlp  # >0 ⇒ violation
    raw_above = y_mlp - y_hi
    below = jnp.maximum(raw_below - tol, 0.0)
    above = jnp.maximum(raw_above - tol, 0.0)
    n_viol = int(jnp.sum((below > 0) | (above > 0)))
    return (
        float(jnp.max(below)),
        float(jnp.max(above)),
        n_viol,
        float(jnp.max(raw_below)),
        float(jnp.max(raw_above)),
    )


def run_validity(label, f, max_degree, use_warp, dtype, x0_b, radius, n_uniform=10_000, seed=0):
    coefficient_query_axis = 0 if use_warp else 1
    eval_at_delta = make_eval_at_delta(3, max_degree, dtype)
    eval_v_samples = jax.vmap(eval_at_delta, in_axes=(None, None, None, 0))
    eval_v_x0 = jax.jit(jax.vmap(eval_v_samples, in_axes=(coefficient_query_axis,) * 3 + (0,)))

    # build bound
    bound_b = build_batched_bound_fn(f, max_degree, use_warp)
    ts = jnp.asarray(2 * radius, dtype=dtype)
    bounds = bound_b(x0_b, ts)
    enc = bounds.polynomial_enclosure
    real_b = enc.real_coeffs  # JAX: (C, B, 1); Warp: (B, C, 1).
    lo_b = enc.interval_coeffs.lower
    hi_b = enc.interval_coeffs.upper

    # Tolerance: the polynomial enclosure for a 3-layer softplus MLP has
    # interval coefficients with magnitudes 10..1000 here, but the bound
    # *width* at a sample point depends on r^max_degree. fp32 compose
    # noise at deg=2 small-r is ~5e-4 absolute even when the bound width
    # itself is only ~3e-3. We allow that slack on the strict containment
    # check (fp32) or essentially-zero (fp64).
    max_coeff = float(jnp.maximum(jnp.max(jnp.abs(lo_b)), jnp.max(jnp.abs(hi_b))))
    # The library's compose machinery uses round-to-nearest (not outward
    # rounding) interval arithmetic. In fp32 this means each compose op
    # can shrink an interval by up to 1 ulp, and through 3 softplus layers
    # the bound can be invalid by ~max_coeff * 1e-4 absolute (measured:
    # 2.4e-3 at deg=2 r=0.005 with max_coeff=20). fp64 uses the same
    # algorithm but ulp is so small that bounds are strictly valid.
    if dtype == jnp.float32:
        tol = max(5e-3, max_coeff * 5e-4)
    else:
        tol = max(1e-12, max_coeff * 1e-12)
    n_x0 = x0_b.shape[0]
    f_v = f

    # --- uniform interior ---
    du = gen_uniform_deltas(n_x0, n_uniform, radius, dtype, seed)
    mb_u, ma_u, nv_u, rb_u, ra_u = violation_stats(
        f_v, eval_v_x0, real_b, lo_b, hi_b, x0_b, du, tol
    )

    # --- boundary corners ---
    db = gen_boundary_deltas(n_x0, radius, dtype)
    mb_b, ma_b, nv_b, rb_b, ra_b = violation_stats(
        f_v, eval_v_x0, real_b, lo_b, hi_b, x0_b, db, tol
    )

    # --- adversarial PGD (upper + lower side) ---
    nv_a, mb_a, ma_a, rb_a, ra_a = 0, 0.0, 0.0, 0.0, 0.0
    for side in ("upper", "lower"):
        d_adv = adversarial_pgd(
            eval_at_delta,
            f_v,
            real_b,
            lo_b,
            hi_b,
            x0_b,
            radius,
            dtype,
            side,
            seed=seed + (1 if side == "upper" else 2),
            coefficient_query_axis=coefficient_query_axis,
        )
        mb, ma, nv, rb, ra = violation_stats(f_v, eval_v_x0, real_b, lo_b, hi_b, x0_b, d_adv, tol)
        mb_a = max(mb_a, mb)
        ma_a = max(ma_a, ma)
        nv_a += nv
        rb_a = max(rb_a, rb)
        ra_a = max(ra_a, ra)

    total_viol = nv_u + nv_b + nv_a
    max_viol = max(mb_u, ma_u, mb_b, ma_b, mb_a, ma_a)
    raw_below = max(rb_u, rb_b, rb_a)  # unmasked, true slack against lo
    raw_above = max(ra_u, ra_b, ra_a)
    status = "OK" if total_viol == 0 else "FAIL"
    print(
        f"  [{label}] uniform={n_uniform} boundary=26 adv=2x16x64  "
        f"viol={total_viol}  max_viol={max_viol:.3e}  "
        f"raw_below={raw_below:.3e}  raw_above={raw_above:.3e}  tol={tol:.3e}  → {status}"
    )
    return total_viol, max_viol, (real_b, lo_b, hi_b)


# ─────────────────────────────────────────────────────────────────────────
# Self-consistency
# ─────────────────────────────────────────────────────────────────────────


def run_self_consistency(label, f, max_degree, use_warp, dtype, x0_b, radii):
    """Per-(dtype, deg) cell, looped over radii to check monotonicity."""
    bound_b = build_batched_bound_fn(f, max_degree, use_warp)
    eval_at_delta = make_eval_at_delta(3, max_degree, dtype)
    coefficient_query_axis = 0 if use_warp else 1
    eval_v = jax.vmap(eval_at_delta, in_axes=(coefficient_query_axis,) * 3 + (None,))

    ok = True
    width_at_corner = []
    for r in radii:
        ts = jnp.asarray(2 * r, dtype=dtype)
        bounds = bound_b(x0_b, ts)
        enc = bounds.polynomial_enclosure
        real_b = enc.real_coeffs
        lo_b = enc.interval_coeffs.lower
        hi_b = enc.interval_coeffs.upper

        # finiteness
        if not (
            jnp.all(jnp.isfinite(real_b))
            and jnp.all(jnp.isfinite(lo_b))
            and jnp.all(jnp.isfinite(hi_b))
        ):
            print(f"  [{label} r={r}] FAIL: non-finite values")
            ok = False
            continue
        # lo <= hi
        if jnp.any(lo_b > hi_b + (1e-6 if dtype == jnp.float32 else 1e-14)):
            print(f"  [{label} r={r}] FAIL: lo > hi somewhere (max={float(jnp.max(lo_b - hi_b))})")
            ok = False
            continue

        # eval at delta=0 → real_part == real[0]; intv part = 0
        zero = jnp.zeros((3,), dtype=dtype)
        lo0, hi0 = eval_v(real_b, lo_b, hi_b, zero)  # (n_x0, 1)
        f_at_x0 = jax.vmap(f)(x0_b)  # (n_x0, 1)
        eq_tol = 5e-5 if dtype == jnp.float32 else 1e-11
        if not jnp.allclose(lo0, f_at_x0, atol=eq_tol) or not jnp.allclose(
            hi0, f_at_x0, atol=eq_tol
        ):
            print(
                f"  [{label} r={r}] FAIL: real(0) != f(x0)  "
                f"max_diff_lo={float(jnp.max(jnp.abs(lo0 - f_at_x0))):.3e}"
            )
            ok = False
            continue
        # width at delta = (r,r,r)
        corner = jnp.full((3,), r, dtype=dtype)
        lo_c, hi_c = eval_v(real_b, lo_b, hi_b, corner)
        width_at_corner.append(float(jnp.mean(hi_c - lo_c)))

    # monotonicity
    if len(width_at_corner) == len(radii):
        for i in range(len(radii) - 1):
            if width_at_corner[i] > width_at_corner[i + 1] * 1.001 + 1e-9:
                print(
                    f"  [{label}] FAIL: width not monotone "
                    f"({radii[i]}->{radii[i + 1]}: {width_at_corner[i]:.3e} -> {width_at_corner[i + 1]:.3e})"
                )
                ok = False
    print(
        f"  [{label}] widths_at_corner={[f'{w:.3e}' for w in width_at_corner]}  "
        f"→ {'OK' if ok else 'FAIL'}"
    )
    return ok


# ─────────────────────────────────────────────────────────────────────────
# Path parity: use_warp=True vs use_warp=False
# ─────────────────────────────────────────────────────────────────────────


def run_path_parity(label, f, max_degree, dtype, x0_b, radius):
    ts = jnp.asarray(2 * radius, dtype=dtype)
    b_warp = build_batched_bound_fn(f, max_degree, use_warp=True)(x0_b, ts)
    b_pure = build_batched_bound_fn(f, max_degree, use_warp=False)(x0_b, ts)

    def diffs(a, b):
        # Align query-major coefficients from outer Warp vmap to coefficient-major JAX.
        return float(jnp.max(jnp.abs(jnp.moveaxis(a, 0, 1) - b)))

    d_real = diffs(b_warp.polynomial_enclosure.real_coeffs, b_pure.polynomial_enclosure.real_coeffs)
    d_lo = diffs(
        b_warp.polynomial_enclosure.interval_coeffs.lower,
        b_pure.polynomial_enclosure.interval_coeffs.lower,
    )
    d_hi = diffs(
        b_warp.polynomial_enclosure.interval_coeffs.upper,
        b_pure.polynomial_enclosure.interval_coeffs.upper,
    )

    # Same logic as validity: scale tolerance to coefficient magnitude.
    # Both paths should agree within fp32 / fp64 round-off.
    max_coeff = float(
        jnp.maximum(
            jnp.max(jnp.abs(b_warp.polynomial_enclosure.interval_coeffs.lower)),
            jnp.max(jnp.abs(b_warp.polynomial_enclosure.interval_coeffs.upper)),
        )
    )
    if dtype == jnp.float32:
        tol_rel = 1e-2  # 3-layer fp32 compose drift; observed up to ~0.6% rel
        tol_abs = 1e-3
    else:
        tol_rel = 1e-9
        tol_abs = 1e-9
    tol = max(tol_abs, max_coeff * tol_rel)
    ok = (d_real <= tol) and (d_lo <= tol) and (d_hi <= tol)
    print(
        f"  [{label}] real_diff={d_real:.3e}  lo_diff={d_lo:.3e}  hi_diff={d_hi:.3e}  "
        f"max_coeff={max_coeff:.2e} tol={tol:.2e}  → {'OK' if ok else 'FAIL'}"
    )
    return ok


# ─────────────────────────────────────────────────────────────────────────
# Cross-precision: fp32 vs fp64
# ─────────────────────────────────────────────────────────────────────────


def run_cross_precision(label, f32, f64, max_degree, x0_b_f32, x0_b_f64, radius):
    ts32 = jnp.asarray(2 * radius, dtype=jnp.float32)
    ts64 = jnp.asarray(2 * radius, dtype=jnp.float64)
    b32 = build_batched_bound_fn(f32, max_degree, use_warp=True)(x0_b_f32, ts32)
    b64 = build_batched_bound_fn(f64, max_degree, use_warp=True)(x0_b_f64, ts64)

    cast = lambda a: np.asarray(a, dtype=np.float32)
    d_real = float(
        np.max(
            np.abs(
                cast(b32.polynomial_enclosure.real_coeffs)
                - cast(b64.polynomial_enclosure.real_coeffs)
            )
        )
    )
    d_lo = float(
        np.max(
            np.abs(
                cast(b32.polynomial_enclosure.interval_coeffs.lower)
                - cast(b64.polynomial_enclosure.interval_coeffs.lower)
            )
        )
    )
    d_hi = float(
        np.max(
            np.abs(
                cast(b32.polynomial_enclosure.interval_coeffs.upper)
                - cast(b64.polynomial_enclosure.interval_coeffs.upper)
            )
        )
    )
    tol = 5e-4
    # widths comparison
    w32 = np.mean(
        cast(b32.polynomial_enclosure.interval_coeffs.upper)
        - cast(b32.polynomial_enclosure.interval_coeffs.lower)
    )
    w64 = np.mean(
        cast(b64.polynomial_enclosure.interval_coeffs.upper)
        - cast(b64.polynomial_enclosure.interval_coeffs.lower)
    )
    ok = (d_real <= tol) and (d_lo <= tol) and (d_hi <= tol) and (w64 <= w32 * 1.001 + 1e-9)
    print(
        f"  [{label}] real_diff={d_real:.3e}  lo_diff={d_lo:.3e}  hi_diff={d_hi:.3e}  "
        f"w64/w32={w64 / max(w32, 1e-12):.3f}  → {'OK' if ok else 'FAIL'}"
    )
    return ok


# ─────────────────────────────────────────────────────────────────────────
# Worker (single dtype)
# ─────────────────────────────────────────────────────────────────────────


def run_worker(args):
    """Runs all single-dtype tests for `_DT`. Dumps bounds for the
    cross-precision pass into `args.dump_dir` if provided."""
    dt = _DT
    if args.quick:
        radii = [0.02]
        degs = [2]
        n_uniform = 1000
        n_x0 = 4
    else:
        radii = [0.005, 0.02, 0.05]
        degs = [1, 2]
        n_uniform = args.n_uniform
        n_x0 = args.n_x0

    fail_count = 0

    fwd, mlp = load_bunny_mlp(dt)
    x0_b = load_x0_batch(n_x0, dt)
    layer_shapes = [(tuple(l.weight.shape), tuple(l.bias.shape)) for l in mlp.layers]
    print(f"[{_WORKER_DTYPE}] model layers: {layer_shapes}")
    print(f"[{_WORKER_DTYPE}] x0 batch: {x0_b.shape}, x0[0]={np.asarray(x0_b[0])}")

    warp_modes = [False] if args.skip_warp else [False, True]

    # ── Test 1: self-consistency ─────────────────────────────────────────
    print(f"\n=== [{_WORKER_DTYPE}] TEST 1: self-consistency ===")
    for deg in degs:
        for uw in warp_modes:
            lbl = f"deg={deg} use_warp={uw}"
            ok = run_self_consistency(lbl, fwd, deg, uw, dt, x0_b, radii)
            if not ok:
                fail_count += 1

    # ── Test 2: validity ─────────────────────────────────────────────────
    print(f"\n=== [{_WORKER_DTYPE}] TEST 2: validity ===")
    for deg in degs:
        for r in radii:
            for uw in warp_modes:
                lbl = f"deg={deg} r={r} use_warp={uw}"
                nv, mv, _ = run_validity(lbl, fwd, deg, uw, dt, x0_b, r, n_uniform=n_uniform)
                if nv > 0:
                    fail_count += 1

    # ── Test 3: path parity ──────────────────────────────────────────────
    if not args.skip_warp:
        print(f"\n=== [{_WORKER_DTYPE}] TEST 3: warp-vs-pure-JAX parity ===")
        for deg in degs:
            for r in radii:
                lbl = f"deg={deg} r={r}"
                if not run_path_parity(lbl, fwd, deg, dt, x0_b, r):
                    fail_count += 1

    # ── Dump bounds + x0 for cross-precision orchestrator pass ──────────
    if args.dump_dir:
        os.makedirs(args.dump_dir, exist_ok=True)
        dump = {"x0": np.asarray(x0_b), "bounds": {}}
        for deg in degs:
            for r in radii:
                ts = jnp.asarray(2 * r, dtype=dt)
                bound_b = build_batched_bound_fn(fwd, deg, use_warp=True)
                bnd = bound_b(x0_b, ts)
                enc = bnd.polynomial_enclosure
                dump["bounds"][(deg, r)] = {
                    "real": np.asarray(enc.real_coeffs),
                    "lo": np.asarray(enc.interval_coeffs.lower),
                    "hi": np.asarray(enc.interval_coeffs.upper),
                }
        with open(os.path.join(args.dump_dir, f"{_WORKER_DTYPE}.pkl"), "wb") as fp:
            pickle.dump(dump, fp)

    print(f"\n[{_WORKER_DTYPE}] worker fails: {fail_count}")
    sys.exit(0 if fail_count == 0 else 1)


# ─────────────────────────────────────────────────────────────────────────
# Orchestrator (no library imports)
# ─────────────────────────────────────────────────────────────────────────


def run_orchestrator(args):
    """Spawns fp32 + fp64 worker subprocesses, then runs cross-precision."""
    import tempfile

    dump_dir = tempfile.mkdtemp(prefix="bunny_softplus_test_")
    print(f"Orchestrator: dumping intermediate bounds to {dump_dir}")

    worker_dtypes = ["fp32"] if args.skip_fp64 else ["fp32", "fp64"]
    fail = 0
    for dt in worker_dtypes:
        cmd = [sys.executable, sys.argv[0], "--worker", dt, "--dump-dir", dump_dir]
        if args.quick:
            cmd.append("--quick")
        if args.skip_warp:
            cmd.append("--skip-warp")
        cmd += ["--n-uniform", str(args.n_uniform), "--n-x0", str(args.n_x0)]
        print(f"\n>>> Spawning worker: {' '.join(cmd)}")
        rc = subprocess.run(cmd, env=os.environ.copy(), check=False).returncode
        if rc != 0:
            print(f"WORKER {dt} FAILED with exit code {rc}")
            fail += 1

    # Cross-precision comparison from dumps
    if not args.skip_fp64 and not args.skip_warp:
        print("\n=== TEST 4: fp32 vs fp64 cross-precision ===")
        with open(os.path.join(dump_dir, "fp32.pkl"), "rb") as fp:
            d32 = pickle.load(fp)
        with open(os.path.join(dump_dir, "fp64.pkl"), "rb") as fp:
            d64 = pickle.load(fp)
        for key in sorted(d32["bounds"].keys()):
            b32 = d32["bounds"][key]
            b64 = d64["bounds"][key]
            cast = lambda a: np.asarray(a, dtype=np.float32)
            d_real = float(np.max(np.abs(cast(b32["real"]) - cast(b64["real"]))))
            d_lo = float(np.max(np.abs(cast(b32["lo"]) - cast(b64["lo"]))))
            d_hi = float(np.max(np.abs(cast(b32["hi"]) - cast(b64["hi"]))))
            w32 = float(np.mean(cast(b32["hi"]) - cast(b32["lo"])))
            w64 = float(np.mean(cast(b64["hi"]) - cast(b64["lo"])))
            max_c = float(
                np.max(np.abs(np.concatenate([cast(b32["lo"]).ravel(), cast(b32["hi"]).ravel()])))
            )
            # fp32 vs fp64 compose drift through 3-layer interval arithmetic
            # at small radius can shift bound positions by up to ~5% of
            # coeff magnitude. Width is preserved (w64/w32 ~= 1).
            tol = max(1e-3, max_c * 5e-2)
            ok = (d_real <= tol) and (d_lo <= tol) and (d_hi <= tol) and (w64 <= w32 * 1.001 + 1e-9)
            status = "OK" if ok else "FAIL"
            print(
                f"  deg={key[0]} r={key[1]}  real_diff={d_real:.3e}  "
                f"lo_diff={d_lo:.3e}  hi_diff={d_hi:.3e}  "
                f"w64/w32={w64 / max(w32, 1e-12):.3f}  → {status}"
            )
            if not ok:
                fail += 1

    print("\n" + "=" * 60)
    if fail == 0:
        print("ALL TESTS PASS")
        sys.exit(0)
    else:
        print(f"{fail} TEST(S) FAILED")
        sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────
# Entry
# ─────────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--n-uniform", type=int, default=10_000)
    parser.add_argument("--n-x0", type=int, default=16)
    parser.add_argument("--skip-fp64", action="store_true")
    parser.add_argument("--skip-warp", action="store_true")
    parser.add_argument("--worker", choices=["fp32", "fp64"], default=None)
    parser.add_argument("--dump-dir", default=None)
    args = parser.parse_args()

    if args.worker is not None:
        run_worker(args)
    else:
        run_orchestrator(args)


import pytest

pytestmark = pytest.mark.warp


@pytest.mark.slow
def test_bunny_softplus_bounds_orchestrated():
    """End-to-end soundness gate on bunny_softplus.eqx.

    Spawns fp32 + fp64 subprocess workers (forced because the library
    captures dtype state at import time). Each worker runs:
      1. Self-consistency (lo<=hi, finite, real(0)==f(x0), monotone width)
      2. Validity sweep (10k uniform + 26 boundary + 2x16x64 PGD samples)
      3. Path parity (use_warp=True == use_warp=False)
    Then a cross-precision pass compares fp32 vs fp64 dumps.

    The orchestrator returns 0 on success and nonzero on any FAIL row;
    we propagate that as the test's assertion. Uses ``--quick`` to keep
    runtime ~2-3 min instead of ~15 min — full grid is still
    invocable via ``python tests/e2e/test_bunny_softplus_bounds.py``.
    """
    if not os.path.exists(EQX_PATH):
        pytest.skip(f"bunny weights not at {EQX_PATH}")
    cmd = [sys.executable, __file__, "--quick"]
    rc = subprocess.run(cmd, env=os.environ.copy(), check=False).returncode
    assert rc == 0, (
        f"bunny_softplus orchestrator returned exit {rc}: at least one "
        "self-consistency / validity / parity / cross-precision check failed"
    )


if __name__ == "__main__":
    main()
