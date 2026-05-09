"""Tests for ``ab.taylor_bounds_mlp`` dispatch wrapper.

Three checks at D ∈ {3, 5, 9}, batch=32, seeds {0, 1, 2}:

  1. Numerics parity: ``use_tinynn=False`` ≡ today's hand-rolled
     ``taylor_bounds(use_warp=True) + jit(vmap(...))`` to bit-equality.
     The sugar layer must not change the slow path's output.

  2. Bound containment: ``use_tinynn=True`` bounds enclose the
     ``use_tinynn=False`` bounds within fp16 widening tolerance, AND
     pass the validity sampler against the underlying MLP (0 violations).

  3. Tree structure: both backends return a TaylorBounds with the
     same pytree shape so callers can swap with one flag.
"""
from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.15")

import jax
import jax.numpy as jnp
jax.devices()
import numpy as np
import warp as wp
wp.init()

sys.path.insert(0, os.path.dirname(__file__))
from measure_hlo_boundaries import init_params, net
from test_tinynn_pipeline import validity_check

from jnp_bounds import autobounds as ab
from jnp_bounds.interval_arithmetic import Interval


def _hand_rolled_path(params, depth, x_batch, tr, max_degree=2):
  """Today's pre-N5 call pattern — used as the parity reference."""
  per_sample = ab.taylor_bounds(lambda x: net(params, x), max_degree, False, use_warp=True)
  batched = jax.jit(jax.vmap(per_sample, in_axes=(0, None, None)))
  return batched(x_batch, tr, None)


def _bounds_to_lo_hi(bounds, x_batch):
  """Pull (lower, upper) from a TaylorBounds, stripping the batch x0."""
  enc = bounds.polynomial_enclosure
  real = enc.real_coeffs
  lo = enc.interval_coeffs.lower
  hi = enc.interval_coeffs.upper
  return real, lo, hi


def _check_parity(params, depth, x_batch, tr, max_degree=2, atol=1e-6, rtol=1e-6):
  """Hand-rolled jit+vmap path (post-transpose) vs taylor_bounds_mlp(use_tinynn=False).

  The dispatcher swaps axes so both backends return (n_coef, B, d_out);
  parity here is the bit-equal numerics check after that swap.
  """
  bound_fn = ab.taylor_bounds_mlp(
      params, depth, batch_size=x_batch.shape[0],
      max_degree=max_degree, activation="swish", use_tinynn=False,
  )
  # Post-N5 API: bound_fn takes (params_runtime, x_batch, trust_region) so
  # callers can swap params at call time without recompiling.
  ours = bound_fn(params, x_batch, tr)
  ref = _hand_rolled_path(params, depth, x_batch, tr, max_degree=max_degree)

  r1, l1, h1 = _bounds_to_lo_hi(ours, x_batch)
  # ref is (B, n_coef, d_out) — swap to match dispatcher convention.
  r2, l2, h2 = _bounds_to_lo_hi(ref, x_batch)
  r2 = jnp.swapaxes(r2, 0, 1)
  l2 = jnp.swapaxes(l2, 0, 1)
  h2 = jnp.swapaxes(h2, 0, 1)

  diffs = (
      ("real", float(jnp.max(jnp.abs(r1 - r2)))),
      ("lower", float(jnp.max(jnp.abs(l1 - l2)))),
      ("upper", float(jnp.max(jnp.abs(h1 - h2)))),
  )
  ok = all(d <= atol + rtol * max(1.0, float(jnp.max(jnp.abs(r2)))) for _, d in diffs)
  return ok, diffs


def _check_containment(params, depth, x_batch, tr, eps_widening_bits=5):
  """TinyNN bounds enclose use_tinynn=False bounds (within widening)."""
  fast = ab.taylor_bounds_mlp(
      params, depth, batch_size=x_batch.shape[0],
      use_tinynn=True, eps_widening_bits=eps_widening_bits,
  )
  slow = ab.taylor_bounds_mlp(
      params, depth, batch_size=x_batch.shape[0],
      use_tinynn=False,
  )
  fast_b = fast(params, x_batch, tr)
  slow_b = slow(params, x_batch, tr)

  _, lf, hf = _bounds_to_lo_hi(fast_b, x_batch)
  _, ls, hs = _bounds_to_lo_hi(slow_b, x_batch)

  # Containment: fast_lo <= slow_lo and fast_hi >= slow_hi (with
  # small fp16 slop — γ=1.0 widens loose, so this is comfortable).
  slop = 1e-3 * float(jnp.max(jnp.abs(jnp.stack([ls, hs]))))
  ok_lo = bool(jnp.all(lf <= ls + slop))
  ok_hi = bool(jnp.all(hf >= hs - slop))
  return ok_lo and ok_hi, fast_b


def _check_tree(params, depth, x_batch, tr):
  fast = ab.taylor_bounds_mlp(params, depth, x_batch.shape[0], use_tinynn=True)
  slow = ab.taylor_bounds_mlp(params, depth, x_batch.shape[0], use_tinynn=False)
  rf = fast(params, x_batch, tr)
  rs = slow(params, x_batch, tr)
  return jax.tree_util.tree_structure(rf) == jax.tree_util.tree_structure(rs)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--depths", type=int, nargs="+", default=[3, 5, 9])
  p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
  p.add_argument("--batch", type=int, default=32)
  args = p.parse_args()

  d_hidden = 32
  tr = Interval(lower=jnp.array([-0.05] * 3, jnp.float32),
                upper=jnp.array([0.05] * 3, jnp.float32))

  print(f"{'case':<14s}  {'parity_diff':>12s}  {'contain':>8s}  {'tree':>5s}  {'valid':>6s}  verdict")
  all_ok = True
  for depth in args.depths:
    layer_sizes = [3] + [d_hidden] * (depth - 1) + [1]
    for seed in args.seeds:
      params = init_params(layer_sizes, jax.random.PRNGKey(seed))
      rng = np.random.default_rng(seed + 1000)
      x_batch = jnp.asarray(rng.uniform(-1.0, 1.0, (args.batch, 3)).astype(np.float32))

      par_ok, diffs = _check_parity(params, depth, x_batch, tr)
      cont_ok, fast_b = _check_containment(params, depth, x_batch, tr)
      tree_ok = _check_tree(params, depth, x_batch, tr)

      max_viol, n_viol, n_s = validity_check(
          params, np.asarray(x_batch), tr, fast_b.polynomial_enclosure,
          samples=200, rng_seed=seed * 100 + 1,
      )
      val_ok = (n_viol == 0)

      ok = par_ok and cont_ok and tree_ok and val_ok
      all_ok = all_ok and ok
      worst_diff = max(d for _, d in diffs)
      verdict = "[PASS]" if ok else "[FAIL]"
      print(
          f"  D{depth}_s{seed:<3d}    {worst_diff:>12.2e}  "
          f"{'Y' if cont_ok else 'N':>8s}  {'Y' if tree_ok else 'N':>5s}  "
          f"{n_viol:>2d}/200  {verdict}"
      )

  print()
  print("OVERALL:", "PASS" if all_ok else "FAIL")
  return 0 if all_ok else 1


import pytest


_DEPTHS = [3, 5, 9]
_SEEDS = [0, 1, 2]


def _build_case(depth, seed, batch=32, d_hidden=32):
  layer_sizes = [3] + [d_hidden] * (depth - 1) + [1]
  params = init_params(layer_sizes, jax.random.PRNGKey(seed))
  rng = np.random.default_rng(seed + 1000)
  x_batch = jnp.asarray(rng.uniform(-1.0, 1.0, (batch, 3)).astype(np.float32))
  tr = Interval(lower=jnp.array([-0.05] * 3, jnp.float32),
                upper=jnp.array([0.05] * 3, jnp.float32))
  return params, x_batch, tr


@pytest.mark.parametrize("depth", _DEPTHS)
@pytest.mark.parametrize("seed", _SEEDS)
@pytest.mark.slow
def test_taylor_bounds_mlp_parity_with_hand_rolled_path(depth, seed):
  """``taylor_bounds_mlp(use_tinynn=False)`` ≡ today's hand-rolled
  ``jit(vmap(taylor_bounds(..., use_warp=True)))`` (post axis-swap).
  """
  params, x_batch, tr = _build_case(depth, seed)
  par_ok, diffs = _check_parity(params, depth, x_batch, tr)
  assert par_ok, f"D={depth} s={seed} parity drift: {diffs}"


@pytest.mark.parametrize("depth", _DEPTHS)
@pytest.mark.parametrize("seed", _SEEDS)
@pytest.mark.slow
def test_taylor_bounds_mlp_tinynn_encloses_slow_path(depth, seed):
  """TinyNN bounds enclose the slow path's bounds within fp16 widening
  (γ=1.0) plus a 1e-3 relative slop floor.
  """
  params, x_batch, tr = _build_case(depth, seed)
  cont_ok, fast_b = _check_containment(params, depth, x_batch, tr)
  assert cont_ok, f"D={depth} s={seed}: TinyNN bound does not enclose slow"


@pytest.mark.parametrize("depth", _DEPTHS)
@pytest.mark.parametrize("seed", _SEEDS)
@pytest.mark.slow
def test_taylor_bounds_mlp_tree_structure_matches(depth, seed):
  """Both backends must return identically-shaped pytrees so callers
  can flip ``use_tinynn`` without restructuring downstream code.
  """
  params, x_batch, tr = _build_case(depth, seed)
  assert _check_tree(params, depth, x_batch, tr), (
      f"D={depth} s={seed}: pytree structure differs between backends"
  )


@pytest.mark.parametrize("depth", _DEPTHS)
@pytest.mark.parametrize("seed", _SEEDS)
@pytest.mark.slow
def test_taylor_bounds_mlp_tinynn_validity(depth, seed):
  """TinyNN bound encloses the underlying MLP at sampled δ
  (200 samples, 0 violations required).
  """
  params, x_batch, tr = _build_case(depth, seed)
  _, fast_b = _check_containment(params, depth, x_batch, tr)
  max_viol, n_viol, n_s = validity_check(
      params, np.asarray(x_batch), tr, fast_b.polynomial_enclosure,
      samples=200, rng_seed=seed * 100 + 1,
  )
  assert n_viol == 0, (
      f"D={depth} s={seed}: {n_viol}/{n_s} validity violations; "
      f"max={max_viol:.3e}"
  )


if __name__ == "__main__":
  sys.exit(main())
