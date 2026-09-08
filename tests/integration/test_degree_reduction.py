"""Integration tests for ``warp_kernels.degree_reduction.kernel_degree_reduction``.

This is the pytest-collected replacement for two scattered diagnostics:

  * ``src/jnp_bounds/warp_kernels/degree_reduction/test_minimal_reduction.py``
    — 1D handcrafted case (p(z) = z^2 over [-1,1] and [0,2]).
  * ``src/jnp_bounds/warp_kernels/degree_reduction/test_degree_reduction_benchmark.py``
    — multi-dim correctness + throughput benchmark; only the
    correctness (cross-check vs ``ipoly.enclose_in_trust_region``) is
    migrated; the throughput portion stays in the diagnostic file.

Coverage:

  * Pattern E-style equivalence: warp output == JAX
    ``ipoly.enclose_in_trust_region`` on the same input, within
    fp32/fp64 ulp.
  * Pattern C: soundness bracket — for sampled trust-region points,
    ``lower(x) ≤ p(x) ≤ upper(x)`` evaluated at the *original* polynomial.

The kernel does not expose a ``compute_dtype`` parameter (storage =
compute), so Pattern D is N/A.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

# Enable x64 BEFORE any jax/jnp_bounds compute paths run, so fp64
# polynomial coefficients survive end-to-end without silent truncation
# to fp32 (the warp kernel itself accepts fp64; truncation upstream
# would mask numerical-equivalence failures).
jax.config.update("jax_enable_x64", True)

import warp as wp

from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.types import Interval, MixedIntervalPolynomial
from jnp_bounds.utils.dim_degree_coefficients import (
    dim_degree_to_coeff_len_cache,
    dim_degree_to_exponents_cache,
)
from jnp_bounds.warp_kernels.degree_reduction.degree_reduction import (
    kernel_degree_reduction,
)
from tests._helpers import assert_brackets, assert_close

# Single warp init at import; safe to call repeatedly.
wp.init()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_random_poly(dim, orig_degree, batch, dtype, seed):
    """Build a fully-interval ``MixedIntervalPolynomial`` of degree
    ``orig_degree``. ``num_real = 0`` so the warp kernel handles every
    coefficient; this exercises the reduction logic end-to-end without
    a real/interval split skewing the comparison."""
    num_total = dim_degree_to_coeff_len_cache[(dim, orig_degree)]
    rng = np.random.default_rng(seed=seed)
    intv_mid = (rng.normal(size=(num_total, batch)) * 0.1).astype(dtype)
    intv_hw = (rng.uniform(size=(num_total, batch)) * 0.05).astype(dtype)
    il = jnp.asarray(intv_mid - intv_hw, dtype=dtype)
    iu = jnp.asarray(intv_mid + intv_hw, dtype=dtype)
    poly = MixedIntervalPolynomial.create(
        real_coeffs=jnp.empty((0, batch), dtype=dtype),
        interval_coeffs=Interval(il, iu),
        dim=dim,
    )
    return poly


def _make_trust_region(dim, dtype, seed):
    """Random trust region of half-width 0.2 centred around the origin."""
    rng = np.random.default_rng(seed=seed)
    mid = rng.normal(size=(dim,)) * 0.5
    hw = 0.2
    return Interval(
        lower=jnp.asarray(mid - hw, dtype=dtype),
        upper=jnp.asarray(mid + hw, dtype=dtype),
    )


def _sample_box(tr, n, rng):
    """Uniform sample inside a trust-region box. Returns (n, dim) ndarray."""
    lo = np.asarray(tr.lower)
    hi = np.asarray(tr.upper)
    return rng.uniform(lo, hi, size=(n, lo.shape[0]))


def _eval_interval_poly_at(poly, x, dim, orig_degree):
    """Evaluate the *original* poly's interval bounds at points x, shape
    (n, dim). Returns (lower(x), upper(x)) with shape (n, batch).

    For each monomial m = prod(x_d**e_d):
      - if m >= 0: contributes [il*m, iu*m]
      - if m <  0: contributes [iu*m, il*m]   (sign flip)

    Only interval coefficients (the polynomial is built with
    ``num_real_coeffs == 0`` by ``_make_random_poly``).
    """
    exps = np.asarray(dim_degree_to_exponents_cache.np[(dim, orig_degree)][0])
    il = np.asarray(poly.interval_coeffs.lower)  # (num_total, batch)
    iu = np.asarray(poly.interval_coeffs.upper)
    monos = np.prod(x[:, None, :] ** exps[None, :, :], axis=2)  # (n, num_total)
    # Broadcast monos to (n, num_total, 1); il/iu to (1, num_total, batch).
    monos_ncb = monos[:, :, None]
    pos = monos_ncb >= 0
    il_ncb = il[None, :, :]
    iu_ncb = iu[None, :, :]
    # contribution to lower: m * il if m>=0 else m * iu (sign flip).
    contrib_lo = np.where(pos, monos_ncb * il_ncb, monos_ncb * iu_ncb)
    contrib_hi = np.where(pos, monos_ncb * iu_ncb, monos_ncb * il_ncb)
    lower = contrib_lo.sum(axis=1)  # (n, batch)
    upper = contrib_hi.sum(axis=1)
    return lower, upper


# ---------------------------------------------------------------------------
# Equivalence: warp output matches ipoly.enclose_in_trust_region
# ---------------------------------------------------------------------------

pytestmark = pytest.mark.warp


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize(
    "dtype,n_ulp",
    [
        # ulp budget matches the kernel's accumulation depth: per target
        # slot the kernel sums up to ~num_total_orig terms (15 for dim=2
        # deg=4, 35 for dim=3 deg=4); each term is an interval-times-
        # interval-monomial mul (4-corner), then accumulated as l/u sums.
        # Worst-case ulp per output slot ≈ 4 * num_terms ≈ 60–140.  We pick
        # 128 to stay safely above worst-case dim=3 reduction noise on fp32
        # while still flagging gross divergence; fp64 is identical because
        # ``assert_close`` scales ulp by dtype eps.
        (jnp.float32, 128),
        (jnp.float64, 128),
    ],
)
def test_warp_degree_reduction_matches_jax(dim, dtype, n_ulp):
    """Warp degree-reduction must produce the same interval bounds as
    the JAX reference (``ipoly.enclose_in_trust_region``) up to ulp
    accumulation.
    """
    orig_degree, target_degree = 4, 2
    batch = 64
    poly = _make_random_poly(dim, orig_degree, batch, dtype, seed=20240509)
    tr = _make_trust_region(dim, dtype, seed=11)

    # JAX reference.
    jax_fn = jax.jit(lambda p, t: ipoly.enclose_in_trust_region(p, t, max_degree=target_degree))
    res_jax = jax_fn(poly, tr)
    res_jax.interval_coeffs.lower.block_until_ready()

    # Warp. num_real_orig = num_real_target = 0 (poly is all-interval).
    num_total_target = dim_degree_to_coeff_len_cache[(dim, target_degree)]
    warp_ffi = kernel_degree_reduction(
        (batch,),
        dtype,
        dim,
        orig_degree=orig_degree,
        target_degree=target_degree,
        num_real_orig=0,
        num_real_target=0,
    )

    target_l_init = jnp.zeros((num_total_target, batch), dtype=dtype)
    target_u_init = jnp.zeros((num_total_target, batch), dtype=dtype)
    il_w, iu_w = warp_ffi(
        tr.lower,
        tr.upper,
        poly.interval_coeffs.lower,
        poly.interval_coeffs.upper,
        target_l_init,
        target_u_init,
    )
    il_w.block_until_ready()

    assert_close(
        np.asarray(il_w),
        np.asarray(res_jax.interval_coeffs.lower),
        n_ulp=n_ulp,
        msg=f"warp lower != jax lower (dim={dim}, dtype={dtype}): ",
    )
    assert_close(
        np.asarray(iu_w),
        np.asarray(res_jax.interval_coeffs.upper),
        n_ulp=n_ulp,
        msg=f"warp upper != jax upper (dim={dim}, dtype={dtype}): ",
    )


# ---------------------------------------------------------------------------
# Pattern C: soundness bracket on sampled trust-region points
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_warp_degree_reduction_brackets_truth_on_sampled_points(dim, dtype):
    """For each sample x in the trust region, the *target* (reduced)
    polynomial's interval evaluation must enclose the *original*
    polynomial's interval evaluation at x. Sampled bracket check: every
    truth value in [orig_lower(x), orig_upper(x)] (range over the input
    interval coefficients) must lie in the reduced poly's
    [target_lower(x), target_upper(x)].

    A sound enclosure must hold for **any** realization in
    [orig_lo, orig_hi] — not just the midpoint. We sample several
    realizations per x: the two endpoints, the midpoint, and a
    stochastic uniform mix. fp32 storage is exercised alongside fp64
    since drift surfaces in the production fp32 regime.
    """
    orig_degree, target_degree = 4, 2
    batch = 16
    poly = _make_random_poly(dim, orig_degree, batch, dtype, seed=314)
    tr = _make_trust_region(dim, dtype, seed=271)

    num_total_target = dim_degree_to_coeff_len_cache[(dim, target_degree)]
    warp_ffi = kernel_degree_reduction(
        (batch,),
        dtype,
        dim,
        orig_degree=orig_degree,
        target_degree=target_degree,
        num_real_orig=0,
        num_real_target=0,
    )

    target_l_init = jnp.zeros((num_total_target, batch), dtype=dtype)
    target_u_init = jnp.zeros((num_total_target, batch), dtype=dtype)
    il_w, iu_w = warp_ffi(
        tr.lower,
        tr.upper,
        poly.interval_coeffs.lower,
        poly.interval_coeffs.upper,
        target_l_init,
        target_u_init,
    )
    il_w.block_until_ready()

    rng = np.random.default_rng(seed=12345)
    n_samples = 256
    xs = _sample_box(tr, n_samples, rng)  # (n, dim)

    # Lower / upper of the original poly at each sample (n, batch).
    orig_lo, orig_hi = _eval_interval_poly_at(poly, xs, dim, orig_degree)

    # Lower / upper of the *reduced* poly at each sample. Build a
    # MixedIntervalPolynomial on the warp result and reuse the helper.
    reduced = MixedIntervalPolynomial.create(
        real_coeffs=jnp.empty((0, batch), dtype=dtype),
        interval_coeffs=Interval(il_w, iu_w),
        dim=dim,
    )
    red_lo, red_hi = _eval_interval_poly_at(reduced, xs, dim, target_degree)

    # ulp slop on the reduced bracket scales with reduction depth and
    # storage precision. fp32 needs more headroom than fp64 because the
    # original-poly evaluation itself accumulates fp32 rounding through
    # ~num_total_orig (~15-35) terms; the reduced bracket must still
    # enclose despite both sides sharing the same noise floor.
    n_ulp = 64 if dtype == jnp.float32 else 8

    # Sample several truth realizations per x: endpoints, midpoint, and a
    # stochastic uniform mix. A sound bracket must enclose *every* one.
    u_mix = rng.uniform(size=orig_lo.shape).astype(np.asarray(orig_lo).dtype)
    truth_realizations = {
        "lo": orig_lo,
        "mid": 0.5 * (orig_lo + orig_hi),
        "hi": orig_hi,
        "stochastic": orig_lo + u_mix * (orig_hi - orig_lo),
    }
    for name, truth in truth_realizations.items():
        assert_brackets(
            Interval(lower=red_lo, upper=red_hi),
            truth,
            n_ulp=n_ulp,
            msg=(f"reduced bracket fails to enclose orig.{name} (dim={dim}, dtype={dtype}): "),
        )


# ---------------------------------------------------------------------------
# 1D handcrafted case from test_minimal_reduction.py — pinned to the
# JAX reference so any future divergence is loud.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tr_lo,tr_hi,expected_low,expected_hi",
    [
        # p(z) = z^2 reduced over [-1, 1]: coeff_1 picks up [-1, 1].
        (-1.0, 1.0, -1.0, 1.0),
        # p(z) = z^2 reduced over [0, 2]: coeff_1 picks up [0, 2].
        (0.0, 2.0, 0.0, 2.0),
    ],
)
def test_warp_degree_reduction_1d_z_squared(tr_lo, tr_hi, expected_low, expected_hi):
    """Migrated from the legacy ``test_minimal_reduction.py``: the 1D
    p(z) = z^2 case has hand-checkable target output. Reducing degree
    2 → 1 over the trust region adds the remainder ``c_2 * z^(2-1)``
    for z ∈ TR, evaluated as an interval, into coefficient slot 1.
    """
    dim, batch = 1, 1
    dtype = jnp.float64
    orig_degree, target_degree = 2, 1

    # Interval coefficients: [0, 0, 1] — i.e. p(z) = z^2.
    il = jnp.array([[0.0], [0.0], [1.0]], dtype=dtype)
    iu = jnp.array([[0.0], [0.0], [1.0]], dtype=dtype)
    tr = Interval(jnp.array([tr_lo], dtype=dtype), jnp.array([tr_hi], dtype=dtype))

    warp_ffi = kernel_degree_reduction(
        (batch,),
        dtype,
        dim,
        orig_degree=orig_degree,
        target_degree=target_degree,
        num_real_orig=0,
        num_real_target=0,
    )
    target_l_init = jnp.zeros((2, batch), dtype=dtype)
    target_u_init = jnp.zeros((2, batch), dtype=dtype)
    il_w, iu_w = warp_ffi(tr.lower, tr.upper, il, iu, target_l_init, target_u_init)
    il_w.block_until_ready()

    # Coeff 0 must remain [0, 0]; coeff 1 picks up [tr_lo, tr_hi].
    assert_close(
        np.asarray(il_w[0]),
        np.zeros((batch,)),
        n_ulp=1,
        dtype=np.float64,
        msg="coeff 0 lower must remain 0: ",
    )
    assert_close(
        np.asarray(iu_w[0]),
        np.zeros((batch,)),
        n_ulp=1,
        dtype=np.float64,
        msg="coeff 0 upper must remain 0: ",
    )
    assert_close(
        np.asarray(il_w[1]),
        np.array([expected_low], dtype=np.float64),
        n_ulp=4,
        msg="coeff 1 lower != expected: ",
    )
    assert_close(
        np.asarray(iu_w[1]),
        np.array([expected_hi], dtype=np.float64),
        n_ulp=4,
        msg="coeff 1 upper != expected: ",
    )
