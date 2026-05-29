"""Chebyshev-interpolation bound on a Taylor remainder ratio.

Given a callable ``ratio_fn(x) -> r_k(x) = (f(x) - P_{k-1}(x)) / (x-x0)^k``
with the L'Hôpital limit handled at ``x = x0``, return the tightest known
``[pk_l, pk_u]`` over ``[arg_l, arg_u]`` by:

  1. Sampling at Chebyshev–Lobatto nodes
  2. Building the Cheb interpolant in monomial basis
  3. Finding global min/max via roots of the derivative
  4. Padding by a tail-safety multiple of |last Cheb coefficient|

This is a "steel-man Chebyshev": same Taylor-format output as
``elementwise_enclosures.py``, just a tighter remainder bound. The compose
engine doesn't need to change to consume it.

Vectorised over the (n,) batch axis of x0/arg_l/arg_u. Pure NumPy.
"""

import numpy as np


def _cheb_lobatto_nodes(n_nodes: int):
    """Return (n_nodes,) Chebyshev–Lobatto nodes in [-1, 1]."""
    return np.cos(np.pi * np.arange(n_nodes) / (n_nodes - 1))


def _dct_to_cheb_coeffs(samples: np.ndarray) -> np.ndarray:
    """Discrete Cheb transform: samples at CL nodes -> Cheb coefficients.

    Type-I DCT for samples on Cheb–Lobatto nodes. samples shape (..., n).
    Returns coefficients with same leading shape, length n.
    """
    n = samples.shape[-1]
    # Type-I DCT via pairwise sum: c_k = (2/(n-1)) * Σ_j w_j s_j cos(π j k / (n-1))
    # where w_j = 0.5 at endpoints and 1.0 elsewhere; for the result divide
    # endpoints (k=0, k=n-1) by 2 as well.
    j = np.arange(n)
    k = np.arange(n)
    cos_table = np.cos(np.pi * np.outer(j, k) / (n - 1))   # (n, n)

    w = np.ones(n)
    w[0] = w[-1] = 0.5
    weighted = samples * w                                 # (..., n)
    coeffs = (2.0 / (n - 1)) * weighted @ cos_table         # (..., n)
    coeffs[..., 0] *= 0.5
    coeffs[..., -1] *= 0.5
    return coeffs


# Pre-compute the polynomial coefficients of T_0..T_{n-1} as monomials in u.
# T_0 = 1, T_1 = u, T_{n+1} = 2 u T_n - T_{n-1}.
def _cheb_to_monomial_matrix(n_max: int) -> np.ndarray:
    """Returns matrix M of shape (n_max, n_max) such that
    T_k(u) = Σ_j M[k, j] u^j  (monomial basis), j = 0..n_max-1.
    """
    M = np.zeros((n_max, n_max))
    if n_max >= 1:
        M[0, 0] = 1.0
    if n_max >= 2:
        M[1, 1] = 1.0
    for k in range(1, n_max - 1):
        # T_{k+1} = 2 u T_k - T_{k-1}
        # 2 u * (Σ_j M[k, j] u^j) = Σ_j 2 M[k, j] u^{j+1}
        M[k + 1, 1:] += 2.0 * M[k, :-1]
        M[k + 1, :] -= M[k - 1, :]
    return M


def cheb_remainder_bound(
    ratio_fn,
    x0: np.ndarray,
    arg_l: np.ndarray,
    arg_u: np.ndarray,
    limit_at_x0: np.ndarray,
    n_nodes: int = 24,
    tail_safety: float = 2.0,
    eps_x0: float = 1e-7,
):
    """Compute (pk_l, pk_u) bounds on ratio_fn over [arg_l, arg_u] per row.

    Args:
      ratio_fn: callable, vectorised over x with same leading shape as x0.
        Receives x of shape (..., n_nodes); returns ratio of same shape.
        Must NOT be called at points within ``eps_x0`` of x0; the caller
        substitutes ``limit_at_x0`` there.
      x0, arg_l, arg_u: shape (n,) arrays. arg_l <= x0 <= arg_u required.
      limit_at_x0: shape (n,) array — the L'Hôpital limit r_k(x0).
      n_nodes: number of Cheb–Lobatto nodes. Default 24 → Cheb degree 23,
        roots-of-derivative is degree 22 polynomial. Plenty for smooth f.
      tail_safety: rigour pad multiplier on the last Cheb coefficient.
      eps_x0: skip-distance around x0 where ratio_fn is replaced by limit.

    Returns:
      (pk_l, pk_u): each (n,) array.
    """
    n_batch = x0.shape[0]

    # ---- 1. Sample at Cheb–Lobatto nodes mapped to [arg_l, arg_u] -----
    # cl_t in [-1, 1], shape (n_nodes,)
    cl_t = _cheb_lobatto_nodes(n_nodes)

    # x_samples shape (n_batch, n_nodes): per-row CL nodes in [arg_l, arg_u]
    half_w = 0.5 * (arg_u - arg_l)
    midpt  = 0.5 * (arg_u + arg_l)
    x_samples = midpt[:, None] + half_w[:, None] * cl_t[None, :]

    # Mask out points within eps_x0 of each row's x0 — substitute the limit
    near = np.abs(x_samples - x0[:, None]) < eps_x0     # (n_batch, n_nodes)
    x_safe = np.where(near, x0[:, None] + eps_x0, x_samples)
    samples = ratio_fn(x_safe)
    samples = np.where(near, limit_at_x0[:, None], samples)

    # ---- 2. DCT to Cheb coefficients in t in [-1, 1] -------------------
    coeffs_t = _dct_to_cheb_coeffs(samples)               # (n_batch, n_nodes)

    # ---- 3. Convert Cheb-in-t to monomial-in-t -------------------------
    M = _cheb_to_monomial_matrix(n_nodes)                 # (n_nodes, n_nodes)
    poly_t = coeffs_t @ M                                  # (n_batch, n_nodes)

    # ---- 4. Find global min/max of polynomial in t ∈ [-1, 1] -----------
    # Derivative coefficients: d/dt poly_t.
    deg = n_nodes - 1
    deriv_coeffs = poly_t[:, 1:] * np.arange(1, n_nodes)[None, :]   # (n_batch, n_nodes-1)

    pk_l = np.full(n_batch, np.inf)
    pk_u = np.full(n_batch, -np.inf)
    for i in range(n_batch):
        # Endpoints
        v_minus_one = float(np.polyval(poly_t[i, ::-1], -1.0))
        v_plus_one  = float(np.polyval(poly_t[i, ::-1],  1.0))
        candidates = [v_minus_one, v_plus_one]

        # Interior critical points: roots of derivative inside (-1, 1)
        # numpy.roots wants high-to-low order
        d_high_to_low = deriv_coeffs[i, ::-1]
        # Trim trailing zeros to avoid degenerate cases
        while d_high_to_low.size > 1 and abs(d_high_to_low[0]) < 1e-30:
            d_high_to_low = d_high_to_low[1:]
        if d_high_to_low.size >= 2:
            roots = np.roots(d_high_to_low)
            real_roots = roots[np.abs(roots.imag) < 1e-9].real
            in_range = real_roots[(real_roots > -1.0) & (real_roots < 1.0)]
            for r in in_range:
                candidates.append(float(np.polyval(poly_t[i, ::-1], r)))

        pk_l[i] = min(candidates)
        pk_u[i] = max(candidates)

    # ---- 5. Tail-safety pad from last Cheb coefficient -----------------
    tail = tail_safety * np.abs(coeffs_t[:, -1])
    pk_l = pk_l - tail
    pk_u = pk_u + tail

    return pk_l, pk_u
