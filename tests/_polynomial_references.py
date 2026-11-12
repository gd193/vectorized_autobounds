"""Dyadic polynomial fixtures and independent high-precision interval evaluation.

Callers choose the mpmath precision explicitly. The evaluator operates on the
supplied coefficient endpoints, independently of production polynomial math.
"""

import jax.numpy as jnp
import numpy as np
from mpmath import mp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.types import MixedIntervalPolynomial
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache

LOW, HIGH = -0.5, 0.25
OFFSETS = [LOW, -0.125, 0.0, 0.125, HIGH]


def layouts(dim, degree):
    """Every accepted operand layout: top intervals, affine, all fixed."""
    fixed = dim_degree_to_coeff_len_cache[dim, degree - 1]
    total = dim_degree_to_coeff_len_cache[dim, degree]
    return {"top": (fixed, total - fixed), "affine": (dim + 1, 0), "fixed": (total, 0)}


def operand(layout, dtype, representation, seed, shape=(1,), *, dim):
    """Dyadic coefficients, so operand ranges and fixed products are exact."""
    num_real, num_intv = layout
    k = np.arange(num_real + num_intv)[:, None] + np.arange(int(np.prod(shape)))[None] + seed
    real = ((3 * k[:num_real] % 7 - 3) / 16).astype(dtype)
    lower = (-(k[num_real:] % 3 + 1) / 32).astype(dtype)
    upper = ((k[num_real:] % 5) / 32).astype(dtype)
    return MixedIntervalPolynomial.create(
        jnp.asarray(real.reshape(num_real, *shape)),
        ia.from_endpoints(
            jnp.asarray(lower.reshape(num_intv, *shape)),
            jnp.asarray(upper.reshape(num_intv, *shape)),
            like=representation,
        ),
        dim=dim,
    )


def region(dim, dtype, representation):
    return ia.from_endpoints(
        jnp.full(dim, LOW, dtype=dtype), jnp.full(dim, HIGH, dtype=dtype), like=representation
    )


def exact_evaluate(real, lower, upper, exponents, offset):
    """Evaluate supplied fixed/interval endpoints at the caller's mpmath precision."""
    monomials = []
    for alpha in exponents:
        value = mp.mpf(1)
        for z, power in zip(offset, alpha, strict=True):
            value *= mp.mpf(z) ** int(power)
        monomials.append(value)
    fixed = len(real)
    base = sum(
        (mp.mpf(float(c)) * m for c, m in zip(real, monomials[:fixed], strict=True)), mp.mpf(0)
    )
    tail = list(zip(lower, upper, monomials[fixed:], strict=True))
    low = sum((mp.mpf(float(lo if m >= 0 else hi)) * m for lo, hi, m in tail), mp.mpf(0))
    high = sum((mp.mpf(float(hi if m >= 0 else lo)) * m for lo, hi, m in tail), mp.mpf(0))
    return base + low, base + high


def exact_range(poly, column, exponents, offset):
    """Extract one polynomial column and evaluate its endpoint coefficients."""
    columns = lambda x: np.asarray(x).reshape(x.shape[0], int(np.prod(x.shape[1:])))[:, column]
    return exact_evaluate(
        columns(poly.real_coeffs),
        *(columns(x) for x in ia.endpoints(poly.interval_coeffs)),
        exponents[: poly.num_coeffs],
        offset,
    )
