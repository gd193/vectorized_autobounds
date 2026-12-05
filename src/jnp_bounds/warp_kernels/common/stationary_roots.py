"""Register-local iteration for a bracket with positive then negative residual."""

import numpy as np
import warp as wp

from .scalar_enclosures import numpy_dtype
from .scalar_math import fused_multiply_add


def safeguarded_halley(dtype, state, jet):
    """Bind the residual and its first two derivatives to a bracket solver."""
    fma = fused_multiply_add(dtype)
    eps = float(np.finfo(numpy_dtype(dtype)).eps)
    nextafter = "nextafterf" if dtype == wp.float32 else "nextafter"

    @wp.func_native(f"return {nextafter}(magnitude, INFINITY) - magnitude;")
    def ulp(magnitude: dtype) -> dtype: ...

    @wp.func
    def solve(data: state, lo: dtype, hi: dtype):
        x = dtype(0.5) * lo + dtype(0.5) * hi
        for _iteration in range(8):
            f, df, ddf = jet(data, x)
            if f > dtype(0):
                lo = x
            elif f < dtype(0):
                hi = x
            if f == dtype(0):
                break
            norm = wp.max(wp.abs(f), wp.max(wp.abs(df), wp.abs(ddf)))
            f, df, ddf = f / norm, df / norm, ddf / norm
            den = fma(dtype(2) * df, df, -f * ddf)
            step = ((dtype(2) * f) * df) / den
            proposed = x - step
            if wp.abs(step) <= dtype(2) * ulp(wp.abs(x)):
                break
            if lo < proposed and proposed < hi and wp.isfinite(den):
                x = proposed
            else:
                x = dtype(0.5) * lo + dtype(0.5) * hi

        radius = dtype(wp.static(4 * eps)) * wp.abs(x)
        left, right = wp.max(lo, x - radius), wp.min(hi, x + radius)
        fl, _, _ = jet(data, left)
        fr, _, _ = jet(data, right)
        if fl > dtype(0):
            lo = left
        if fr < dtype(0):
            hi = right
        if not (fl > dtype(0) and fr < dtype(0)):
            # Halley need not contract both sides of the bracket. Refine the
            # surviving bracket when the local sign probes did not do so.
            # A large box can bracket a root many exponent bins from its
            # endpoints. Allow enough halvings to reach adjacent binary32
            # offsets even in that case, and stop early for ordinary boxes.
            max_bisections = wp.static(280 if dtype == wp.float32 else 2100)
            for _iteration in range(max_bisections):
                x = dtype(0.5) * lo + dtype(0.5) * hi
                if x <= lo or x >= hi:
                    break
                f, _, _ = jet(data, x)
                if f > dtype(0):
                    lo = x
                else:
                    hi = x
        return lo, hi

    return solve
