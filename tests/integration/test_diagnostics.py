"""Small CPU checks for the research entry points."""

import jax
import numpy as np
import pytest

from diagnostics.trace_interval_growth import run_case


@pytest.mark.no_required_axes
def test_interval_growth_trace():
    with jax.default_device(jax.devices("cpu")[0]):
        records = run_case(depth=1, d_hidden=4, radius=0.125, degree=2, samples=1, d_in=2, seed=0)
    np.testing.assert_array_max_ulp(np.float32(records[0].w_in_total), np.float32(0.25), maxulp=1)
    assert [r.op for r in records] == ["gemm", "bias", "softplus", "gemm", "bias"]
    assert records[2].w_out_rem > 0
    assert np.isfinite(records[3].l1_pred)
