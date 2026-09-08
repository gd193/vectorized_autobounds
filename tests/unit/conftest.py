"""Per-tier pytest configuration for tests/unit.

Some tests intentionally exercise paths that emit warnings in
production (e.g., `arbitrary_bilinear(assume_product=False)` on two
intervals → ConservativeBilinearWarning). Those tests verify the
conservative path's correctness; the warning would just spam pytest
output. Suppress at the tier level here.

GPU pinning lives in tests/conftest.py so every tier inherits it.
"""

import warnings


def pytest_configure(config):
    # Suppress the conservative-bilinear warning for unit tests that
    # exercise the path on purpose (test_arbitrary_bilinear, the matmul
    # tests that compare to it, etc.). Production callers will still
    # see the warning unless they explicitly silence it.
    from jnp_bounds.interval_arithmetic import ConservativeBilinearWarning

    warnings.filterwarnings(
        "ignore",
        category=ConservativeBilinearWarning,
    )
