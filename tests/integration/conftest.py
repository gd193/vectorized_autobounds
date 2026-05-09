"""Per-tier pytest configuration for tests/integration.

Several integration tests share a tiny MLP factory + forward defined in
``diagnostics/measure_hlo_boundaries.py``. That file lives in
``diagnostics/`` (it's also used as a standalone HLO-counting tool), so
we add it to ``sys.path`` at collection time. The alternative — copying
``init_params``/``net``/``Params`` into a test helper — would
double-source the function and risk drift; importing from one place
keeps the integration tier and the diagnostics tool aligned.

Architecture-pinned tests (``test_matmul_tc_d64``, ``test_k_b_prime_*_d64``,
``test_neural_field_tc_full``, validity counterparts) carry their own
``pytestmark = pytest.mark.skipif(_arch != 86, ...)`` because the kernels
they exercise embed sm_86 mma.sync PTX directly. On other architectures
(e.g. sm_120 Blackwell) launches raise RuntimeError. Inline marks in
each file keep the skip reason close to the test that needs it; the
duplication is small (4 lines) and explicit beats a hidden plugin.

GPU pinning lives in tests/conftest.py so every tier inherits it.
"""
import os
import sys

_DIAG = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..", "diagnostics")
)
if _DIAG not in sys.path:
    sys.path.insert(0, _DIAG)
