"""pytest plugin for the H100 quack check only (not for a PR): lets
``tests/models/minimax_h3/test_h3_base_gemm.py`` run its GPU same-bytes tests on SM90.

The test skips unless the GPU is in ``base_gemm.AUTO_CAPABILITIES`` (SM100 only today). This adds
SM90 for the test session. Deselect ``test_settings``, which asserts that SM90 is not in the list:
``-k "not test_settings"``.
"""

from __future__ import annotations


def pytest_configure(config):
    from rl_engine.backends.cuda.model_specific.minimax_h3 import base_gemm as bg

    bg.AUTO_CAPABILITIES = tuple(sorted(set(bg.AUTO_CAPABILITIES) | {(9, 0)}))
