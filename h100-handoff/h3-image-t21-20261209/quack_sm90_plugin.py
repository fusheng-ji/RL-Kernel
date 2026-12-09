"""T21: run the quack same-bytes tests on this GPU (pytest -p quack_sm90_plugin).

The tests skip outside ``base_gemm.AUTO_CAPABILITIES`` (SM100 only). This plugin adds the visible
GPU's capability for one pytest run, so they run on SM90. The result is reported, not a gate: it
says whether SM90 could join the list. Run only the tests that force a backend themselves
(``-k "not TestBackendChoice"``): TestBackendChoice checks the list itself.
"""


def pytest_configure(config):
    import torch

    from rl_engine.backends.cuda.model_specific.minimax_h3 import base_gemm as bg

    cap = tuple(torch.cuda.get_device_capability(0))
    if cap not in bg.AUTO_CAPABILITIES:
        bg.AUTO_CAPABILITIES = (*bg.AUTO_CAPABILITIES, cap)
    print(f"quack_sm90_plugin: AUTO_CAPABILITIES={bg.AUTO_CAPABILITIES}")
