# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Operator tests and the regression case that came with ``agent_qk_norm_split_rope_bi_triton``."""

from pathlib import Path

import pytest
import torch

from rl_engine.backends.shared.triton.rope import agent_qk_norm_split_rope_bi_triton as kernel
from rl_engine.validation.kernel_agent import cases

DEVICE = "cuda"
OPERATOR_TESTS, REGRESSION = cases.read(
    Path(__file__).with_name("agent_qk_norm_split_rope_bi_triton.json")
)
pytestmark = pytest.mark.skipif(
    DEVICE == "cuda" and not torch.cuda.is_available(), reason="needs an NVIDIA GPU"
)


@pytest.mark.parametrize("case", [*OPERATOR_TESTS, REGRESSION], ids=lambda case: case.name)
def test_case(case):
    assert cases.run(kernel, case, DEVICE) == []


def test_regression_case_fails_on_the_broken_kernel(tmp_path):
    broken = cases.broken_kernel(REGRESSION.broken_kernel, tmp_path, DEVICE)
    assert cases.run(broken, REGRESSION, DEVICE)
