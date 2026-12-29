# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest

from rl_engine.validation.common.wrapped_models import plain_name


@pytest.mark.parametrize(
    "wrapped, plain",
    [
        ("module._orig_mod.blocks.0._checkpoint_wrapped_module.w", "blocks.0.w"),
        ("_fsdp_wrapped_module.a._fsdp_wrapped_module.b", "a.b"),
        (
            "_fsdp_wrapped_module.base_model.model.x.lora_A.default.weight",
            "x.lora_A.default.weight",
        ),
        ("module.base_model.model.x.to_q.base_layer.weight", "x.to_q.weight"),
        ("blocks.0.module.w", "blocks.0.module.w"),  # the model's own child called "module"
        ("blocks.0.submodule.weight", "blocks.0.submodule.weight"),
        ("module", ""),
    ],
)
def test_plain_name(wrapped, plain):
    assert plain_name(wrapped) == plain
