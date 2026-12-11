# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""vLLM general plugin for the #872 task 25 vLLM R3 handoff.

The handoff runs RL-Kernel from a checkout on ``PYTHONPATH`` and installs nothing, so RL-Kernel's
own ``vllm.general_plugins`` entry point may be missing (or point at another tree). This
directory carries a ``.dist-info`` with one entry point, ``t25_r3``; ``stage.sh`` puts it on
``PYTHONPATH`` and sets ``VLLM_PLUGINS=t25_r3``, so every vLLM process (API server, engine core,
workers) loads exactly this plugin.

With ``RL_KERNEL_VLLM_STRICT_MOE=1`` it installs the strict Qwen3-MoE layer
(``patch_qwen3_moe_strict``); otherwise it does nothing. Either way it appends one line per
event to ``$T25_R3_MARKS/vllm-<pid>.jsonl``: ``plugin`` when loaded, and ``bind`` after every
strict layer bind with the operator's ``bound_layers`` and ``capture_layers`` (layers whose
strict route reaches vLLM's routed-experts capturer).
"""

from __future__ import annotations

import json
import os
from typing import Any


def _mark(event: str, **fields: Any) -> None:
    marks = os.environ.get("T25_R3_MARKS")
    if not marks:
        return
    os.makedirs(marks, exist_ok=True)
    line = json.dumps({"event": event, "pid": os.getpid(), **fields}, default=str)
    with open(os.path.join(marks, f"vllm-{os.getpid()}.jsonl"), "a") as handle:
        handle.write(line + "\n")


def register() -> None:
    strict = os.environ.get("RL_KERNEL_VLLM_STRICT_MOE", "").strip() in {"1", "true", "True"}
    if not strict:
        _mark("plugin", strict=False)
        return
    from rl_engine.integrations.engines.rollout.vllm.moe import patch_qwen3_moe_strict

    operator = patch_qwen3_moe_strict()
    if getattr(operator, "_t25_counting", False):
        return
    bind = operator.bind

    def counting_bind(*args: Any, **kwargs: Any) -> None:
        bind(*args, **kwargs)
        _mark(
            "bind",
            bound_layers=operator.bound_layers,
            capture_layers=operator.capture_layers,
        )

    operator.bind = counting_bind  # type: ignore[method-assign]
    operator._t25_counting = True  # type: ignore[attr-defined]
    import rl_engine

    tree = os.environ.get("T25_RLK", "")
    _mark(
        "plugin", strict=True, rl_engine_from_rlk=bool(tree) and rl_engine.__file__.startswith(tree)
    )
