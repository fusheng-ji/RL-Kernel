# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The FP8 record/replay trajectory on the GPU kernels (N3), end to end.

Same four scenarios as the CPU suite, run through
:class:`~rl_engine.kernels.ops.cuda.matmul.fp8_dit_linear.Fp8DitLinear` instead of the
golden: a quantized rollout, then a recompute of the same sample in a different batch with
different neighbours, with and without the record.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch

from rl_engine.validation.trajectory import replay as rp
from rl_engine.validation.trajectory.quant_record import QuantScaleStore
from rl_engine.validation.trajectory.synthetic_quant import SyntheticQuantFlow

fp8_dit_linear = pytest.importorskip(
    "rl_engine.kernels.ops.cuda.matmul.fp8_dit_linear", reason="CUDA build not importable"
)


def _supported() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        fp8_dit_linear.resolve_backend(torch.device("cuda", 0))
        import rl_engine._C as ext
    except Exception:
        return False
    return hasattr(ext, "fp8_group_quant_replay_forward")


requires_cuda_op = pytest.mark.skipif(
    not _supported(), reason="no supported FP8 DiT linear on this GPU"
)

STEPS = 3
PROFILE = rp.build_profile("fp8-dit-synthetic-cuda", strict=True)


def _flow(store: QuantScaleStore, **kwargs: Any) -> SyntheticQuantFlow:
    return SyntheticQuantFlow(
        num_steps=STEPS,
        store=store,
        device="cuda",
        op_factory=fp8_dit_linear.Fp8DitLinear.from_dense,
        **kwargs,
    )


@requires_cuda_op
@pytest.mark.parametrize("scheme", ["group", "per_tensor"])
def test_the_recompute_of_a_recorded_rollout_matches(scheme: str) -> None:
    record = QuantScaleStore(mode="record")
    artifact, tensors = rp.capture(
        _flow(record, batch=2, sample=1, neighbours="random", scheme=scheme),
        PROFILE,
        num_steps=STEPS,
        label="rollout",
    )
    assert len(record.records) == STEPS * 4

    replay_store = QuantScaleStore(mode="replay")
    replay_store.scales = {key: value.clone() for key, value in record.scales.items()}
    report, _, _ = rp.replay(
        _flow(replay_store, batch=3, sample=2, neighbours="extreme", scheme=scheme),
        artifact,
        tensors,
        mode="forced",
        profile=PROFILE,
    )
    assert report["verdict"] == "pass", report["reasons"]
    assert replay_store.replays == STEPS * 4

    without = QuantScaleStore(mode="off")
    control, _, _ = rp.replay(
        _flow(without, batch=3, sample=2, neighbours="extreme", scheme=scheme),
        artifact,
        tensors,
        mode="forced",
        profile=PROFILE,
    )
    if scheme == "per_tensor":
        assert control["verdict"] == "fail"  # the batch moved every scale
    else:
        assert control["verdict"] == "pass"  # group scales are row-local
