# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Recorded FP8 scales: a recompute equals its rollout bitwise, whatever batch each runs in.

The per-tensor recipe is the control. Its one scale depends on every row of the batch, so it needs
the record; the group recipe does not.
"""

from __future__ import annotations

import pytest
import torch
from torch import Tensor, nn

from rl_engine.contracts.trajectory import schema
from rl_engine.layers.quantized_linear import QuantizedLinear, set_source, swap_linears
from rl_engine.reference.gemm.fp8_dit_linear import BLOCK, Fp8DitLinearOp
from rl_engine.validation.trajectory import replay as rp
from rl_engine.validation.trajectory.quant_record import QuantScaleStore, pack_ue8m0, unpack_ue8m0
from tests.ops.gemm.fp8_dit_linear_cases import per_tensor_scales, randn

STEPS, TOKENS, WIDTH = 3, 6, 2 * BLOCK
PROFILE = rp.build_profile("fp8-dit-synthetic")


def _cuda_op() -> type | None:
    from rl_engine.backends.cuda.gemm import fp8_dit_linear as cuda
    from rl_engine.kernels.ops.cuda.matmul.deepgemm import DeepGemmUnavailable

    try:
        cuda.resolve_backend(torch.device("cuda", 0))
    except DeepGemmUnavailable:
        return None
    return cuda.Fp8DitLinear


CUDA_OP = _cuda_op()
devices = pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(CUDA_OP is None, reason="no DeepGEMM"))],
)


class PerTensor:
    """An FP8 op that picks one scale for the whole batch when it is not given any."""

    def __init__(self, op):
        self.op = op

    def __getattr__(self, name):
        return getattr(self.op, name)

    def quantize(self, x, scales=None):
        return self.op.quantize(x, per_tensor_scales(x) if scales is None else scales)


class Flow:
    """Two FP8 blocks and an Euler solver. The state is one sample; every step runs it inside a
    batch, with rows of ``filler`` as its neighbours."""

    streams: tuple[str, ...] = ("video",)
    boundaries: tuple[str, ...] = ("velocity", "latent")
    state_boundary = "latent"
    rng_kind = "none"

    def __init__(
        self, *, scheme="group", batch=1, sample=0, filler=0.0, source=None, seed=0, device="cpu"
    ):
        op_type = Fp8DitLinearOp if device == "cpu" else CUDA_OP

        def make(weight, bias):
            op = op_type.from_dense(weight, bias)
            return op if scheme == "group" else PerTensor(op)

        blocks = [nn.Linear(WIDTH, WIDTH, bias=False, dtype=torch.bfloat16) for _ in range(4)]
        self.model = nn.Sequential(*blocks).to(device).requires_grad_(False)
        for index, block in enumerate(self.model):
            block.weight.copy_(randn(WIDTH, WIDTH, seed=seed * 10 + index, device=device) / 16)
        swap_linears(self.model, lambda name, linear: QuantizedLinear(linear, make, name=name))
        self.batch, self.sample, self.filler, self.device = batch, sample, filler, device
        self.use(source)

    def use(self, source):
        self.source = source
        set_source(self.model, source)

    def describe_model(self):
        return {"family": "synthetic-fp8-flow", "width": WIDTH}

    def describe_solver(self):
        return {"name": "euler"}

    def sigma_grids(self):
        return {"video": [1 - i / STEPS for i in range(STEPS + 1)]}

    def initial_state(self):
        return {"video": randn(TOKENS, WIDTH, seed=99, device=self.device)}

    def initial_solver_state(self):
        return {}

    def draw(self, index):
        return {}

    def dispatch_witness(self):
        return {}

    def step(self, index, state, draws, solver_state):
        if self.source is not None:
            self.source.at_step(index).set_layout(batch=self.batch, sample=self.sample)
        current = state["video"].to(self.device)
        hidden = randn(self.batch * TOKENS, WIDTH, seed=index, device=self.device) * self.filler
        rows = slice(self.sample * TOKENS, (self.sample + 1) * TOKENS)
        hidden[rows] = current
        for layer in self.model:
            hidden = hidden + torch.tanh(layer(hidden))
        velocity = hidden[rows]
        latent = (current.float() - velocity.float() / STEPS).to(torch.bfloat16)
        return {"velocity": {"video": velocity}, "latent": {"video": latent}}, {}


def _rollout(**kwargs) -> tuple[QuantScaleStore, dict, dict[str, Tensor]]:
    store = QuantScaleStore()
    return store, *rp.capture(Flow(source=store, **kwargs), PROFILE, num_steps=STEPS)


def _recompute(rollout, source, mode="forced", **kwargs) -> dict:
    flow = Flow(source=source, **kwargs)
    return rp.replay(flow, rollout[1], rollout[2], mode=mode, profile=PROFILE)[0]


OTHER_BATCH = {"batch": 3, "sample": 2, "filler": 1000.0}


@devices
@pytest.mark.parametrize("scheme", ["group", "per_tensor"])
def test_the_recompute_in_another_batch_equals_the_recorded_rollout(scheme, device):
    kwargs = {"scheme": scheme, "device": device}
    rollout = _rollout(batch=2, sample=1, filler=1.0, **kwargs)
    assert len(rollout[0].scales) == STEPS * 4
    for mode in rp.MODES:
        store = rollout[0].replay()
        assert _recompute(rollout, store, mode, **OTHER_BATCH, **kwargs)["verdict"] == "pass"
        assert store.replays == STEPS * 4
    # without the record, only scales that look at one token match
    fresh = _recompute(rollout, None, **OTHER_BATCH, **kwargs)
    assert fresh["verdict"] == ("pass" if scheme == "group" else "fail")


def test_a_wrong_scale_shows_in_the_trajectory():
    """Scales are powers of two, so a wrong one shows only where it saturates or flushes."""

    rollout = _rollout()
    store = rollout[0].replay()
    store.scales["step0000.0"] *= 2.0**20
    report = _recompute(rollout, store)
    assert report["verdict"] == "fail" and report["first_divergence"]["step"] == 0


def test_a_call_that_the_rollout_did_not_record_is_refused():
    rollout = _rollout()
    store = rollout[0].replay()
    del store.scales["step0001.2"]
    with pytest.raises(ValueError, match="step0001.2: the rollout recorded no scales"):
        _recompute(rollout, store)


def test_a_replay_on_other_weights_is_refused():
    rollout = _rollout()
    with pytest.raises(ValueError, match="step0000.0: weight is not what"):
        _recompute(rollout, rollout[0].replay(), seed=1)


def test_a_weight_that_changes_during_the_replay_is_refused():
    rollout = _rollout()
    store = rollout[0].replay()
    flow = Flow(source=store)
    flow.step(0, flow.initial_state(), {}, {})
    with torch.no_grad():
        flow.model[3].weight.mul_(1.5)
    with pytest.raises(ValueError, match="step0001.3: weight"):
        flow.step(1, flow.initial_state(), {}, {})


def test_a_record_of_another_token_count_is_refused():
    rollout = _rollout()
    store = rollout[0].replay()
    store.scales = {key: value[:1] for key, value in store.scales.items()}
    with pytest.raises(ValueError, match="recorded scales are"):
        _recompute(rollout, store)


def test_one_name_records_once_per_step():
    store = QuantScaleStore().at_step(0)
    op = Fp8DitLinearOp.from_dense(randn(BLOCK, BLOCK, seed=0))
    store.quantize("twice", op, randn(4, BLOCK, seed=1))
    with pytest.raises(ValueError, match="recorded twice"):
        store.quantize("twice", op, randn(4, BLOCK, seed=1))


def test_the_layout_has_to_split_the_rows():
    store = QuantScaleStore().at_step(0).set_layout(batch=2, sample=1)
    op = Fp8DitLinearOp.from_dense(randn(BLOCK, BLOCK, seed=0))
    with pytest.raises(ValueError, match="equal samples"):
        store.quantize("odd", op, randn(5, BLOCK, seed=1))
    with pytest.raises(ValueError, match="outside batch"):
        store.set_layout(batch=2, sample=2)


def test_exponents_round_trip_and_other_values_are_refused():
    scales = torch.tensor([[2.0**-10, 1.0], [2.0**20, 2.0**-126]])
    packed = pack_ue8m0(scales)
    assert packed.dtype == torch.uint8 and torch.equal(unpack_ue8m0(packed), scales)
    with pytest.raises(ValueError):
        pack_ue8m0(torch.tensor([[0.3]]))
    with pytest.raises(ValueError):
        unpack_ue8m0(torch.zeros(1, 1, dtype=torch.uint8))


def test_the_sidecar_is_checked_against_the_sealed_artifact(tmp_path):
    pytest.importorskip("safetensors")
    rollout = _rollout(batch=2, sample=1, filler=1.0)
    store, artifact, _ = rollout
    path = tmp_path / "scales.safetensors"
    metadata = store.save(path)
    sealed = schema.seal_dict({**artifact, "metadata": {**artifact["metadata"], "quant": metadata}})
    schema.verify(sealed)
    loaded = QuantScaleStore.load(path, sealed["metadata"]["quant"])
    assert _recompute(rollout, loaded)["verdict"] == "pass"

    def edited(key, **change):
        modules = {**metadata["modules"], key: {**metadata["modules"][key], **change}}
        return {**metadata, "modules": modules}

    with pytest.raises(ValueError, match="index does not match"):
        QuantScaleStore.load(path, edited("step0000.0", weight="0"))
    other = QuantScaleStore()
    other.scales = {**store.scales, "step0000.0": store.scales["step0000.0"] * 2}
    other.modules = store.modules
    other.save(tmp_path / "damaged")
    with pytest.raises(ValueError, match="step0000.0: sidecar scales"):
        QuantScaleStore.load(tmp_path / "damaged", metadata)
    del other.scales["step0000.0"]
    other.save(tmp_path / "short")
    with pytest.raises(ValueError, match="do not name the same calls"):
        QuantScaleStore.load(tmp_path / "short", metadata)


def test_a_call_before_the_first_step_is_refused():
    """It would be stored as step 0, or replayed with the scales of step 0."""

    op, x = Fp8DitLinearOp.from_dense(randn(WIDTH, WIDTH, seed=0)), randn(2, WIDTH, seed=1)
    store = QuantScaleStore()
    with pytest.raises(RuntimeError, match="at_step"):
        store.quantize("a", op, x)
    store.at_step(0).quantize("a", op, x)
    with pytest.raises(RuntimeError, match="at_step"):
        store.replay().quantize("a", op, x)
