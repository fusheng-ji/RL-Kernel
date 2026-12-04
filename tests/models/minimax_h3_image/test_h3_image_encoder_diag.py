# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The T14b text-encoder diagnostic hooks only read tensors and record what they saw."""

import torch

from rl_engine.validation.models import h3_image_encoder_diag as ed


class RowParallelLinear(torch.nn.Linear):
    pass


class Layer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.up = torch.nn.Linear(8, 16, bias=False)
        self.o_proj = RowParallelLinear(16, 8, bias=False)

    def forward(self, x):
        return x + self.o_proj(torch.relu(self.up(x)))


class Encoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(10, 8)
        self.layers = torch.nn.ModuleList([Layer(), Layer(), Layer()])
        self.norm = torch.nn.LayerNorm(8)

    def forward(self, ids):
        h = self.embed_tokens(ids)
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)

    def encode_ids(self, ids):
        """As vLLM-Omni's encoder: the pipeline calls this, never the module's ``__call__``."""
        return self.forward(ids)


class Pipeline:
    def __init__(self) -> None:
        torch.manual_seed(0)
        self.text_encoder = Encoder()


def test_digest_tracks_bytes_shape_and_dtype():
    a = torch.arange(6, dtype=torch.float32)
    assert ed.digest(a) == ed.digest(a.clone())
    assert ed.digest(a) != ed.digest(a.view(2, 3))
    assert ed.digest(a) != ed.digest(a.to(torch.float64))
    assert ed.digest((None, a)) == ed.digest(a)
    assert ed.digest("not a tensor") is None


def test_hooks_record_layers_first_layer_detail_and_partials_without_changing_outputs():
    pipe = Pipeline()
    ids = torch.tensor([[1, 2, 3]])
    before = pipe.text_encoder(ids)
    diag = ed.EncoderDiag(pipe, calls=1)
    after = pipe.text_encoder(ids)
    pipe.text_encoder(ids)  # past ``calls``: not recorded
    assert torch.equal(before, after)
    rep = diag.report()
    assert rep["layers"] == 3 and rep["first_layer"] == "layers.0" and rep["forwards"] == 2
    names = [r["module"] for r in rep["records"]]
    assert {"embed_tokens", "layers.0.up", "layers.0.o_proj", "layers.0", "layers.1"} <= set(names)
    assert "layers.1.up" not in names and "norm" in names
    assert all(r["call"] == 0 for r in rep["records"])
    o_proj = next(r for r in rep["records"] if r["module"] == "layers.0.o_proj")
    assert o_proj["partial"] == o_proj["out"]  # no all-reduce here: the partial is the output
    assert rep["state"]["first_forward"]["matmul_allow_tf32"] in (True, False)
    assert rep["state"]["install"]["tp_group"] == {"available": False} or "available" in (
        rep["state"]["install"]["tp_group"]
    )


def test_environment_paths_are_not_recorded(monkeypatch):
    monkeypatch.setenv("CUDA_HOME", "/some/where/cuda")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    env = ed.process_state()["env"]
    assert env["CUDA_HOME"] == "<path>" and env["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"


class FakeGroup:
    """An in-place 'all-reduce' over two ranks: adds a copy of the input, as two equal ranks do."""

    world_size = 2
    rank_in_group = 0
    device_group = None

    def all_reduce(self, x):
        x.add_(x.clone())
        return x


class ReducingRowParallelLinear(torch.nn.Linear):
    def __init__(self, group) -> None:
        super().__init__(16, 8, bias=False)
        self.group = group

    def forward(self, x):
        out = torch.nn.functional.linear(x, self.weight)
        self.group.all_reduce(out)
        return out


class ReducingLayer(Layer):
    def __init__(self, group) -> None:
        super().__init__()
        self.o_proj = ReducingRowParallelLinear(group)


def test_encoder_group_all_reduce_records_input_and_reduced_output():
    group = FakeGroup()
    pipe = Pipeline()
    pipe.text_encoder.layers = torch.nn.ModuleList([ReducingLayer(group) for _ in range(2)])
    ids = torch.tensor([[1, 2, 3]])
    before = pipe.text_encoder(ids)
    diag = ed.EncoderDiag(pipe, calls=1, all_reduces=1)
    after = pipe.text_encoder.encode_ids(ids)  # bypasses the encoder's own __call__
    assert torch.equal(before, after)
    rep = diag.report()
    assert rep["forwards"] == 1 and rep["forwards_counted_at"] == "embed_tokens"
    assert rep["state"]["first_forward"] is not None
    assert {r["call"] for r in rep["records"]} == {0}
    assert rep["state"]["install"]["encoder_groups"][0]["class"] == "FakeGroup"
    assert rep["state"]["install"]["encoder_groups"][0]["world_size"] == 2
    (ar,) = rep["all_reduces"]  # capped at all_reduces=1
    assert ar["call"] == 0 and ar["group"] == 0 and ar["returned_is_input"] is True
    o_proj = next(r for r in rep["records"] if r["module"] == "layers.0.o_proj")
    assert ar["in"] == o_proj["partial"] and ar["out"] == o_proj["out"] != ar["in"]
