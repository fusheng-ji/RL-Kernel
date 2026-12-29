# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Attention output reuse must never change a gradient, and must fail loudly."""

from __future__ import annotations

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from rl_engine.backends.cuda.attention import attention_reuse
from rl_engine.backends.cuda.attention.attention_reuse import (
    AttentionOutputReuse,
    checkpointable_core,
)
from rl_engine.backends.cuda.attention.flash_attn import (
    StrictFlashAttention4Core,
    StrictFlashAttentionUnavailable,
)
from rl_engine.backends.cuda.model_specific.wan.fa4_attention import WanAttentionFA4

pytestmark = [pytest.mark.ws1]

HEADS, HEAD_DIM, TOKENS = 2, 8, 3
KEPT_BYTES = TOKENS * HEADS * (HEAD_DIM * 2 + 4)  # BF16 output and FP32 LSE of one block
UNLIMITED = 1 << 60


class FakeFA4:
    """Softmax attention whose backward uses the saved output and LSE, as FA4's does."""

    def __init__(self) -> None:
        self.outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.backwards = 0

    @staticmethod
    def _scores(q, k, scale):
        return torch.einsum("bshd,bthd->bhst", q.float(), k.float()) * scale

    def forward(self, q, k, v, *, softmax_scale, return_lse, deterministic, **_controls):
        assert return_lse and deterministic
        scores = self._scores(q, k, softmax_scale)
        lse = scores.logsumexp(-1)
        weights = (scores - lse[..., None]).exp()
        out = torch.einsum("bhst,bthd->bshd", weights, v.float()).contiguous().to(q.dtype)
        self.outputs.append((out, lse))
        return out, lse

    def backward(self, q, k, v, out, dout, lse, *, softmax_scale, causal, deterministic):
        assert deterministic and not causal
        self.backwards += 1
        weights = (self._scores(q, k, softmax_scale) - lse[..., None]).exp()
        dout = dout.float()
        inner = torch.einsum("bshd,bthd->bhst", dout, v.float())
        mean = torch.einsum("bshd,bshd->bhs", dout, out.float())
        ds = weights * (inner - mean[..., None]) * softmax_scale
        dq = torch.einsum("bhst,bthd->bshd", ds, k.float())
        dk = torch.einsum("bhst,bshd->bthd", ds, q.float())
        dv = torch.einsum("bhst,bshd->bthd", weights, dout)
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)


@pytest.fixture
def fa4(monkeypatch):
    fake = FakeFA4()
    monkeypatch.setattr(
        attention_reuse, "_load_fa4", lambda: (fake.forward, fake.backward, "4.test", "fake")
    )
    monkeypatch.setattr(StrictFlashAttention4Core, "_validate_bshd_inputs", lambda *_args: None)
    return fake


class Block(torch.nn.Module):
    def __init__(self, core, calls: int = 1) -> None:
        super().__init__()
        width = HEADS * HEAD_DIM
        self.qkv = torch.nn.Linear(width, 3 * width)
        self.out = torch.nn.Linear(width, width)
        self.core, self.calls = core, calls

    def forward(self, x):
        for _ in range(self.calls):
            qkv = self.qkv(x).unflatten(-1, (3, HEADS, HEAD_DIM)).bfloat16()
            q, k, v = (t.contiguous() for t in qkv.unbind(2))
            result = self.core.forward_bshd_with_lse(q, k, v, causal=False, scale=HEAD_DIM**-0.5)
            x = x + self.out(result.out.flatten(2).float()).tanh()
        return x


def make_model(core, blocks: int = 3, **kwargs) -> torch.nn.ModuleList:
    torch.manual_seed(0)
    return torch.nn.ModuleList(Block(core, **kwargs) for _ in range(blocks))


def forward(model, run) -> torch.Tensor:
    x = torch.randn(1, TOKENS, HEADS * HEAD_DIM, generator=torch.Generator().manual_seed(1))
    for block in model:
        x = run(block, x)
    return x.square().sum()


def gradients(model) -> list[torch.Tensor]:
    grads = [p.grad for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    assert all(g is not None and g.abs().max() > 0 for g in grads)
    return grads


def recompute(block, x):
    return checkpoint(block, x, use_reentrant=False)


def same(left, right) -> bool:
    """Raw bits, so -0.0 differs from 0.0."""
    pairs = [(a.contiguous(), b.contiguous()) for a, b in zip(left, right, strict=True)]
    return all(torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a, b in pairs)


@pytest.fixture
def reference(fa4):
    model = make_model(checkpointable_core())
    forward(model, recompute).backward()
    assert len(fa4.outputs) == 6  # Every block computed its attention twice.
    fa4.outputs.clear()
    return gradients(model)


@pytest.mark.parametrize("calls", [1, 2])
def test_reuse_skips_the_second_forward_and_keeps_every_gradient_bit(fa4, calls):
    model = make_model(checkpointable_core(), calls=calls)
    forward(model, recompute).backward()
    expected = gradients(model)
    fa4.outputs.clear()

    reuse = AttentionOutputReuse(max_bytes=UNLIMITED)
    loss = forward(model, reuse.checkpoint)
    assert reuse.live_bytes == 3 * calls * KEPT_BYTES
    loss.backward()
    assert same(gradients(model), expected)
    assert len(fa4.outputs) == 3 * calls
    assert reuse.live_bytes == 0 and reuse.peak_bytes == 3 * calls * KEPT_BYTES


@pytest.mark.parametrize("fits", [0, 1, 2])
def test_outputs_over_the_limit_are_recomputed(fa4, reference, fits):
    model = make_model(checkpointable_core())
    reuse = AttentionOutputReuse(max_bytes=(fits + 1) * KEPT_BYTES - 1)
    for step in range(1, 3):  # The second step gets the full limit again.
        fa4.outputs.clear()
        forward(model, reuse.checkpoint).backward()
        assert same(gradients(model), reference)
        assert len(fa4.outputs) == 6 - fits
        assert (reuse.kept, reuse.recomputed) == (step * fits, step * (3 - fits))
        assert reuse.live_bytes == 0 and reuse.peak_bytes == fits * KEPT_BYTES


def test_blocks_can_be_selected(fa4, reference):
    model = make_model(checkpointable_core())
    reuse = AttentionOutputReuse(max_bytes=UNLIMITED, blocks=[model[0], model[2]])
    forward(model, reuse.checkpoint).backward()
    assert same(gradients(model), reference)
    assert (reuse.kept, len(fa4.outputs)) == (2, 4)


def test_two_live_forwards_share_the_limit(fa4, reference):
    """Classifier-free guidance runs the model twice before one backward."""
    model = make_model(checkpointable_core())
    reuse = AttentionOutputReuse(max_bytes=4 * KEPT_BYTES)
    losses = [forward(model, reuse.checkpoint) for _ in range(2)]
    assert (reuse.kept, reuse.recomputed) == (4, 2)
    sum(losses).backward()
    assert same(gradients(model), [2 * g for g in reference])
    assert reuse.live_bytes == 0


@pytest.mark.parametrize("which", [0, 1], ids=["out", "lse"])
def test_every_kept_value_matters(fa4, which):
    """Change each kept value behind autograd's back. The gradients must differ."""
    model = make_model(checkpointable_core(), blocks=1)
    reuse = AttentionOutputReuse(max_bytes=UNLIMITED)
    forward(model, reuse.checkpoint).backward()
    expected = gradients(model)
    for index in range(fa4.outputs[0][which].numel()):
        loss = forward(model, reuse.checkpoint)
        kept = fa4.outputs[-1][which].data.view(-1)
        kept[index] = kept[index] * 1.5 + 1
        loss.backward()
        assert not same(gradients(model), expected), index


@pytest.mark.parametrize("which", [0, 1], ids=["out", "lse"])
def test_verify_catches_the_last_bit_of_every_kept_value(fa4, which):
    model = make_model(checkpointable_core(verify=True), blocks=1)
    reuse = AttentionOutputReuse(max_bytes=UNLIMITED)
    forward(model, reuse.checkpoint).backward()
    dtype = (torch.int16, torch.int32)[which]
    for index in range(fa4.outputs[0][which].numel()):
        loss = forward(model, reuse.checkpoint)
        fa4.outputs[-1][which].data.view(dtype).view(-1)[index] ^= 1
        with pytest.raises(RuntimeError, match="kept attention outputs differ"):
            loss.backward()


def test_verify_catches_weights_changed_before_the_backward(fa4):
    model = make_model(checkpointable_core(verify=True))
    loss = forward(model, AttentionOutputReuse(max_bytes=UNLIMITED).checkpoint)
    with torch.no_grad():
        model[1].qkv.weight.mul_(1.5)
    with pytest.raises(RuntimeError, match="kept attention outputs differ"):
        loss.backward()


def test_in_place_change_of_a_kept_value_raises(fa4):
    model = make_model(checkpointable_core())
    loss = forward(model, AttentionOutputReuse(max_bytes=UNLIMITED).checkpoint)
    fa4.outputs[1][0].add_(0)
    with pytest.raises(RuntimeError, match="has been mutated"):
        loss.backward()


def test_second_backward_raises(fa4):
    model = make_model(checkpointable_core())
    loss = forward(model, AttentionOutputReuse(max_bytes=UNLIMITED).checkpoint)
    loss.backward(retain_graph=True)
    with pytest.raises(RuntimeError, match="backward an extra time"):
        loss.backward()


def test_extra_attention_call_in_the_recomputation_raises(fa4):
    """The backward asks for an output that the forward never stored."""
    model = make_model(checkpointable_core(), blocks=1)
    loss = forward(model, AttentionOutputReuse(max_bytes=UNLIMITED).checkpoint)
    call = model[0].core.forward_bshd_with_lse

    def twice(*args, **kwargs):
        call(*args, **kwargs)
        return call(*args, **kwargs)

    model[0].core.forward_bshd_with_lse = twice
    with pytest.raises(RuntimeError, match="not found in storage|backward an extra time"):
        loss.backward()


def test_double_backward_raises(fa4):
    model = make_model(checkpointable_core(), blocks=1)
    loss = forward(model, AttentionOutputReuse(max_bytes=UNLIMITED).checkpoint)
    with pytest.raises(RuntimeError, match="create_graph"):
        torch.autograd.grad(loss, list(model.parameters()), create_graph=True)


def test_nested_regions_raise_and_do_not_block_the_next_call(fa4, reference):
    model = make_model(checkpointable_core())
    reuse = AttentionOutputReuse(max_bytes=UNLIMITED)

    class Outer(torch.nn.Module):
        def forward(self, x):
            return reuse.checkpoint(model[0], x)

    with pytest.raises(RuntimeError, match="nested"):
        forward([Outer()], reuse.checkpoint)
    forward(model, reuse.checkpoint).backward()
    assert same(gradients(model), reference)


def test_block_without_checkpointable_attention_raises(fa4):
    core = checkpointable_core()
    core._op = fa4.forward  # Same kernel, but called outside the registered operator.
    with pytest.raises(RuntimeError, match="checkpointable_core"):
        forward(make_model(core), AttentionOutputReuse(max_bytes=UNLIMITED).checkpoint)


def test_nothing_is_kept_without_a_backward(fa4):
    model = make_model(checkpointable_core())
    reuse = AttentionOutputReuse(max_bytes=UNLIMITED)
    with torch.no_grad():
        forward(model, reuse.checkpoint)
    assert reuse.kept == 0
    loss = forward(model, reuse.checkpoint)
    assert reuse.live_bytes == 3 * KEPT_BYTES
    fa4.outputs.clear()  # The fake's own references keep the graph alive.
    del loss
    assert reuse.live_bytes == 0


def test_negative_limit_is_rejected():
    with pytest.raises(ValueError, match="max_bytes"):
        AttentionOutputReuse(max_bytes=-1)


# GPU: the real FA4 kernels.


@pytest.fixture
def real_fa4():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    try:
        attention_reuse._load_fa4()
    except StrictFlashAttentionUnavailable as error:
        pytest.skip(str(error))


@pytest.mark.parametrize("heads, tokens, kv_tokens", [(12, 1000, 1000), (24, 4096, 512)])
def test_operator_matches_fa4_autograd_bitwise(real_fa4, heads, tokens, kv_tokens):
    generator = torch.Generator("cuda").manual_seed(0)
    q, k, v, grad = (
        torch.randn(1, n, heads, 128, device="cuda", dtype=torch.bfloat16, generator=generator)
        for n in (tokens, kv_tokens, kv_tokens, tokens)
    )
    results = []
    for core in (None, checkpointable_core()):
        leaves = [t.clone().requires_grad_() for t in (q, k, v)]
        result = WanAttentionFA4(core=core).forward_with_lse(*leaves)
        results.append((result.out, result.lse, *torch.autograd.grad(result.out, leaves, grad)))
    for name, left, right in zip(("out", "lse", "dq", "dk", "dv"), *results, strict=True):
        assert left.abs().max() > 0 and attention_reuse._same_bits(left, right), name


def test_wan_block_gradients_are_bitwise_equal(real_fa4, monkeypatch):
    wan = pytest.importorskip("diffusers.models.transformers.transformer_wan")
    torch.manual_seed(0)
    block = wan.WanTransformerBlock(1536, 8960, 12, cross_attn_norm=True)
    block.to("cuda", torch.bfloat16)
    frames, height, width = 3, 32, 32
    rope = wan.WanRotaryPosEmbed(128, (1, 2, 2), 1024).to("cuda")
    rotary = rope(torch.empty(1, 16, frames, height, width, device="cuda"))
    tokens = frames * height * width // 4
    x, text = (torch.randn(1, n, 1536, device="cuda").bfloat16() for n in (tokens, 512))
    time = torch.randn(1, 6, 1536, device="cuda").bfloat16() * 0.1

    def step(core, run):
        self_attention, cross_attention = WanAttentionFA4(core=core), WanAttentionFA4()

        def dispatch(query, key, value, **_kwargs):
            is_self = key.size(1) == query.size(1)
            return (self_attention if is_self else cross_attention)(query, key, value)

        monkeypatch.setattr(wan, "dispatch_attention_fn", dispatch)
        run(block, x.requires_grad_(), text, time, rotary).float().square().mean().backward()
        grads = [x.grad, *(p.grad for p in block.parameters())]
        x.grad = None
        block.zero_grad(set_to_none=True)
        assert all(g is not None and g.abs().max() > 0 for g in grads)
        return grads

    def recompute_block(module, *args):
        return checkpoint(module, *args, use_reentrant=False)

    expected = step(None, recompute_block)
    reuse = AttentionOutputReuse(max_bytes=UNLIMITED)
    assert same(step(checkpointable_core(), reuse.checkpoint), expected)
    assert reuse.kept == 1 and reuse.live_bytes == 0
