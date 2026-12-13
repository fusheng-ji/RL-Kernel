# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #954 rows 21 and 23: GDN backward and state lifecycle at Qwen3.8-27B size.

Synthetic tensors with the model's GDN geometry (16 QK heads, 48 V heads, head
dims 128 / 128, conv width 4, 10240 conv channels). No checkpoint. The tests
go through ``rl_engine.ops.linear_attn``, so they qualify any backend behind
those entry points.

Row 21 (backward, state gradients): gradients of the recurrence match an FP64
autograd oracle; they are bitwise independent of the checkpoint interval, of
repetition, of packing, and of splitting a sequence over calls with state
handoff; BF16 inputs behave the same; the L1 length (8192 tokens) runs.

Row 23 (state lifecycle), as operator-isolation tests: conv and recurrent state
bytes after the prompt are the same whether the prompt was prefilled once or
fed incrementally, at every boundary tested; injecting the rollout state
into a training pass reproduces the response outputs and gradients of the full
pass bitwise; a reused slot, padding (empty sequences), unused slots and a
reset bank behave as the contract says; a stale state is detectably different.

Lines starting with ``[`` are report-only (run with ``-s``).
"""

import pytest
import torch

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.ops.linear_attn import (
    causal_conv1d_sequence,
    gated_delta_rule_recurrent,
    gdn_gates,
    gdn_qk_l2norm,
)
from rl_engine.reference.linear_attn.fp64_autograd import gated_delta_rule_fp64_autograd

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

DEV = "cuda"
H, HV, KD, VD = 16, 48, 128, 128
WIDTH = 2 * H * KD + HV * VD  # 10240 conv channels
CONV_W = 4
PROMPT = 1024
L1 = 8192
NAMES = ("dqkv", "da", "db", "dA_log", "ddt_bias", "dstate")


def _bits(t):
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _same(a, b):
    return torch.equal(_bits(a), _bits(b))


def _rel(got, ref):
    got, ref = got.detach().cpu().double(), ref.detach().cpu().double()
    return float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-30))


# --- row 21: backward ------------------------------------------------------------


def _case(lengths, blocks=None, dtype=torch.float32, state_dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    contract = GDNContract(H, HV, KD, VD, scale=KD**-0.5)
    tokens = sum(lengths)
    blocks = blocks or len(lengths) + 2
    qkv = torch.randn(tokens, WIDTH, generator=g).to(dtype)
    a = torch.randn(tokens, HV, generator=g).to(dtype)
    b = torch.randn(tokens, HV, generator=g).to(dtype)
    A_log = torch.empty(HV).uniform_(0, 2.7, generator=g)
    dt_bias = torch.randn(HV, generator=g)
    state = (torch.randn(blocks, HV, VD, KD, generator=g) * 0.1).to(state_dtype)
    slots = torch.randperm(blocks, generator=g)[: len(lengths)]
    cu = torch.tensor([0, *torch.tensor(lengths, dtype=torch.int64).cumsum(0).tolist()])
    w_out = torch.randn(tokens, HV, VD, generator=g).to(dtype)
    w_state = torch.randn(blocks, HV, VD, KD, generator=g).to(state_dtype)
    args = [t.to(DEV) for t in (qkv, a, b, A_log, dt_bias, state, slots)] + [cu]
    return contract, args, (w_out.to(DEV), w_state.to(DEV))


def _leaves(args):
    return [t.clone().requires_grad_(True) for t in args[:6]]


def _kernel_grads(contract, args, weights, interval=32):
    leaves = _leaves(args)
    out, bank = gated_delta_rule_recurrent(
        *leaves, *args[6:], contract=contract, checkpoint_interval=interval
    )
    loss = (out.double() * weights[0].double()).sum()
    loss = loss + (bank.double() * weights[1].double()).sum()
    return torch.autograd.grad(loss, leaves), out.detach(), bank.detach()


def _oracle_grads(contract, args, weights):
    leaves = [t.detach().cpu().double().requires_grad_(True) for t in args[:6]]
    out, bank = gated_delta_rule_fp64_autograd(*leaves, args[6].cpu(), args[7], contract=contract)
    loss = (out * weights[0].cpu().double()).sum() + (bank * weights[1].cpu().double()).sum()
    return torch.autograd.grad(loss, leaves), out, bank


@pytest.mark.parametrize(("lengths", "interval"), [([33], 8), ([17, 1, 9], 4)])
def test_gradients_match_the_fp64_autograd_oracle_at_48_heads(lengths, interval):
    contract, args, weights = _case(lengths)
    got, out, bank = _kernel_grads(contract, args, weights, interval)
    ref, out_ref, bank_ref = _oracle_grads(contract, args, weights)
    errs = {"out": _rel(out, out_ref), "bank": _rel(bank, bank_ref)}
    assert errs["out"] < 1e-5 and errs["bank"] < 1e-5, errs
    for name, g, r in zip(NAMES, got, ref, strict=True):
        assert g.shape == r.shape and g.dtype == torch.float32, name
        errs[name] = _rel(g, r)
        assert errs[name] < 2e-4, (name, errs[name])
    print(f"[bwd-vs-fp64] lengths={lengths} " + " ".join(f"{k}={v:.2e}" for k, v in errs.items()))


def test_checkpoint_interval_does_not_change_a_bit_at_48_heads():
    contract, args, weights = _case([130])
    base, out0, bank0 = _kernel_grads(contract, args, weights, 32)
    for interval in (1, 3, 8, 64, 1000):
        got, out, bank = _kernel_grads(contract, args, weights, interval)
        assert _same(out, out0) and _same(bank, bank0), interval
        for name, g, r in zip(NAMES, got, base, strict=True):
            assert _same(g, r), (interval, name)


def test_repeated_backward_is_bitwise_identical():
    contract, args, weights = _case([31, 12, 3])
    first, _, _ = _kernel_grads(contract, args, weights, 8)
    for _ in range(3):
        again, _, _ = _kernel_grads(contract, args, weights, 8)
        for name, g, r in zip(NAMES, again, first, strict=True):
            assert _same(g, r), name


def test_bf16_inputs_repeat_and_ignore_the_checkpoint_interval():
    contract, args, weights = _case([97, 5], dtype=torch.bfloat16)
    base, _, _ = _kernel_grads(contract, args, weights, 32)
    assert base[0].dtype == base[1].dtype == base[2].dtype == torch.bfloat16
    for interval in (1, 7, 64):
        got, _, _ = _kernel_grads(contract, args, weights, interval)
        for name, g, r in zip(NAMES, got, base, strict=True):
            assert _same(g, r), (interval, name)
    ref, _, _ = _oracle_grads(contract, args, weights)
    for name, g, r in zip(NAMES, base, ref, strict=True):
        assert _rel(g.float(), r) < (3e-2 if name in ("dA_log", "ddt_bias") else 2e-2), name


def test_sequence_gradients_do_not_depend_on_packing_or_slot():
    """Per-token and state gradients of one sequence are the same alone or packed."""
    contract, args, weights = _case([14, 9, 21])
    packed, _, _ = _kernel_grads(contract, args, weights, 4)
    qkv, a, b, A_log, dt_bias, state, slots, cu = args
    w_out, w_state = weights
    lo, hi = 14, 23
    solo_args = [qkv[lo:hi], a[lo:hi], b[lo:hi], A_log, dt_bias, state, slots[1:2]]
    solo_args += [torch.tensor([0, hi - lo])]
    keep = torch.zeros_like(w_state)
    keep[slots[1]] = w_state[slots[1]]
    solo, _, _ = _kernel_grads(contract, solo_args, (w_out[lo:hi], keep), 4)
    for name, i in (("dqkv", 0), ("da", 1), ("db", 2)):
        assert _same(packed[i][lo:hi], solo[i]), name
    slot = int(slots[1])
    assert _same(packed[5][slot], solo[5][slot])


@pytest.mark.parametrize("splits", [[64, 66], [1, 129], [10, 1, 119], [1] * 6])
def test_split_calls_with_state_handoff_reproduce_the_unsplit_gradients(splits):
    n = sum(splits)
    contract, args, weights = _case([n])
    qkv, a, b, A_log, dt_bias, state, slots, _ = args
    w_out, w_state = weights
    whole, out_whole, bank_whole = _kernel_grads(contract, args, weights, 4)
    leaves = _leaves(args)
    bank, pos, outs = leaves[5], 0, []
    for m in splits:
        sl = slice(pos, pos + m)
        o, bank = gated_delta_rule_recurrent(
            leaves[0][sl],
            leaves[1][sl],
            leaves[2][sl],
            leaves[3],
            leaves[4],
            bank,
            slots,
            torch.tensor([0, m]),
            contract=contract,
            checkpoint_interval=3,
        )
        outs.append(o)
        pos += m
    out = torch.cat(outs)
    loss = (out.double() * w_out.double()).sum() + (bank.double() * w_state.double()).sum()
    split = torch.autograd.grad(loss, leaves)
    assert _same(out, out_whole) and _same(bank.detach(), bank_whole)
    for name, i in (("dqkv", 0), ("da", 1), ("db", 2), ("dstate", 5)):
        assert _same(split[i], whole[i]), (splits, name)
    for i in (3, 4):  # parameter gradients sum over tokens in another association
        assert _rel(split[i], whole[i]) < 1e-5


def test_gates_and_l2norm_backward_repeat_and_match_fp64_at_48_heads():
    g = torch.Generator().manual_seed(5)
    a = torch.randn(300, HV, generator=g).bfloat16().to(DEV).requires_grad_(True)
    b = torch.randn(300, HV, generator=g).bfloat16().to(DEV).requires_grad_(True)
    A_log = torch.empty(HV).uniform_(0, 2.7, generator=g).to(DEV).requires_grad_(True)
    dt_bias = torch.randn(HV, generator=g).to(DEV).requires_grad_(True)
    w = torch.randn(300, HV, generator=g).to(DEV)

    def run():
        gate, beta = gdn_gates(a, b, A_log, dt_bias)
        loss = (gate * w).sum() + (beta * w).sum()
        return torch.autograd.grad(loss, (a, b, A_log, dt_bias))

    first = run()
    assert all(_same(x, y) for x, y in zip(first, run(), strict=True))
    leaves = [t.detach().cpu().double().requires_grad_(True) for t in (a, b, A_log, dt_bias)]
    x = leaves[0] + leaves[3]
    softplus = torch.where(x <= 20, torch.log1p(torch.exp(torch.clamp(x, max=20))), x)
    loss = (-torch.exp(leaves[2]) * softplus * w.cpu().double()).sum()
    loss = loss + (torch.sigmoid(leaves[1]) * w.cpu().double()).sum()
    ref = torch.autograd.grad(loss, leaves)
    # da and db are returned in the input dtype (BF16), so they carry one BF16 rounding.
    for name, got, want in zip(("da", "db", "dA_log", "ddt_bias"), first, ref, strict=True):
        assert _rel(got.float(), want) < (1e-2 if name in ("da", "db") else 1e-3), name
    qk = (torch.randn(64, H, KD, generator=g) * 3).bfloat16().to(DEV).requires_grad_(True)
    wq = torch.randn(64, H, KD, generator=g).to(DEV)
    grad = torch.autograd.grad((gdn_qk_l2norm(qk) * wq).sum(), qk)[0]
    assert _same(grad, torch.autograd.grad((gdn_qk_l2norm(qk) * wq).sum(), qk)[0])
    xq = qk.detach().cpu().double().requires_grad_(True)
    want = torch.autograd.grad(
        ((xq / torch.sqrt((xq * xq).sum(-1, keepdim=True) + 1e-6)) * wq.cpu().double()).sum(), xq
    )[0]
    assert _rel(grad.float(), want) < 1e-2


def test_conv_backward_repeats_and_matches_fp64_at_model_width():
    g = torch.Generator().manual_seed(6)
    n, slots = 70, torch.tensor([1], device=DEV)
    x = torch.randn(n, WIDTH, generator=g).to(DEV).requires_grad_(True)
    w = (torch.randn(WIDTH, CONV_W, generator=g) * 0.5).to(DEV).requires_grad_(True)
    state = torch.randn(3, WIDTH, CONV_W - 1, generator=g).to(DEV).requires_grad_(True)
    weight_out = torch.randn(n, WIDTH, generator=g).to(DEV)

    def run():
        y, bank = causal_conv1d_sequence(x, w, state, slots, torch.tensor([0, n]))
        return torch.autograd.grad((y * weight_out).sum() + bank.sum(), (x, w, state))

    first = run()
    assert all(_same(p, q) for p, q in zip(first, run(), strict=True))
    xd, wd, sd = (t.detach().cpu().double().requires_grad_(True) for t in (x, w, state))
    window = torch.cat([sd[1].T, xd])
    acc = sum(window[j : j + n] * wd[:, j] for j in range(CONV_W))
    y = acc * torch.sigmoid(acc)
    bank = sd.index_put((slots.cpu(),), window[n:].T[None])
    ref = torch.autograd.grad((y * weight_out.cpu().double()).sum() + bank.sum(), (xd, wd, sd))
    for name, got, want in zip(("dx", "dweight", "dstate"), first, ref, strict=True):
        assert _rel(got, want) < 1e-4, (name, _rel(got, want))


def test_backward_at_l1_runs_and_reports_cost():
    contract, args, weights = _case([L1], dtype=torch.bfloat16, blocks=2)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    grads, out, bank = _kernel_grads(contract, args, weights, 32)
    end.record()
    torch.cuda.synchronize()
    assert torch.isfinite(out.float()).all() and torch.isfinite(bank).all()
    assert all(torch.isfinite(g.float()).all() for g in grads)
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    print(
        f"[bwd-l1] tokens={L1} fwd_bwd_ms={start.elapsed_time(end):.1f} peak_extra_mib={peak:.0f}"
    )


# --- row 23: state lifecycle -------------------------------------------------------


def _layer_inputs(n, seed=0, blocks=4):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, WIDTH, generator=g).bfloat16()
    w = (torch.randn(WIDTH, CONV_W, generator=g) * 0.5).bfloat16()
    a = torch.randn(n, HV, generator=g).bfloat16()
    b = torch.randn(n, HV, generator=g).bfloat16()
    A_log = torch.empty(HV).uniform_(0, 2.7, generator=g)
    dt_bias = torch.randn(HV, generator=g)
    return [t.to(DEV) for t in (x, w, a, b, A_log, dt_bias)]


def _banks(blocks=4, zero=True, seed=3):
    g = torch.Generator().manual_seed(seed)
    conv = torch.randn(blocks, WIDTH, CONV_W - 1, generator=g).bfloat16()
    ssm = torch.randn(blocks, HV, VD, KD, generator=g) * 0.1
    if zero:
        conv, ssm = conv * 0, ssm * 0
    return conv.to(DEV), ssm.to(DEV)


def _core(inp, conv_bank, ssm_bank, slot, lo, hi):
    """Conv with SiLU, then the recurrence on the conv output: the GDN layer core."""
    x, w, a, b, A_log, dt_bias = inp
    slots = torch.tensor([slot], device=DEV)
    cu = torch.tensor([0, hi - lo])
    y, conv_bank = causal_conv1d_sequence(x[lo:hi], w, conv_bank, slots, cu)
    contract = GDNContract(H, HV, KD, VD, scale=KD**-0.5)
    out, ssm_bank = gated_delta_rule_recurrent(
        y, a[lo:hi], b[lo:hi], A_log, dt_bias, ssm_bank, slots, cu, contract=contract
    )
    return out, conv_bank, ssm_bank


def test_state_bytes_at_every_boundary_equal_prefill_and_incremental_paths():
    n = PROMPT + 76
    inp = _layer_inputs(n)
    conv0, ssm0 = _banks()
    # Rollout path: prompt prefill, then one decode token at a time.
    out_p, conv, ssm = _core(inp, conv0, ssm0, 2, 0, PROMPT)
    rollout = {PROMPT: (conv.clone(), ssm.clone())}
    outs = [out_p]
    for t in range(PROMPT, n):
        o, conv, ssm = _core(inp, conv, ssm, 2, t, t + 1)
        outs.append(o)
        rollout[t + 1] = (conv.clone(), ssm.clone())
    rollout_out = torch.cat(outs)
    # Trainer path: rebuild the state from token ids in one pass over each prefix.
    for boundary in (PROMPT, PROMPT + 1, PROMPT + 2, PROMPT + 17, PROMPT + 64, n):
        out_t, conv_t, ssm_t = _core(inp, conv0, ssm0, 2, 0, boundary)
        assert _same(conv_t, rollout[boundary][0]), f"conv state at {boundary}"
        assert _same(ssm_t, rollout[boundary][1]), f"recurrent state at {boundary}"
        assert _same(out_t, rollout_out[:boundary]), f"outputs up to {boundary}"


def _response_pass(inp, conv_bank, ssm_bank, lo):
    """Conv, recurrence and a loss on the response outputs, from token ``lo`` on."""
    x, w, a, b, A_log, dt_bias = inp
    n = x.shape[0]
    contract = GDNContract(H, HV, KD, VD, scale=KD**-0.5)
    slots = torch.tensor([1], device=DEV)
    leaves = [t.clone().requires_grad_(True) for t in (x, a, b)]
    cu = torch.tensor([0, n - lo])
    y, _ = causal_conv1d_sequence(leaves[0][lo:], w, conv_bank, slots, cu)
    out, _ = gated_delta_rule_recurrent(
        y, leaves[1][lo:], leaves[2][lo:], A_log, dt_bias, ssm_bank, slots, cu, contract=contract
    )
    resp = out[PROMPT - lo :]
    weight = torch.randn(resp.shape, generator=torch.Generator().manual_seed(8)).to(DEV)
    grads = torch.autograd.grad((resp.float() * weight).sum(), leaves)
    return resp.detach(), [g[PROMPT:] for g in grads]


def test_replaying_the_rollout_state_into_a_training_pass_reproduces_the_response():
    """Operator isolation only: the full-model run never injects rollout state."""
    n = PROMPT + 40
    inp = _layer_inputs(n)
    conv0, ssm0 = _banks()
    _, conv_p, ssm_p = _core(inp, conv0, ssm0, 1, 0, PROMPT)  # rollout state at the boundary
    full_out, full_grads = _response_pass(inp, conv0, ssm0, 0)
    replay_out, replay_grads = _response_pass(inp, conv_p, ssm_p, PROMPT)
    assert _same(replay_out, full_out), "response outputs"
    for name, got, want in zip(("dx", "da", "db"), replay_grads, full_grads, strict=True):
        assert _same(got, want), name


def test_a_reused_slot_does_not_leak_the_previous_sequence():
    inp_a, inp_b = _layer_inputs(90, seed=1), _layer_inputs(70, seed=2)
    conv0, ssm0 = _banks(blocks=5)
    _, conv, ssm = _core(inp_a, conv0, ssm0, 3, 0, 90)  # sequence A leaves state in slot 3
    assert not torch.equal(conv[3], conv0[3]) and not torch.equal(ssm[3], ssm0[3])
    conv, ssm = conv.clone(), ssm.clone()
    conv[3], ssm[3] = 0, 0  # the slot is released and reset
    out_b, conv_b, ssm_b = _core(inp_b, conv, ssm, 3, 0, 70)
    out_fresh, conv_f, ssm_f = _core(inp_b, conv0, ssm0, 3, 0, 70)
    assert _same(out_b, out_fresh) and _same(conv_b[3], conv_f[3]) and _same(ssm_b[3], ssm_f[3])
    # Without the reset the old state is read, and the bits show it.
    out_stale, _, _ = _core(inp_b, *_core(inp_a, conv0, ssm0, 3, 0, 90)[1:], 3, 0, 70)
    assert not _same(out_stale, out_fresh)


def test_padding_and_unused_slots_do_not_advance_state():
    inp = _layer_inputs(60)
    x, w, a, b, A_log, dt_bias = inp
    conv0, ssm0 = _banks(blocks=6, zero=False)
    slots = torch.tensor([4, 1, 5, 0], device=DEV)
    cu = torch.tensor([0, 0, 60, 60, 60])  # empty, real, empty, empty (padding rows)
    contract = GDNContract(H, HV, KD, VD, scale=KD**-0.5)
    conv_in, ssm_in = conv0.clone(), ssm0.clone()
    y, conv = causal_conv1d_sequence(x, w, conv0, slots, cu)
    out, ssm = gated_delta_rule_recurrent(
        y, a, b, A_log, dt_bias, ssm0, slots, cu, contract=contract
    )
    assert _same(conv0, conv_in) and _same(ssm0, ssm_in), "input banks are not modified"
    for slot in (4, 5, 0, 2, 3):  # padded sequences and unused slots keep their bytes
        assert _same(conv[slot], conv0[slot]) and _same(ssm[slot], ssm0[slot]), slot
    out_ref, conv_ref, ssm_ref = _core(inp, conv0, ssm0, 1, 0, 60)  # the same sequence unpadded
    assert _same(out, out_ref) and _same(conv[1], conv_ref[1]) and _same(ssm[1], ssm_ref[1])


def test_state_after_a_weight_update_is_stale_until_the_bank_is_reset():
    inp = _layer_inputs(80)
    updated = list(inp)
    updated[4] = inp[4] + 0.05  # A_log after an update
    updated[1] = (inp[1].float() * 1.01).bfloat16()  # conv weight after an update
    conv0, ssm0 = _banks()
    _, conv_old, ssm_old = _core(inp, conv0, ssm0, 2, 0, 80)  # state built with old weights
    out_fresh, _, _ = _core(updated, conv0, ssm0, 2, 0, 80)
    out_reset, _, _ = _core(updated, conv0 * 0, ssm0 * 0, 2, 0, 80)
    out_stale, _, _ = _core(updated, conv_old, ssm_old, 2, 0, 80)
    assert _same(out_reset, out_fresh), "a reset bank is a fresh bank"
    assert not _same(out_stale, out_fresh), "stale state must be detectable"
