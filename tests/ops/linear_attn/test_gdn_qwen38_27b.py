# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #954 rows 18-20: GDN conv, gates / L2 norm and recurrence at Qwen3.8-27B size.

Synthetic tensors with the model's GDN geometry (16 QK heads, 48 V heads, head
dims 128 / 128, conv width 4, 10240 conv channels). No checkpoint.

The tests qualify the Triton operators of ``rl_engine.ops.linear_attn`` at this
geometry and at the L1 length (8192 tokens = prompt 1024 + response 7168). They
are written against the public entry points, so the same file qualifies a CUDA
kernel behind those entry points once there is one (row 18-20 CUDA kernels are
not part of this change).

Gates in this file:

* row 18: conv output and boundary state equal the CPU single-token reference
  bitwise before the activation; output and state are bitwise invariant to where
  a sequence is split (including tile edges and the prompt / response edge), to
  batch composition and to the state slot;
* row 19: gates and the Q/K L2 norm are row- and batch-invariant at 48 heads,
  BF16 parameters equal their exact FP32 widening, and the softplus form is
  reported (``[softplus-form]``);
* row 20: the recurrence is bitwise invariant to chunk boundaries, the prompt /
  response split, batch composition and slot, for FP32 and BF16 state, at 8192
  tokens.

Lines starting with ``[`` are report-only (run with ``-s``).
"""

import pytest
import torch

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.ops.linear_attn import (
    GDNProjectionGeometry,
    causal_conv1d_sequence,
    gated_delta_rule_recurrent,
    gdn_gates,
    gdn_qk_l2norm,
    reorder_qkv_channels,
)
from rl_engine.reference.linear_attn import CausalConv1dUpdateOp, gated_delta_rule_sequence

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

DEV = "cuda"
H, HV, KD, VD = 16, 48, 128, 128  # Qwen3.8-27B GDN: QK heads, V heads, head dims
CONV_CHANNELS = 2 * H * KD + HV * VD
CONV_WIDTH = 4
PROMPT = 1024
L1 = 8192
GEOM = GDNProjectionGeometry(H, HV, KD, VD)
# Splits that sit on tile edges of a blocked kernel, plus the prompt / response edge.
SPLIT_POINTS = (1, 2, 3, 4, 5, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513)


def _bits(t):
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _same(a, b):
    return torch.equal(_bits(a), _bits(b))


def test_geometry_matches_the_model_config():
    assert CONV_CHANNELS == 10240
    assert GEOM.qkv_dim == CONV_CHANNELS and GEOM.key_dim == 2048 and GEOM.value_dim == 6144


# --- row 18: causal conv ------------------------------------------------------------


def _conv_case(lengths, blocks=5, w_dtype=torch.bfloat16, bias=False, seed=0, fresh=False):
    g = torch.Generator().manual_seed(seed)
    tokens = sum(lengths)
    x = torch.randn(tokens, CONV_CHANNELS, generator=g).bfloat16()
    weight = (torch.randn(CONV_CHANNELS, CONV_WIDTH, generator=g) * 0.5).to(w_dtype)
    state = torch.randn(blocks, CONV_CHANNELS, CONV_WIDTH - 1, generator=g).bfloat16()
    if fresh:
        state = torch.zeros_like(state)
    b = (torch.randn(CONV_CHANNELS, generator=g) * 0.1).to(w_dtype) if bias else None
    slots = torch.randperm(blocks, generator=g)[: len(lengths)]
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    return [t.to(DEV) if t is not None else None for t in (x, weight, state, b)] + [
        slots.to(DEV),
        cu,
    ]


def _conv(x, weight, state, bias, slots, cu, activation="silu"):
    return causal_conv1d_sequence(x, weight, state, slots, cu, bias=bias, activation=activation)


def _conv_reference(x, weight, state, bias, slots, cu, activation):
    """The single-token CPU update of ``reference/linear_attn``, token by token."""
    op = CausalConv1dUpdateOp()
    bank = torch.cat([state[:1] * 0, state]).cpu()  # slot + 1: the update skips slot 0
    outs = []
    for seq, (lo, hi) in enumerate(zip(cu.tolist(), cu.tolist()[1:])):
        for t in range(lo, hi):
            y, bank = op.forward_fp32(
                x[t : t + 1].cpu(),
                bank,
                weight.cpu(),
                (slots[seq : seq + 1] + 1).cpu(),
                bias=None if bias is None else bias.cpu(),
                activation=activation,
            )
            outs.append(y)
    return torch.cat(outs), bank[1:]


@pytest.mark.parametrize("w_dtype", [torch.bfloat16, torch.float32])
def test_conv_matches_the_cpu_reference_before_the_activation(w_dtype):
    args = _conv_case([37, 1, 130], w_dtype=w_dtype)
    y, new_state = _conv(*args, activation=None)
    y_ref, state_ref = _conv_reference(*args, activation=None)
    assert _same(y.cpu(), y_ref.to(y.dtype))
    assert _same(new_state.cpu(), state_ref)


def test_conv_silu_stays_within_one_output_rounding_of_the_reference():
    args = _conv_case([40, 9], w_dtype=torch.float32)
    y, new_state = _conv(*args)
    y_ref, state_ref = _conv_reference(*args, activation="silu")
    torch.testing.assert_close(y.float().cpu(), y_ref, rtol=2**-7, atol=1e-6)
    assert _same(new_state.cpu(), state_ref)


def test_conv_split_anywhere_reproduces_one_pass_at_l1_prompt_plus_response():
    """Prompt 1024 + response, split at tile edges and at the prompt / response edge."""
    n = PROMPT + 76
    x, w, state, _, slots, _ = _conv_case([n], fresh=True)
    y_full, s_full = _conv(x, w, state, None, slots, torch.tensor([0, n]))
    for cut in (*SPLIT_POINTS, PROMPT, PROMPT + 1, n - 1):
        y1, mid = _conv(x[:cut], w, state, None, slots, torch.tensor([0, cut]))
        y2, end = _conv(x[cut:], w, mid, None, slots, torch.tensor([0, n - cut]))
        assert _same(torch.cat([y1, y2]), y_full), f"split at {cut}"
        assert _same(end, s_full), f"state after split at {cut}"
    # Prompt in one call, then the response one token at a time (rollout decode).
    outs = [_conv(x[:PROMPT], w, state, None, slots, torch.tensor([0, PROMPT]))]
    y_prompt, bank = outs[0]
    decode = []
    for t in range(PROMPT, n):
        y, bank = _conv(x[t : t + 1], w, bank, None, slots, torch.tensor([0, 1]))
        decode.append(y)
    assert _same(torch.cat([y_prompt, *decode]), y_full)
    assert _same(bank, s_full)


def test_conv_batch_composition_slot_and_position_do_not_change_bits():
    x, w, state, _, _, _ = _conv_case([200], fresh=False)
    alone, s_alone = _conv(x, w, state, None, torch.tensor([2], device=DEV), torch.tensor([0, 200]))
    g = torch.Generator().manual_seed(7)
    other = torch.randn(233, CONV_CHANNELS, generator=g).bfloat16().to(DEV)
    packed = torch.cat([other[:100], x, other[100:]])
    bank = state.clone()
    bank[4] = state[2]
    y, s = _conv(
        packed, w, bank, None, torch.tensor([0, 4, 1], device=DEV), torch.tensor([0, 100, 300, 433])
    )
    assert _same(y[100:300], alone)
    assert _same(s[4], s_alone[2])


def test_conv_boundary_state_is_the_last_inputs_and_unused_slots_are_untouched():
    x, w, state, _, slots, cu = _conv_case([0, 2, 90], blocks=6)
    before = state.clone()
    _, new_state = _conv(x, w, state, None, slots, cu)
    assert torch.equal(state, before)
    assert torch.equal(new_state[slots[0]], state[slots[0]])  # empty sequence
    assert torch.equal(new_state[slots[1]], torch.cat([state[slots[1]][:, 2:], x[0:2].T], 1))
    assert torch.equal(new_state[slots[2]], x[2:92][-(CONV_WIDTH - 1) :].T)
    unused = sorted(set(range(6)) - set(slots.tolist()))
    assert torch.equal(new_state[unused], state[unused])


def test_conv_group_major_layout_commutes_with_the_conv_at_model_width():
    x, w, state, _, slots, cu = _conv_case([70, 5], w_dtype=torch.float32)

    def gm(t, dim):
        return reorder_qkv_channels(t, GEOM, src="flat", dst="group_major", dim=dim)

    y, s = _conv(x, w, state, None, slots, cu)
    y2, s2 = _conv(gm(x, 1), gm(w, 0), gm(state, 1), None, slots, cu)
    assert _same(y2, gm(y, 1))
    assert _same(s2, gm(s, 1))


# --- row 19: gates and L2 norm ------------------------------------------------------


def _gate_inputs(tokens, seed=1, dtype=torch.bfloat16, param_dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    a = (torch.randn(tokens, HV, generator=g) * 4).to(dtype).to(DEV)
    b = (torch.randn(tokens, HV, generator=g) * 4).to(dtype).to(DEV)
    A_log = torch.empty(HV).uniform_(0, 2.7, generator=g).to(param_dtype).to(DEV)
    dt_bias = torch.randn(HV, generator=g).to(param_dtype).to(DEV)
    return a, b, A_log, dt_bias


def _gates_oracle(a, b, A_log, dt_bias):
    x = a.double() + dt_bias.double()
    softplus = torch.where(x <= 20, torch.log1p(torch.exp(torch.clamp(x, max=20))), x)
    return -torch.exp(A_log.double()) * softplus, torch.sigmoid(b.double())


@pytest.mark.parametrize("tokens", [1, 7, 130, L1])
def test_gates_are_row_and_batch_invariant_at_48_heads(tokens):
    a, b, A_log, dt_bias = _gate_inputs(tokens)
    g_full, beta_full = gdn_gates(a, b, A_log, dt_bias)
    assert g_full.shape == beta_full.shape == (tokens, HV)
    assert g_full.dtype == beta_full.dtype == torch.float32
    for row in sorted({0, tokens // 2, tokens - 1}):
        g1, beta1 = gdn_gates(a[row : row + 1], b[row : row + 1], A_log, dt_bias)
        assert _same(g_full[row : row + 1], g1) and _same(beta_full[row : row + 1], beta1)
    # A permuted batch gives the permuted result.
    perm = torch.randperm(tokens, generator=torch.Generator().manual_seed(3)).to(DEV)
    g_p, beta_p = gdn_gates(a[perm], b[perm], A_log, dt_bias)
    assert _same(g_p, g_full[perm]) and _same(beta_p, beta_full[perm])


def test_gates_stay_close_to_the_fp64_oracle_at_48_heads():
    a, b, A_log, dt_bias = _gate_inputs(L1)
    g, beta = gdn_gates(a, b, A_log, dt_bias)
    want_g, want_beta = _gates_oracle(a, b, A_log, dt_bias)
    eps = torch.finfo(torch.float32).eps
    bound = 8 * eps * want_g.abs() + 2 * eps * torch.exp(A_log.double())
    assert bool(((g.double() - want_g).abs() <= bound).all())
    err = (beta.double() - want_beta).abs().max().item()
    print(
        f"[gates-vs-fp64] max_abs_g_err={(g.double() - want_g).abs().max().item():.3e} "
        f"max_abs_beta_err={err:.3e}"
    )
    assert err < 1e-6


def test_bf16_parameters_equal_their_exact_fp32_widening():
    a, b, A_log, dt_bias = _gate_inputs(257, param_dtype=torch.bfloat16)
    low = gdn_gates(a, b, A_log, dt_bias)
    wide = gdn_gates(a, b, A_log.float(), dt_bias.float())
    assert all(_same(x, y) for x, y in zip(low, wide))


def test_softplus_form_is_reported():
    """Which of ``log(1 + exp(x))`` and ``log1p(exp(x))`` the gate kernel computes."""
    x = torch.tensor([-30.0, -25.0, -20.0, -17.5, -10.0, 0.0, 5.0, 19.0], device=DEV)
    a = x.repeat(HV, 1).T.contiguous()
    zeros = torch.zeros(HV, device=DEV)
    A_log = torch.zeros(HV, device=DEV)  # exp(0) = 1, so g = -softplus(x)
    g, _ = gdn_gates(a, torch.zeros_like(a), A_log, zeros)
    naive = -torch.log(1.0 + torch.exp(x))
    exact = -torch.log1p(torch.exp(x))
    which = (
        "log(1+exp)"
        if _same(g[:, 0], naive)
        else "log1p(exp)" if _same(g[:, 0], exact) else "other"
    )
    print(
        f"[softplus-form] kernel_form={which} g(-20)={g[2, 0].item():.4e} "
        f"naive={naive[2].item():.4e} log1p={exact[2].item():.4e}"
    )
    assert which != "other"


def test_l2norm_is_row_invariant_and_close_to_fp64_at_16_heads():
    g = torch.Generator().manual_seed(4)
    x = (torch.randn(L1, H, KD, generator=g) * 3).bfloat16().to(DEV)
    y = gdn_qk_l2norm(x)
    want = x.double() / torch.sqrt((x.double() ** 2).sum(-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(y.double(), want, rtol=1e-6, atol=1e-7)
    for row in (0, 4097, L1 - 1):
        assert _same(gdn_qk_l2norm(x[row : row + 1]), y[row : row + 1])
        assert _same(gdn_qk_l2norm(x[row : row + 1, 5:6]), y[row : row + 1, 5:6])
    assert torch.equal(
        gdn_qk_l2norm(torch.zeros(1, KD, device=DEV)), torch.zeros(1, KD, device=DEV)
    )


# --- row 20: recurrence -------------------------------------------------------------


def _rec_case(lengths, blocks=None, state_dtype=torch.float32, seed=0, state_scale=0.1):
    g = torch.Generator().manual_seed(seed)
    contract = GDNContract(H, HV, KD, VD, scale=KD**-0.5)
    tokens = sum(lengths)
    blocks = blocks or len(lengths) + 2
    qkv = torch.randn(tokens, 2 * H * KD + HV * VD, generator=g).bfloat16()
    a = torch.randn(tokens, HV, generator=g).bfloat16()
    b = torch.randn(tokens, HV, generator=g).bfloat16()
    A_log = torch.empty(HV).uniform_(0, 2.7, generator=g)
    dt_bias = torch.randn(HV, generator=g)
    state = (torch.randn(blocks, HV, VD, KD, generator=g) * state_scale).to(state_dtype)
    slots = torch.randperm(blocks, generator=g)[: len(lengths)]
    cu = torch.tensor([0, *torch.tensor(lengths, dtype=torch.int64).cumsum(0).tolist()])
    return contract, [t.to(DEV) for t in (qkv, a, b, A_log, dt_bias, state, slots)] + [cu]


def _rec(contract, args):
    with torch.no_grad():
        return gated_delta_rule_recurrent(*args, contract=contract)


def _rec_slice(args, lo, hi, bank, slots=None):
    qkv, a, b, A_log, dt_bias, _, slot, _ = args
    return [
        qkv[lo:hi],
        a[lo:hi],
        b[lo:hi],
        A_log,
        dt_bias,
        bank,
        slot if slots is None else slots,
        torch.tensor([0, hi - lo]),
    ]


def test_recurrence_geometry_is_48_value_heads_over_16_key_heads():
    contract = GDNContract(H, HV, KD, VD, scale=KD**-0.5)
    assert contract.num_v_heads // contract.num_k_heads == 3


def test_recurrence_stays_close_to_the_cpu_reference():
    contract, args = _rec_case([33, 1, 14])
    out, state = _rec(contract, args)
    ref_out, ref_state = gated_delta_rule_sequence(*[t.cpu() for t in args], contract=contract)
    torch.testing.assert_close(out.float().cpu(), ref_out.float(), rtol=2**-7, atol=1e-4)
    torch.testing.assert_close(state.cpu(), ref_state, rtol=1e-5, atol=1e-6)
    rel_state = ((state.cpu() - ref_state).abs().max() / ref_state.abs().max()).item()
    print(
        f"[rec-vs-cpu] rel_state_err={rel_state:.3e} "
        f"max_abs_out_err={(out.float().cpu() - ref_out.float()).abs().max().item():.3e}"
    )


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_recurrence_split_anywhere_reproduces_one_pass_at_prompt_plus_response(state_dtype):
    n = PROMPT + 76
    contract, args = _rec_case([n], state_dtype=state_dtype)
    full_out, full_state = _rec(contract, args)
    cuts = (*SPLIT_POINTS[::2], PROMPT, PROMPT + 1, n - 1)
    for cut in cuts:
        o1, mid = _rec(contract, _rec_slice(args, 0, cut, args[5]))
        o2, end = _rec(contract, _rec_slice(args, cut, n, mid))
        assert _same(torch.cat([o1, o2]), full_out), f"split at {cut}"
        assert _same(end, full_state), f"state after split at {cut}"
    # Prompt in one call, then decode one token at a time.
    o_prompt, bank = _rec(contract, _rec_slice(args, 0, PROMPT, args[5]))
    decode = []
    for t in range(PROMPT, n):
        o, bank = _rec(contract, _rec_slice(args, t, t + 1, bank))
        decode.append(o)
    assert _same(torch.cat([o_prompt, *decode]), full_out)
    assert _same(bank, full_state)


def test_recurrence_l1_prompt_then_response_chunks_equal_one_pass():
    contract, args = _rec_case([L1])
    full_out, full_state = _rec(contract, args)
    assert torch.isfinite(full_out.float()).all() and torch.isfinite(full_state).all()
    outs, bank = [], args[5]
    for lo in range(0, L1, PROMPT):
        o, bank = _rec(contract, _rec_slice(args, lo, lo + PROMPT, bank))
        outs.append(o)
    assert _same(torch.cat(outs), full_out)
    assert _same(bank, full_state)


def test_recurrence_batch_composition_slot_and_position_do_not_change_bits():
    contract, args = _rec_case([300], blocks=8)
    qkv, a, b, A_log, dt_bias, state, slots, _ = args
    alone_out, alone_state = _rec(contract, args)
    _, other = _rec_case([41, 77], blocks=8, seed=9)
    o_qkv, o_a, o_b = other[:3]
    packed = [
        torch.cat([o_qkv[:41], qkv, o_qkv[41:]]),
        torch.cat([o_a[:41], a, o_a[41:]]),
        torch.cat([o_b[:41], b, o_b[41:]]),
    ]
    bank = other[5].clone()
    bank[6] = state[slots[0]]
    out, new_bank = _rec(
        contract,
        [
            *packed,
            A_log,
            dt_bias,
            bank,
            torch.tensor([1, 6, 3], device=DEV),
            torch.tensor([0, 41, 341, 418]),
        ],
    )
    assert _same(out[41:341], alone_out)
    assert _same(new_bank[6], alone_state[slots[0]])
    # The other two sequences are unchanged by their neighbour.
    first, _ = _rec(
        contract,
        [
            o_qkv[:41],
            o_a[:41],
            o_b[:41],
            A_log,
            dt_bias,
            bank,
            torch.tensor([1], device=DEV),
            torch.tensor([0, 41]),
        ],
    )
    assert _same(out[:41], first)
