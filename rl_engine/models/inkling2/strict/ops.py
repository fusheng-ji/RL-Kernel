# SPDX-License-Identifier: Apache-2.0
"""Row-invariant operators of the INK-56 strict Inkling 2 model.

Every operator here gives each token row a result that depends only on that
row's inputs (plus, for the short convolution, the row's own causal history):
no split-K, no shape-dependent kernel choice, no reduction whose tree depends
on the number of rows. Reductions use the fixed pair tree of
``rl_engine.ops.norm.fixed_tree`` or explicit left folds; GEMMs use the pinned
64x64x32 FP32-accumulation Triton tile of ``det_gemm`` (inputs promoted to
FP32, no TF32). Arithmetic and cast points follow Miles' TorchTitan Inkling 2
model (``miles/backends/torchtitan_utils/models/inkling2``).
"""

from __future__ import annotations

import torch

from rl_engine.models.inkling2.norm_clip import inkling_l2_clip, inkling_rmsnorm
from rl_engine.ops.norm.fixed_tree import fixed_sum_last

from .weights import ControllerWeights

GEMM_KERNEL_ID = "rl_engine.triton.det_gemm_fp32[64x64x32,no-split-k,ieee]"


def gemm_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a @ b`` with FP32 accumulation; arbitrary strides, no operand copies."""
    import triton

    from rl_engine.backends.shared.triton.gemm.det_gemm import (
        _BLOCK_K,
        _BLOCK_M,
        _BLOCK_N,
        _det_gemm_fp32_kernel,
    )

    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"GEMM shape mismatch {tuple(a.shape)} @ {tuple(b.shape)}")
    if not a.is_cuda or a.device != b.device:
        raise RuntimeError("strict GEMM requires operands on one CUDA device")
    m, k = a.shape
    n = b.shape[1]
    c = torch.empty((m, n), device=a.device, dtype=torch.float32)
    if m == 0 or n == 0:
        return c
    grid = (triton.cdiv(m, _BLOCK_M), triton.cdiv(n, _BLOCK_N))
    _det_gemm_fp32_kernel[grid](
        a,
        b,
        c,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        BLOCK_M=_BLOCK_M,
        BLOCK_N=_BLOCK_N,
        BLOCK_K=_BLOCK_K,
        PROMOTE_INPUTS=True,
    )
    return c


class _DetMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        return gemm_fp32(a, b)

    @staticmethod
    def backward(ctx, grad):
        a, b = ctx.saved_tensors
        da = db = None
        if ctx.needs_input_grad[0]:
            da = gemm_fp32(grad, b.t()).to(a.dtype)
        if ctx.needs_input_grad[1]:
            db = gemm_fp32(a.t(), grad).to(b.dtype)
        return da, db


def det_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Differentiable ``a @ b`` with an FP32 result through the pinned GEMM tile."""
    return _DetMatmul.apply(a, b)


class _DetLinear(torch.autograd.Function):
    """``x @ w.T`` accumulated in FP32, one cast to ``out_dtype``."""

    @staticmethod
    def forward(ctx, x, weight, out_dtype):
        ctx.save_for_backward(x, weight)
        return gemm_fp32(x, weight.t()).to(out_dtype)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dx = gemm_fp32(grad, weight).to(x.dtype)
        if ctx.needs_input_grad[1]:
            dw = gemm_fp32(grad.t(), x).to(weight.dtype)
        return dx, dw, None


def det_linear(
    x: torch.Tensor, weight: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """BF16 linear (Miles ``F.linear`` / ``Linear``): FP32 accumulate, one cast."""
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError("strict linear expects BF16 input and weight")
    return _DetLinear.apply(x, weight, out_dtype)


def fold_last(values: torch.Tensor) -> torch.Tensor:
    """Left fold over a short last axis (route slots): ``((v0 + v1) + v2) + ...``."""
    acc = values[..., 0]
    for i in range(1, values.shape[-1]):
        acc = acc + values[..., i]
    return acc


def rmsnorm(x: torch.Tensor, weight: torch.Tensor | None, eps: float, out_dtype=torch.bfloat16):
    """``F.rms_norm(x.float(), weight.float(), eps).to(out_dtype)`` with the row Triton kernel."""
    return inkling_rmsnorm(x, weight, eps=eps, out_dtype=out_dtype)


def l2_clip(x, *, threshold: float, scale=None, output_scale=None) -> torch.Tensor:
    """Miles ``QKL2Clip``: FP32 scale, fixed-tree head norm, clip, cast; optional tau."""
    return inkling_l2_clip(x, threshold=threshold, scale=scale, output_scale=output_scale)


def relative_logits(r: torch.Tensor, proj: torch.Tensor) -> torch.Tensor:
    """``einsum('thd,de->the', r, proj.bf16)``: FP32 channel-order fold, one BF16 cast."""
    w = proj.to(r.dtype).float()
    rf = r.float()
    out = rf[..., 0:1] * w[0]
    for channel in range(1, w.shape[0]):
        out = out + rf[..., channel : channel + 1] * w[channel]
    return out.to(r.dtype)


def message_controller(
    destination: torch.Tensor, message: torch.Tensor, weights: ControllerWeights, eps: float
) -> torch.Tensor:
    """Miles ``MessageController``: ``(1 - tanh(forget)) * dst + tanh(gain) * msg`` in FP32."""
    pair = torch.stack((destination.float(), message.float()), dim=1)
    normalized = rmsnorm(pair, None, eps, out_dtype=torch.float32)
    hidden = det_linear(normalized.flatten(1).bfloat16(), weights.down)
    gain = det_linear(hidden, weights.gain).float()
    forget = det_linear(hidden, weights.forget).float()
    return (1.0 - torch.tanh(forget)) * destination.float() + torch.tanh(gain) * message.float()


def short_conv(
    x: torch.Tensor,
    history: torch.Tensor,
    positions: torch.Tensor,
    kernel: torch.Tensor,
    *,
    dynamic: torch.Tensor | None = None,
    heads: int = 1,
) -> torch.Tensor:
    """Miles ``ShortConv`` for packed rows with an explicit causal history.

    ``x`` is ``[N, C]``; ``history`` is ``[N, taps - 1, C]`` where slot
    ``lag - 1`` holds the input ``lag`` rows back in the same document (any
    finite value where ``positions < lag``: it is masked to zero exactly as
    Miles masks with ``positions >= lag``). Static kernels are
    ``[C, 1, taps]`` (tap ``taps - 1`` is the current row); dynamic ones are
    ``static_w [taps, C]`` plus per-token per-head ``dynamic [N, heads * taps]``.
    The residual tap starts the FP32 accumulator; lags are added newest first,
    then the result is scaled by ``(taps + 1) ** -0.5`` (``(2 taps + 1) ** -0.5``
    for dynamic) and cast once to the input dtype.
    """
    xf = x.float()
    if dynamic is None:
        taps = kernel.shape[-1]
        static = kernel.squeeze(1).to(x.dtype).float()
        scale = (taps + 1) ** -0.5
    else:
        taps = kernel.shape[0]
        static = kernel.float()
        coeff = dynamic.float().view(x.shape[0], heads, taps)
        head_dim = x.shape[-1] // heads
        scale = (2 * taps + 1) ** -0.5
    acc = xf
    for lag in range(taps):
        shifted = xf if lag == 0 else history[:, lag - 1].float()
        # Miles multiplies by the mask; a select gives the same value for finite
        # history and keeps stale engine rows (possibly NaN) out of the result.
        shifted = torch.where((positions >= lag).unsqueeze(-1), shifted, 0.0)
        if dynamic is None:
            tap = static[:, taps - 1 - lag]
        else:
            tap = static[lag] + coeff[:, :, lag].repeat_interleave(head_dim, dim=-1)
        acc = acc + shifted * tap
    return (acc * scale).to(x.dtype)


def route(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    top_k: int,
    route_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sigmoid top-k router; returns (expert ids [N, k] int64, route weights [N, k] FP32).

    Logits are a BF16 GEMM with an FP32 result (Miles ``HiMidLoLinear``).
    The bias only orders experts; ties keep the lower expert ID (stable
    descending sort). Selected unbiased scores are normalized by a left-fold
    sum plus 1e-20 and multiplied by ``route_scale``.
    """
    logits = det_linear(x, weight, out_dtype=torch.float32)
    scores = torch.sigmoid(logits)
    choice = scores.detach() + bias.float()
    ids = torch.argsort(choice, dim=-1, descending=True, stable=True)[:, :top_k]
    selected = scores.gather(1, ids)
    weights = selected / (fold_last(selected) + 1e-20).unsqueeze(-1) * route_scale
    return ids, weights


def softcapped_swiglu(gate_up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    """Miles ``SoftcappedSwiGLU`` on interleaved ``[..., 2F]`` rows (even = gate, odd = up)."""
    gate = gate_up[..., 0::2].float()
    up = gate_up[..., 1::2].float()
    capped_gate = gate_cap * torch.tanh(gate / gate_cap)
    capped_up = up_cap * torch.tanh(up / up_cap)
    return (capped_gate * torch.sigmoid(gate) * capped_up).to(gate_up.dtype)


def lm_head_logits(hidden: torch.Tensor, unembed: torch.Tensor, valid: int, cap: float):
    """FP32 logits over the valid vocabulary, then ``cap * tanh(x / cap)``."""
    raw = det_linear(hidden, unembed[:valid], out_dtype=torch.float32)
    return cap * torch.tanh(raw / cap)


def selected_logprob(capped_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Batch-invariant Triton selected-token log-softmax (temperature 1, ignore -100)."""
    from rl_engine.models.inkling2.lm_head_logprob import selected_logprob as _selected

    return _selected(capped_logits, targets)


__all__ = [
    "GEMM_KERNEL_ID",
    "det_linear",
    "det_matmul",
    "gemm_fp32",
    "fixed_sum_last",
    "fold_last",
    "l2_clip",
    "lm_head_logits",
    "message_controller",
    "relative_logits",
    "rmsnorm",
    "route",
    "selected_logprob",
    "short_conv",
    "softcapped_swiglu",
]
