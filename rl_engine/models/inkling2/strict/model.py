# SPDX-License-Identifier: Apache-2.0
"""INK-56 strict Inkling 2 Mini text model: one forward for training and inference.

``forward_full`` runs a packed training sequence (positions restart at 0 at
every document, as in Miles). ``prefill_chunk`` and ``decode_step`` run
inference sequences against per-visit paged KV buffers and conv histories.
All three call the same ``_run`` with the same operators and reduction
order; they differ only in where K/V and conv history rows come from. Every
operator is row-invariant (see ``ops.py``, ``attention.py``, ``moe.py``), so
a token's selected logprob is bitwise the same in every mode, batch, packing
and chunking.

Semantics follow Miles' TorchTitan model (``Inkling2Model`` /
``Inkling2Block`` / ``Inkling2Attention``): 24 physical layers, 48 visits
(prelude 0-5, core 6-17 three times, coda 18-23); passes 2 and 3 restart from
the prelude state with the previous pass's last core block and final partial
as the message bank; Block Attention Residual mixing without query
pre-scaling; rank-64 message controllers; per-token sink and output gate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from rl_engine.models.inkling2.attn_res_mix import block_attention_residual
from rl_engine.models.inkling2.expert_merge import update_block_residual
from rl_engine.models.inkling2.sink_gate import apply_attention_sink_gate
from rl_engine.runtime.provenance.inkling2 import VisitEvidence, read_topology

from .attention import get_attention_backend
from .cache import StrictKVPool, StrictSequenceState
from .config import StrictInkling2Config, Visit
from .moe import get_moe_backend
from .ops import (
    GEMM_KERNEL_ID,
    det_linear,
    l2_clip,
    lm_head_logits,
    message_controller,
    relative_logits,
    rmsnorm,
    route,
    selected_logprob,
    short_conv,
)
from .weights import LayerWeights, StrictInkling2Weights

BACKEND_ID = "rl_engine.inkling2.strict"
_V_NORM_EPS = 1e-6
_LOGIT_ROWS = 1024


@dataclass
class _Layout:
    """Row layout of one call: packed rows grouped into contiguous segments."""

    seg: torch.Tensor  # [N] segment of each row
    pos: torch.Tensor  # [N] document position
    tau: torch.Tensor  # [N] FP32 full-attention log scaling
    hist_index: torch.Tensor  # [N, taps - 1] rows of cat(state, x) for lags 1..taps-1
    state_index: torch.Tensor  # [S, taps - 1] rows of cat(state, x) for the next state
    block_table: torch.Tensor  # [S, B] attention key table
    block_size: int
    num_segments: int
    slots: torch.Tensor | None = None  # [N] KV slots (inference)


@dataclass
class StrictForwardOutput:
    hidden: torch.Tensor  # [N, D] BF16 final-norm hidden
    routes: torch.Tensor  # [N, visits, top_k] expert IDs, selection order
    evidence: dict[str, Any]
    logprob: torch.Tensor | None = None  # [N] FP32 selected-token logprob
    logits: torch.Tensor | None = None  # [N, valid_vocab] FP32 capped logits
    trace: dict[str, Any] | None = None
    captures: dict[int, torch.Tensor] = field(default_factory=dict)


class _ForwardContext:
    def __init__(self, layout, states, trace, capture, evidence) -> None:
        self.layout: _Layout = layout
        self.evidence: VisitEvidence = evidence
        self.states: list[StrictSequenceState] | None = states
        self.trace = trace
        self.capture = capture
        self.routes: list[torch.Tensor] = []
        self.captures: dict[int, torch.Tensor] = {}


class StrictInkling2Model:
    """Framework-free strict Inkling 2 Mini text decoder."""

    def __init__(
        self,
        weights: StrictInkling2Weights,
        *,
        attention_backend: str = "reference",
        moe_backend: str = "reference",
    ) -> None:
        self.weights = weights
        self.config: StrictInkling2Config = weights.config
        self.device = weights.embed.device
        self.attention = get_attention_backend(attention_backend)
        self.moe = get_moe_backend(moe_backend)
        self.attention_backend = attention_backend
        self.moe_backend = moe_backend
        self.kernel_id = ";".join(
            (
                f"attention={self.attention.kernel_id}",  # type: ignore[attr-defined]
                f"moe={self.moe.kernel_id}",  # type: ignore[attr-defined]
                f"gemm={GEMM_KERNEL_ID}",
            )
        )
        self._topology = read_topology(self.device, {}, platform="cuda")

    # ------------------------------------------------------------------ layouts
    def _tau(self, pos: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        ratio = (pos + 1).float() / cfg.log_n_floor
        return 1.0 + cfg.log_alpha * torch.log(torch.clamp(ratio, min=1.0))

    def _history_index(self, seg, local, starts, lengths, num_segments):
        taps = self.config.sconv_kernel - 1
        n = seg.shape[0]
        lags = torch.arange(1, taps + 1, device=seg.device)
        back = local[:, None] - lags[None, :]
        rows = torch.arange(n, device=seg.device)
        from_x = num_segments * taps + rows[:, None] - lags[None, :]
        from_state = seg[:, None] * taps + taps + back
        hist_index = torch.where(back >= 0, from_x, from_state)
        q = torch.arange(taps, device=seg.device)
        ext = lengths[:, None] + q[None, :]  # index into [state; x] of each segment
        state_index = torch.where(
            ext < taps,
            torch.arange(num_segments, device=seg.device)[:, None] * taps + ext,
            num_segments * taps + starts[:, None] + ext - taps,
        )
        return hist_index, state_index

    def _full_layout(self, positions: torch.Tensor) -> _Layout:
        pos = positions.to(device=self.device, dtype=torch.long)
        n = pos.shape[0]
        if pos.ndim != 1 or n == 0 or int(pos[0]) != 0:
            raise ValueError("positions must be a nonempty 1-D packed sequence starting at 0")
        steps = pos[1:] - pos[:-1]
        if bool(((steps != 1) & (pos[1:] != 0)).any()):
            raise ValueError("positions must count 0, 1, 2, ... within each document")
        starts = torch.nonzero(pos == 0).flatten()
        lengths = torch.diff(starts, append=torch.tensor([n], device=self.device))
        seg = torch.cumsum((pos == 0).long(), 0) - 1
        width = int(lengths.max())
        table = (starts[:, None] + torch.arange(width, device=self.device)[None, :]).clamp(
            max=n - 1
        )
        hist_index, state_index = self._history_index(seg, pos, starts, lengths, len(starts))
        return _Layout(
            seg=seg,
            pos=pos,
            tau=self._tau(pos),
            hist_index=hist_index,
            state_index=state_index,
            block_table=table.to(torch.int32),
            block_size=1,
            num_segments=len(starts),
        )

    def _cache_layout(self, states: list[StrictSequenceState], counts: list[int]) -> _Layout:
        if not states or len(states) != len(counts) or min(counts) <= 0:
            raise ValueError("need one nonempty token chunk per sequence")
        pool = states[0].pool
        if any(state.pool is not pool for state in states):
            raise ValueError("all sequences of one call must share a KV pool")
        for state, count in zip(states, counts, strict=True):
            state.reserve(count)
        dev = self.device
        seg = torch.repeat_interleave(
            torch.arange(len(states), device=dev), torch.tensor(counts, device=dev)
        )
        local = torch.cat([torch.arange(c, device=dev) for c in counts])
        base = torch.tensor([s.length for s in states], device=dev)
        pos = base[seg] + local
        lengths = torch.tensor(counts, device=dev)
        starts = torch.cumsum(lengths, 0) - lengths
        width = max(len(s.pages) for s in states)
        table = torch.tensor(
            [s.pages + [s.pages[0]] * (width - len(s.pages)) for s in states],
            device=dev,
            dtype=torch.int32,
        )
        ps = pool.page_size
        slots = table[seg, pos // ps].long() * ps + pos % ps
        hist_index, state_index = self._history_index(seg, local, starts, lengths, len(states))
        return _Layout(
            seg=seg,
            pos=pos,
            tau=self._tau(pos),
            hist_index=hist_index,
            state_index=state_index,
            block_table=table,
            block_size=ps,
            num_segments=len(states),
            slots=slots,
        )

    # ------------------------------------------------------------- sub-blocks
    def _conv(self, ctx: _ForwardContext, visit: Visit, stream: str, x, kernel, **dyn):
        layout = ctx.layout
        taps = self.config.sconv_kernel - 1
        if ctx.states is None:
            state = x.new_zeros((layout.num_segments * taps, x.shape[-1]))
        else:
            state = torch.stack([s.conv[stream][visit.logical] for s in ctx.states])
            state = state.reshape(-1, x.shape[-1])
        ext = torch.cat((state, x))
        if ctx.states is not None:
            new_state = ext[layout.state_index]
            for i, s in enumerate(ctx.states):
                s.conv[stream][visit.logical].copy_(new_state[i])
        return short_conv(x, ext[layout.hist_index], layout.pos, kernel, **dyn)

    def _kv(self, ctx: _ForwardContext, visit: Visit, k, v):
        layout = ctx.layout
        if ctx.states is None:
            return k, v
        k_buf, v_buf = ctx.states[0].pool.kv_buffers(visit.logical)
        k_buf[layout.slots] = k
        v_buf[layout.slots] = v
        return k_buf, v_buf

    def _attention(self, ctx, visit: Visit, lw: LayerWeights, q_in, k_in, v_in):
        cfg, layout = self.config, ctx.layout
        n, H, Hkv, Dh = q_in.shape[0], cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        q = det_linear(q_in, lw.wq)
        k = det_linear(k_in, lw.wk)
        v = det_linear(v_in, lw.wv)
        r = det_linear(q_in, lw.wr)
        gate = det_linear(q_in, lw.gate)
        sinks = det_linear(q_in, lw.sink)
        if lw.is_local:
            k = self._conv(ctx, visit, "k", k, lw.k_sconv)
            v = self._conv(ctx, visit, "v", v, lw.v_sconv)
            tau = None
        else:
            assert lw.k_sconv_proj is not None and lw.v_sconv_proj is not None
            k_dyn = det_linear(k_in, lw.k_sconv_proj)
            v_dyn = det_linear(v_in, lw.v_sconv_proj)
            k = self._conv(ctx, visit, "k", k, lw.k_sconv, dynamic=k_dyn, heads=Hkv)
            v = self._conv(ctx, visit, "v", v, lw.v_sconv, dynamic=v_dyn, heads=Hkv)
            tau = layout.tau
        q = l2_clip(q.view(n, H, Dh), threshold=cfg.qk_clip, scale=lw.q_scale, output_scale=tau)
        k = l2_clip(k.view(n, Hkv, Dh), threshold=cfg.qk_clip)
        v = rmsnorm(v.view(n, Hkv, Dh), None, _V_NORM_EPS)
        r = l2_clip(
            r.view(n, H, cfg.d_rel), threshold=cfg.rel_clip, scale=lw.rel_scale, output_scale=tau
        )
        rel = relative_logits(r, lw.rel_proj)
        k_store, v_store = self._kv(ctx, visit, k, v)
        context, lse = self.attention(
            q,
            k_store,
            v_store,
            rel,
            layout.pos,
            layout.seg,
            layout.block_table,
            layout.block_size,
            window=cfg.window(lw.layer),
            scale=Dh**-0.5,
        )
        gated = apply_attention_sink_gate(context, lse, sinks, gate)
        out = det_linear(gated.reshape(n, -1).to(q_in.dtype), lw.wo)
        return self._conv(ctx, visit, "attn", out, lw.attn_sconv)

    def _moe(self, ctx, visit: Visit, lw: LayerWeights, x):
        cfg = self.config
        ids, weights = route(
            x, lw.router, lw.router_bias, top_k=cfg.top_k, route_scale=cfg.route_scale
        )
        ctx.routes.append(ids)
        y = self.moe(x, ids, weights, lw.w13, lw.w2, gate_cap=cfg.gate_cap, up_cap=cfg.up_cap)
        return self._conv(ctx, visit, "mlp", y, lw.mlp_sconv)

    def _loop_message(self, bank, core_index: int, stream: str):
        w = self.weights
        queries = w.loop_queries if stream in ("attn", "mlp") else w.loop_kv_queries
        return block_attention_residual(
            bank, None, queries[2 * core_index + int(stream in ("mlp", "v"))]
        )

    def _layer(self, ctx, visit: Visit, blocks, partial, messages):
        cfg = self.config
        lw = self.weights.layers[visit.physical]
        eps = cfg.norm_eps
        count = 1 if lw.is_local else 3
        if not blocks:
            streams = [partial] * count
        elif lw.is_local:
            streams = [block_attention_residual(blocks, partial, lw.attn_query)]
        else:
            assert lw.attn_query is not None
            streams = [
                block_attention_residual(blocks, partial, lw.attn_query[i]) for i in range(3)
            ]
        if messages is not None:
            bank, core_index = messages
            assert lw.controllers is not None
            if lw.is_local:
                streams = streams * 3
            streams = [
                message_controller(
                    stream, self._loop_message(bank, core_index, name), lw.controllers[name], eps
                )
                for name, stream in zip(("attn", "k", "v"), streams, strict=True)
            ]
        if lw.is_local and messages is None:
            q_in = k_in = v_in = rmsnorm(streams[0], lw.input_norms[0], eps)
        elif lw.is_local:
            q_in, k_in, v_in = (rmsnorm(s, lw.input_norms[0], eps) for s in streams)
        else:
            q_in, k_in, v_in = (
                rmsnorm(s, w, eps) for s, w in zip(streams, lw.input_norms, strict=True)
            )
        attention = self._attention(ctx, visit, lw, q_in, k_in, v_in)

        boundary = lw.layer % cfg.block_size == 0
        if boundary:
            mlp_input = block_attention_residual([*blocks, partial], attention, lw.mlp_query)
        else:
            mlp_input = block_attention_residual(
                blocks, partial, lw.mlp_query, partial_addend=attention
            )
        if messages is not None:
            bank, core_index = messages
            assert lw.controllers is not None
            mlp_input = message_controller(
                mlp_input, self._loop_message(bank, core_index, "mlp"), lw.controllers["mlp"], eps
            )
        mlp = self._moe(ctx, visit, lw, rmsnorm(mlp_input, lw.mlp_norm, eps))
        new_partial = update_block_residual(partial, attention, mlp, block_boundary=boundary)
        new_blocks = [*blocks, partial] if boundary else blocks
        self._record(ctx, visit, attention, mlp, new_partial)
        return new_blocks, new_partial

    def _record(self, ctx, visit: Visit, attention, mlp, partial) -> None:
        ctx.evidence.record(
            visit.logical,
            backend=BACKEND_ID,
            kernel=self.kernel_id,
            cache_slot=visit.logical,
            conv_slot=visit.logical,
            splits=1,
            fallback=None,
        )
        if ctx.capture:
            ctx.captures[visit.logical] = partial.detach().clone()
        if ctx.trace is not None:
            kernel = self.kernel_id
            ctx.trace.record(
                visit.logical, "attention", attention, backend=BACKEND_ID, kernel=kernel
            )
            ctx.trace.record(visit.logical, "mlp", mlp, backend=BACKEND_ID, kernel=kernel)
            ctx.trace.record(
                visit.logical, "routes", ctx.routes[-1], backend=BACKEND_ID, kernel=kernel
            )
            ctx.trace.record(visit.logical, "partial", partial, backend=BACKEND_ID, kernel=kernel)

    # ---------------------------------------------------------------- forward
    def _run(
        self,
        tokens: torch.Tensor,
        layout: _Layout,
        states: list[StrictSequenceState] | None,
        *,
        targets: torch.Tensor | None,
        return_logits: bool,
        trace: Any,
        capture: bool,
    ) -> StrictForwardOutput:
        cfg, w = self.config, self.weights
        ctx = _ForwardContext(layout, states, trace, capture, VisitEvidence(self._topology))
        tokens = tokens.to(device=self.device, dtype=torch.long)
        if bool(((tokens < 0) | (tokens >= cfg.vocab_size)).any()):
            raise ValueError("token id outside the embedding table")
        partial = rmsnorm(w.embed[tokens], w.embed_norm, cfg.norm_eps)
        blocks: list[torch.Tensor] = []
        visits = iter(cfg.visits())
        for _ in range(cfg.core_start):
            blocks, partial = self._layer(ctx, next(visits), blocks, partial, None)
        prelude_blocks, prelude_partial = list(blocks), partial
        for pass_index in range(cfg.num_passes):
            bank = None
            if pass_index:
                bank = [*blocks[len(prelude_blocks) + 1 :], partial]
                blocks, partial = list(prelude_blocks), prelude_partial
            for core_index in range(cfg.num_core):
                messages = None if bank is None else (bank, core_index)
                blocks, partial = self._layer(ctx, next(visits), blocks, partial, messages)
        for _ in range(cfg.core_end, cfg.num_layers):
            blocks, partial = self._layer(ctx, next(visits), blocks, partial, None)
        mixed = block_attention_residual(blocks, partial, w.output_query)
        hidden = rmsnorm(mixed, w.norm, cfg.norm_eps)

        logprob = logits = None
        if targets is not None or return_logits:
            logit_rows, logprob_rows = [], []
            for start in range(0, hidden.shape[0], _LOGIT_ROWS):
                chunk = lm_head_logits(
                    hidden[start : start + _LOGIT_ROWS],
                    w.unembed,
                    cfg.valid_vocab,
                    cfg.logit_softcap,
                )
                if targets is not None:
                    tgt = targets[start : start + _LOGIT_ROWS].to(self.device)
                    logprob_rows.append(selected_logprob(chunk, tgt))
                if return_logits:
                    logit_rows.append(chunk)
            logprob = torch.cat(logprob_rows) if targets is not None else None
            logits = torch.cat(logit_rows) if return_logits else None

        report = ctx.evidence.report()
        report["logical_visits"] = len(report["records"])
        if trace is not None and logprob is not None and bool(torch.isfinite(logprob).all()):
            trace.record_logprob(logprob.detach().float())
        return StrictForwardOutput(
            hidden=hidden,
            routes=torch.stack(ctx.routes, dim=1).to(torch.int32),
            evidence=report,
            logprob=logprob,
            logits=logits,
            trace=None if trace is None else trace.report(),
            captures=ctx.captures,
        )

    def forward_full(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        return_logits: bool = False,
        trace: Any = None,
        capture: bool = False,
    ) -> StrictForwardOutput:
        """Packed training forward; ``positions`` restart at 0 at every document.

        ``targets[i]`` is the token whose logprob row ``i`` scores (``-100``
        to skip). Autograd flows through every operator when enabled.
        """
        if tokens.shape != positions.shape or tokens.ndim != 1:
            raise ValueError("tokens and positions must be matching 1-D tensors")
        layout = self._full_layout(positions)
        return self._run(
            tokens,
            layout,
            None,
            targets=targets,
            return_logits=return_logits,
            trace=trace,
            capture=capture,
        )

    def new_sequence(self, pool: StrictKVPool) -> StrictSequenceState:
        return StrictSequenceState.new(pool)

    def prefill_chunk(
        self,
        states: list[StrictSequenceState],
        chunks: list[torch.Tensor],
        *,
        targets: list[torch.Tensor] | None = None,
        return_logits: bool = False,
        trace: Any = None,
        capture: bool = False,
    ) -> StrictForwardOutput:
        """Append one chunk of tokens to each sequence; rows follow ``states`` order."""
        if len(states) != len(chunks):
            raise ValueError("one token chunk per sequence")
        counts = [int(c.numel()) for c in chunks]
        layout = self._cache_layout(states, counts)
        with torch.no_grad():
            out = self._run(
                torch.cat([c.reshape(-1) for c in chunks]),
                layout,
                states,
                targets=None if targets is None else torch.cat([t.reshape(-1) for t in targets]),
                return_logits=return_logits,
                trace=trace,
                capture=capture,
            )
        for state, count in zip(states, counts, strict=True):
            state.length += count
        return out

    def decode_step(
        self,
        states: list[StrictSequenceState],
        tokens: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        return_logits: bool = False,
        trace: Any = None,
        capture: bool = False,
    ) -> StrictForwardOutput:
        """One new token per sequence (same path as a one-token prefill chunk)."""
        tokens = tokens.reshape(-1)
        if tokens.numel() != len(states):
            raise ValueError("one decode token per sequence")
        return self.prefill_chunk(
            states,
            list(tokens.split(1)),
            targets=None if targets is None else list(targets.reshape(-1).split(1)),
            return_logits=return_logits,
            trace=trace,
            capture=capture,
        )
