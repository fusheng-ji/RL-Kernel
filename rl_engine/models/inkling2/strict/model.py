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

``mutation`` (diagnostics only, INK-43..53 ablations): every operator call goes
through ``ctx.call(site, visit, fn, *args, **kwargs)``. With ``mutation=None``
that is exactly ``fn(*args, **kwargs)``; otherwise ``mutation(site, visit, fn,
*args, **kwargs)`` runs instead and may change arguments, the function or the
result. ``visit`` is the logical visit (``None`` for the output mix and the LM
head). An optional ``mutation.pass_order`` (distinct pass indices) executes the
core passes in another order or count. A mutated forward records every visit
with ``fallback="diagnostic_mutation"`` and ``evidence["mutated"] = True``, so
it can never pass as ``fallback_free`` strict evidence.
Sites: ``visit`` (one whole ``_layer``), ``attn_res.input.{i}``,
``attn_res.mlp``, ``attn_res.message.{attn,k,v,mlp}``, ``attn_res.output``,
``message_controller.{attn,k,v,mlp}``, ``linear.{wq,wk,wv,wr,gate,sink,
k_sconv_proj,v_sconv_proj,wo}``, ``conv_history.{k,v,attn,mlp}``,
``short_conv.{k,v,attn,mlp}``, ``l2_clip.{q,k,r}``, ``rmsnorm.v``,
``relative_logits``, ``attention``, ``sink_gate``, ``route``, ``moe``,
``block_residual``, ``lm_head``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import torch

# Fused Triton kernels of ink56-ops-kernels, forward bit-identical to the eager references.
from rl_engine.models.inkling2.attn_res_mix import (
    block_attention_residual_strict as block_attention_residual,
)
from rl_engine.models.inkling2.expert_merge import (
    update_block_residual_strict as update_block_residual,
)
from rl_engine.models.inkling2.sink_gate import (
    apply_attention_sink_gate_strict as apply_attention_sink_gate,
)
from rl_engine.runtime.provenance.inkling2 import VisitEvidence, read_topology

from .attention import get_attention_backend
from .cache import PagedSequenceCache, StrictCache, StrictKVPool, StrictSequenceState
from .config import StrictInkling2Config, Visit
from .layout import StrictLayout, cached_layout, conv_history, debug_checks, full_layout
from .moe import get_moe_backend
from .ops import (
    det_linear,
    gemm_kernel_id,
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
MUTATION_FALLBACK = "diagnostic_mutation"
_LOGIT_ROWS = 1024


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
    def __init__(self, layout, cache, trace, capture, recorder, evidence, mutation=None) -> None:
        self.layout: StrictLayout = layout
        self.cache: StrictCache | None = cache
        self.evidence: VisitEvidence = evidence
        self.trace = trace
        self.capture = capture
        self.recorder = recorder
        self.routes: list[torch.Tensor] = []
        self.captures: dict[int, torch.Tensor] = {}
        self.slots: dict[int, tuple[torch.Tensor, int, torch.Tensor]] = {}
        self.mutation = mutation

    def call(self, site: str, visit: int | None, fn: Callable[..., Any], *args, **kwargs):
        """Run ``fn`` at a named site; a mutation may replace the call (diagnostics only)."""
        if self.mutation is None:
            return fn(*args, **kwargs)
        return self.mutation(site, visit, fn, *args, **kwargs)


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
        self._kernel_prefix = ";".join(
            (
                f"attention={self.attention.kernel_id}",  # type: ignore[attr-defined]
                f"moe={self.moe.kernel_id}",  # type: ignore[attr-defined]
            )
        )
        self._topology = read_topology(self.device, {}, platform="cuda")

    @property
    def kernel_id(self) -> str:
        """Backends in use; the dense GEMM part follows RL_KERNEL_INKLING2_GEMM_BACKEND."""
        return f"{self._kernel_prefix};gemm={gemm_kernel_id()}"

    # ------------------------------------------------------------- sub-blocks
    def _conv(self, ctx: _ForwardContext, visit: Visit, stream: str, x, kernel, **dyn):
        layout, cache = ctx.layout, ctx.cache
        state = None if cache is None else cache.conv_state(visit.logical, stream)
        history, new_state = ctx.call(
            f"conv_history.{stream}", visit.logical, conv_history, x, layout, state
        )
        if cache is not None:
            cache.set_conv_state(
                visit.logical, stream, new_state.view(layout.num_segments, layout.taps, -1)
            )
        return ctx.call(
            f"short_conv.{stream}", visit.logical, short_conv, x, history, layout.pos, kernel, **dyn
        )

    def _kv(self, ctx: _ForwardContext, visit: Visit, k, v):
        layout, cache = ctx.layout, ctx.cache
        if cache is None:
            assert layout.block_table is not None
            return k, v, layout.block_table, layout.block_size
        table, block = cache.block_table(visit.logical)
        # Visits share one or two tables (full / local): compute their slots once per forward.
        # Keyed on the table object itself (kept alive in the entry), never on an address.
        hit = ctx.slots.get(id(table))
        if hit is not None and hit[0] is table and hit[1] == block:
            slots = hit[2]
        else:
            slots = table[layout.seg, layout.pos // block].long() * block + layout.pos % block
            ctx.slots[id(table)] = (table, block, slots)
        k_buf, v_buf = cache.kv_buffers(visit.logical)
        k_buf[slots] = k
        v_buf[slots] = v
        return k_buf, v_buf, table, block

    def _attention(self, ctx, visit: Visit, lw: LayerWeights, q_in, k_in, v_in):
        cfg, layout = self.config, ctx.layout
        n, H, Hkv, Dh = q_in.shape[0], cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        j = visit.logical

        def linear(name, x, weight):
            return ctx.call(f"linear.{name}", j, det_linear, x, weight)

        q = linear("wq", q_in, lw.wq)
        k = linear("wk", k_in, lw.wk)
        v = linear("wv", v_in, lw.wv)
        r = linear("wr", q_in, lw.wr)
        gate = linear("gate", q_in, lw.gate)
        sinks = linear("sink", q_in, lw.sink)
        if lw.is_local:
            k = self._conv(ctx, visit, "k", k, lw.k_sconv)
            v = self._conv(ctx, visit, "v", v, lw.v_sconv)
            tau = None
        else:
            assert lw.k_sconv_proj is not None and lw.v_sconv_proj is not None
            k_dyn = linear("k_sconv_proj", k_in, lw.k_sconv_proj)
            v_dyn = linear("v_sconv_proj", v_in, lw.v_sconv_proj)
            k = self._conv(ctx, visit, "k", k, lw.k_sconv, dynamic=k_dyn, heads=Hkv)
            v = self._conv(ctx, visit, "v", v, lw.v_sconv, dynamic=v_dyn, heads=Hkv)
            tau = layout.tau
        q = ctx.call(
            "l2_clip.q",
            j,
            l2_clip,
            q.view(n, H, Dh),
            threshold=cfg.qk_clip,
            scale=lw.q_scale,
            output_scale=tau,
        )
        k = ctx.call("l2_clip.k", j, l2_clip, k.view(n, Hkv, Dh), threshold=cfg.qk_clip)
        v = ctx.call("rmsnorm.v", j, rmsnorm, v.view(n, Hkv, Dh), None, _V_NORM_EPS)
        r = ctx.call(
            "l2_clip.r",
            j,
            l2_clip,
            r.view(n, H, cfg.d_rel),
            threshold=cfg.rel_clip,
            scale=lw.rel_scale,
            output_scale=tau,
        )
        rel = ctx.call("relative_logits", j, relative_logits, r, lw.rel_proj)
        k_store, v_store, table, block = self._kv(ctx, visit, k, v)
        context, lse = ctx.call(
            "attention",
            j,
            self.attention,
            q,
            k_store,
            v_store,
            rel,
            layout.pos,
            layout.seg,
            table,
            block,
            window=cfg.window(lw.layer),
            scale=Dh**-0.5,
        )
        gated = ctx.call("sink_gate", j, apply_attention_sink_gate, context, lse, sinks, gate)
        out = linear("wo", gated.reshape(n, -1).to(q_in.dtype), lw.wo)
        return self._conv(ctx, visit, "attn", out, lw.attn_sconv)

    def _moe(self, ctx, visit: Visit, lw: LayerWeights, x):
        cfg = self.config
        j = visit.logical
        ids, weights = ctx.call(
            "route",
            j,
            route,
            x,
            lw.router,
            lw.router_bias,
            top_k=cfg.top_k,
            route_scale=cfg.route_scale,
        )
        ctx.routes.append(ids)
        if ctx.recorder is not None:
            ctx.recorder.route(visit.logical, ids)
        y = ctx.call(
            "moe",
            j,
            self.moe,
            x,
            ids,
            weights,
            lw.w13,
            lw.w2,
            gate_cap=cfg.gate_cap,
            up_cap=cfg.up_cap,
        )
        return self._conv(ctx, visit, "mlp", y, lw.mlp_sconv)

    def _loop_message(self, ctx, visit: int, bank, core_index: int, stream: str):
        w = self.weights
        queries = w.loop_queries if stream in ("attn", "mlp") else w.loop_kv_queries
        return ctx.call(
            f"attn_res.message.{stream}",
            visit,
            block_attention_residual,
            bank,
            None,
            queries[2 * core_index + int(stream in ("mlp", "v"))],
        )

    def _layer(self, ctx, visit: Visit, blocks, partial, messages):
        cfg = self.config
        lw = self.weights.layers[visit.physical]
        eps = cfg.norm_eps
        j = visit.logical
        count = 1 if lw.is_local else 3
        if not blocks:
            streams = [partial] * count
        elif lw.is_local:
            streams = [
                ctx.call(
                    "attn_res.input.0",
                    j,
                    block_attention_residual,
                    blocks,
                    partial,
                    lw.attn_query,
                )
            ]
        else:
            assert lw.attn_query is not None
            streams = [
                ctx.call(
                    f"attn_res.input.{i}",
                    j,
                    block_attention_residual,
                    blocks,
                    partial,
                    lw.attn_query[i],
                )
                for i in range(3)
            ]
        if messages is not None:
            bank, core_index = messages
            assert lw.controllers is not None
            if lw.is_local:
                streams = streams * 3
            streams = [
                ctx.call(
                    f"message_controller.{name}",
                    j,
                    message_controller,
                    stream,
                    self._loop_message(ctx, j, bank, core_index, name),
                    lw.controllers[name],
                    eps,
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
            mlp_input = ctx.call(
                "attn_res.mlp",
                j,
                block_attention_residual,
                [*blocks, partial],
                attention,
                lw.mlp_query,
            )
        else:
            mlp_input = ctx.call(
                "attn_res.mlp",
                j,
                block_attention_residual,
                blocks,
                partial,
                lw.mlp_query,
                partial_addend=attention,
            )
        if messages is not None:
            bank, core_index = messages
            assert lw.controllers is not None
            mlp_input = ctx.call(
                "message_controller.mlp",
                j,
                message_controller,
                mlp_input,
                self._loop_message(ctx, j, bank, core_index, "mlp"),
                lw.controllers["mlp"],
                eps,
            )
        mlp = self._moe(ctx, visit, lw, rmsnorm(mlp_input, lw.mlp_norm, eps))
        new_partial = ctx.call(
            "block_residual",
            j,
            update_block_residual,
            partial,
            attention,
            mlp,
            block_boundary=boundary,
        )
        new_blocks = [*blocks, partial] if boundary else blocks
        self._record(ctx, visit, attention, mlp, new_partial)
        return new_blocks, new_partial

    def _record(self, ctx, visit: Visit, attention, mlp, partial) -> None:
        fields = dict(
            backend=BACKEND_ID,
            kernel=self.kernel_id,
            cache_slot=visit.logical,
            conv_slot=visit.logical,
            splits=1,
            # A mutated (ablation) forward is never strict evidence.
            fallback=None if ctx.mutation is None else MUTATION_FALLBACK,
        )
        ctx.evidence.record(visit.logical, **fields)
        if ctx.recorder is not None:
            ctx.recorder.visit(visit.logical, **fields)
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
        layout: StrictLayout,
        cache: StrictCache | None,
        *,
        targets: torch.Tensor | None,
        return_logits: bool,
        trace: Any,
        capture: bool,
        recorder: Any,
        mutation: Any = None,
    ) -> StrictForwardOutput:
        cfg, w = self.config, self.weights
        evidence = VisitEvidence(self._topology)
        ctx = _ForwardContext(layout, cache, trace, capture, recorder, evidence, mutation)
        tokens = tokens.to(device=self.device, dtype=torch.long)
        if debug_checks() and bool(((tokens < 0) | (tokens >= cfg.vocab_size)).any()):
            raise ValueError("token id outside the embedding table")
        partial = rmsnorm(w.embed[tokens], w.embed_norm, cfg.norm_eps)
        blocks: list[torch.Tensor] = []
        visits = cfg.visits()
        core = cfg.core_start
        prelude, coda = visits[:core], visits[core + cfg.num_passes * cfg.num_core :]
        passes = [
            visits[core + p * cfg.num_core : core + (p + 1) * cfg.num_core]
            for p in range(cfg.num_passes)
        ]
        # Diagnostics only: an ablation may execute the core passes in another
        # order or count. Visits keep their logical IDs; the default is 0, 1, 2.
        order = tuple(getattr(mutation, "pass_order", None) or range(cfg.num_passes))
        if len(set(order)) != len(order) or not all(0 <= p < cfg.num_passes for p in order):
            raise ValueError(f"pass_order must be distinct pass indices, got {order}")

        def layer(visit, blocks, partial, messages):
            return ctx.call(
                "visit", visit.logical, self._layer, ctx, visit, blocks, partial, messages
            )

        for visit in prelude:
            blocks, partial = layer(visit, blocks, partial, None)
        prelude_blocks, prelude_partial = list(blocks), partial
        for slot, pass_index in enumerate(order):
            bank = None
            if slot:
                bank = [*blocks[len(prelude_blocks) + 1 :], partial]
                blocks, partial = list(prelude_blocks), prelude_partial
            for core_index, visit in enumerate(passes[pass_index]):
                messages = None if bank is None else (bank, core_index)
                blocks, partial = layer(visit, blocks, partial, messages)
        for visit in coda:
            blocks, partial = layer(visit, blocks, partial, None)
        mixed = ctx.call(
            "attn_res.output", None, block_attention_residual, blocks, partial, w.output_query
        )
        hidden = rmsnorm(mixed, w.norm, cfg.norm_eps)

        logprob = logits = None
        if targets is not None:
            logprob = self.selected_logprob(hidden, targets, mutation=mutation)
        if return_logits:
            logits = self.logits(hidden, mutation=mutation)

        report = ctx.evidence.report()
        report["logical_visits"] = len(report["records"])
        report["mutated"] = mutation is not None
        if trace is not None and logprob is not None and bool(torch.isfinite(logprob).all()):
            # Tracing is synchronous diagnostics anyway.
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

    def _lm_head(self, hidden: torch.Tensor, mutation: Any) -> torch.Tensor:
        cfg, w = self.config, self.weights
        args = (hidden, w.unembed, cfg.valid_vocab, cfg.logit_softcap)
        if mutation is None:
            return lm_head_logits(*args)
        return mutation("lm_head", None, lm_head_logits, *args)

    def logits(self, hidden: torch.Tensor, *, mutation: Any = None) -> torch.Tensor:
        """Softcapped FP32 logits over the valid vocabulary, [N, valid_vocab]."""
        rows = [
            self._lm_head(hidden[i : i + _LOGIT_ROWS], mutation)
            for i in range(0, hidden.shape[0], _LOGIT_ROWS)
        ]
        return torch.cat(rows)

    def selected_logprob(
        self, hidden: torch.Tensor, targets: torch.Tensor, *, mutation: Any = None
    ) -> torch.Tensor:
        """FP32 selected-token logprob at temperature 1 (``-100`` rows return 0)."""
        targets = targets.to(self.device)
        rows = []
        for i in range(0, hidden.shape[0], _LOGIT_ROWS):
            chunk = self._lm_head(hidden[i : i + _LOGIT_ROWS], mutation)
            rows.append(selected_logprob(chunk, targets[i : i + _LOGIT_ROWS]))
        return torch.cat(rows)

    def full_layout(
        self, positions: torch.Tensor, cu_seqlens: torch.Tensor | None = None
    ) -> StrictLayout:
        cfg = self.config
        return full_layout(
            positions.to(self.device),
            cu_seqlens=cu_seqlens,
            sconv_kernel=cfg.sconv_kernel,
            log_n_floor=cfg.log_n_floor,
            log_alpha=cfg.log_alpha,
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
        recorder: Any = None,
        mutation: Any = None,
        cu_seqlens: torch.Tensor | None = None,
    ) -> StrictForwardOutput:
        """Packed training forward; ``positions`` restart at 0 at every document.

        ``targets[i]`` is the token whose logprob row ``i`` scores (``-100``
        to skip). Autograd flows through every operator when enabled. Passing
        ``cu_seqlens`` (document boundaries on the device) avoids the host sync
        that finds them from ``positions``.
        """
        if tokens.shape != positions.shape or tokens.ndim != 1:
            raise ValueError("tokens and positions must be matching 1-D tensors")
        return self._run(
            tokens,
            self.full_layout(positions, cu_seqlens),
            None,
            targets=targets,
            return_logits=return_logits,
            trace=trace,
            capture=capture,
            recorder=recorder,
            mutation=mutation,
        )

    def forward_cached(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None,
        cache: StrictCache,
        *,
        targets: torch.Tensor | None = None,
        return_logits: bool = False,
        trace: Any = None,
        capture: bool = False,
        recorder: Any = None,
        mutation: Any = None,
    ) -> StrictForwardOutput:
        """Inference forward of new rows (prefill chunks and decode) against ``cache``.

        Rows follow ``cache.segments``; ``positions`` (optional) must equal
        ``prefix_len + 0, 1, ...`` per segment. No autograd.
        """
        cfg = self.config
        layout = cached_layout(
            cache.segments,
            device=self.device,
            sconv_kernel=cfg.sconv_kernel,
            log_n_floor=cfg.log_n_floor,
            log_alpha=cfg.log_alpha,
        )
        if tokens.numel() != layout.pos.numel():
            raise ValueError("token count does not match cache segments")
        if (
            debug_checks()
            and positions is not None
            and not torch.equal(positions.to(self.device).long(), layout.pos)
        ):
            raise ValueError("positions disagree with cache segments")
        with torch.no_grad():
            return self._run(
                tokens.reshape(-1),
                layout,
                cache,
                targets=None if targets is None else targets.reshape(-1),
                return_logits=return_logits,
                trace=trace,
                capture=capture,
                recorder=recorder,
                mutation=mutation,
            )

    def new_sequence(self, pool: StrictKVPool) -> StrictSequenceState:
        return StrictSequenceState.new(pool)

    def prefill_chunk(
        self,
        states: list[StrictSequenceState],
        chunks: list[torch.Tensor],
        *,
        targets: list[torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> StrictForwardOutput:
        """Append one chunk of tokens to each sequence; rows follow ``states`` order."""
        if len(states) != len(chunks):
            raise ValueError("one token chunk per sequence")
        cache = PagedSequenceCache(states, [int(c.numel()) for c in chunks])
        out = self.forward_cached(
            torch.cat([c.reshape(-1) for c in chunks]),
            None,
            cache,
            targets=None if targets is None else torch.cat([t.reshape(-1) for t in targets]),
            **kwargs,
        )
        cache.commit()
        return out

    def decode_step(
        self,
        states: list[StrictSequenceState],
        tokens: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> StrictForwardOutput:
        """One new token per sequence (the same path as a one-token prefill chunk)."""
        tokens = tokens.reshape(-1)
        if tokens.numel() != len(states):
            raise ValueError("one decode token per sequence")
        return self.prefill_chunk(
            states,
            list(tokens.split(1)),
            targets=None if targets is None else list(targets.reshape(-1).split(1)),
            **kwargs,
        )
