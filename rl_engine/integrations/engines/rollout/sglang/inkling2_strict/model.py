# SPDX-License-Identifier: Apache-2.0
"""SGLang ``EntryClass`` override for ``Inkling2LoopForConditionalGeneration``.

SGLang's registry keys model classes by ``__name__``, so the subclass keeps the
architecture name the checkpoint declares.

``passthrough``: the native SGLang model, unchanged (proves the package loads
with Miles' flags and is bitwise neutral).

``strict``: SGLang still builds, loads and updates its own parameters and owns
scheduling, paging and sampling; the forward runs the shared strict model
(``rl_engine.models.inkling2.strict``) on views of those parameters and of
SGLang's per-visit KV / conv-state slots, and the returned logprobs come from
the strict head (``logprob.py``). Decode CUDA graphs are switched off in this
mode (the reference kernels are not capturable yet).
"""

import json
import logging
import os

import torch
from sglang.srt.models.inkling2 import Inkling2LoopForConditionalGeneration as _NativeInkling2Loop

logger = logging.getLogger(__name__)
MODE_ENV = "RLK_INKLING2_SGLANG_MODE"
MODES = ("passthrough", "strict")
# optional: checkpoint dir; after every load the weight views are compared bitwise
VERIFY_ENV = "RLK_INKLING2_SGLANG_VERIFY_WEIGHTS"
# optional: directory for per-forward routing / evidence records
RECORD_ENV = "RLK_INKLING2_SGLANG_RECORD_DIR"
ATTENTION_ENV = "RLK_INKLING2_STRICT_ATTENTION"
MOE_ENV = "RLK_INKLING2_STRICT_MOE"


def selected_mode() -> str:
    mode = os.environ.get(MODE_ENV, "strict")
    if mode not in MODES:
        raise ValueError(f"{MODE_ENV} must be one of {MODES}, got {mode!r}")
    return mode


def _disable_decode_cuda_graph() -> None:
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.runtime_context import get_exec

    cfg = get_exec().graph.cuda_graph_config
    if cfg is None:
        return
    for phase in (cfg.decode, cfg.prefill):
        if phase.backend != Backend.DISABLED:
            phase.backend = Backend.DISABLED
    logger.info("strict Inkling2: decode and prefill CUDA graphs disabled")


def _checkpoint_config(config):
    """The served checkpoint's config.json (SGLang's config object may drop fields)."""
    from sglang.srt.runtime_context import get_model

    path = getattr(get_model(), "model_path", None) or getattr(config, "_name_or_path", "")
    if path and os.path.isfile(os.path.join(path, "config.json")):
        return path
    return config.to_dict()


class Inkling2LoopForConditionalGeneration(_NativeInkling2Loop):
    """Native SGLang model in ``passthrough`` mode; RL-Kernel strict forward in ``strict``."""

    def __init__(self, config, quant_config=None, prefix: str = ""):
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        self.rlk_mode = selected_mode()
        logger.info("RL-Kernel Inkling2 SGLang model package active, mode=%s", self.rlk_mode)
        self.rlk_strict = None
        self.rlk_loads = 0
        if self.rlk_mode == "strict":
            from rl_engine.models.inkling2.strict import StrictInkling2Config

            from .logprob import install_sampler_hook

            if self.visual is not None:
                raise RuntimeError(
                    "strict Inkling2 serves text only; start without --enable-multimodal"
                )
            self.rlk_config = StrictInkling2Config.from_hf(_checkpoint_config(config))
            if self.rlk_config.num_visits != config.text_config.num_layer_visits:
                raise RuntimeError("strict and SGLang visit schedules disagree")
            install_sampler_hook()
            _disable_decode_cuda_graph()

    # ------------------------------------------------------------------ weights
    def load_weights(self, weights):
        loaded = super().load_weights(weights)
        if self.rlk_mode == "strict":
            self._rlk_bind_weights()
        return loaded

    def _rlk_bind_weights(self) -> None:
        from rl_engine.models.inkling2.strict import StrictInkling2Model

        from .logprob import swap_logits_processor
        from .weights import SGLangWeightViews, strict_weights_from, verify_against_checkpoint

        views = SGLangWeightViews(self)
        strict_weights = strict_weights_from(self.rlk_config, lambda n: views.get("model.llm." + n))
        self.rlk_strict = StrictInkling2Model(
            strict_weights,
            attention_backend=os.environ.get(ATTENTION_ENV, "reference"),
            moe_backend=os.environ.get(MOE_ENV, "reference"),
        )
        self.rlk_loads += 1
        if self.rlk_loads == 1:
            swap_logits_processor(self.llm.logits_processor, self._rlk_head())
            if os.environ.get(VERIFY_ENV):
                report = verify_against_checkpoint(views, os.environ[VERIFY_ENV])
                logger.info("strict Inkling2 weight views vs checkpoint: %s", json.dumps(report))
                if report["mismatched"]:
                    raise RuntimeError(
                        f"weight views differ from the checkpoint: {report['mismatched'][:4]}"
                    )
        else:
            self.llm.logits_processor.rlk_head = self._rlk_head()

    def _rlk_head(self):
        from rl_engine.models.inkling2.strict.ops import lm_head_logits, selected_logprob

        from .logprob import StrictHead

        cfg, w = self.rlk_config, self.rlk_strict.weights
        padded = w.unembed.shape[0]

        def logits(hidden: torch.Tensor) -> torch.Tensor:
            valid = lm_head_logits(hidden, w.unembed, cfg.valid_vocab, cfg.logit_softcap)
            out = valid.new_full((valid.shape[0], padded), float("-inf"))
            out[:, : cfg.valid_vocab] = valid
            return out

        def logprob(hidden: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
            capped = lm_head_logits(hidden, w.unembed, cfg.valid_vocab, cfg.logit_softcap)
            return selected_logprob(capped, ids)

        return StrictHead(logits, logprob)

    # ------------------------------------------------------------------ forward
    def forward(self, input_ids, positions, forward_batch, input_embeds=None, **kwargs):
        from .inspect_batch import maybe_inspect

        maybe_inspect(forward_batch, self)
        if self.rlk_mode == "passthrough":
            return super().forward(input_ids, positions, forward_batch, input_embeds, **kwargs)
        return self._rlk_forward(input_ids, positions, forward_batch, input_embeds)

    @torch.no_grad()
    def _rlk_forward(self, input_ids, positions, forward_batch, input_embeds):
        from .cache import SGLangStrictCache
        from .recorder import record_forward

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("strict Inkling2 cannot run under CUDA graph capture")
        if input_embeds is not None or forward_batch.contains_mm_inputs():
            raise RuntimeError("strict Inkling2 serves token ids only")
        if self.rlk_strict is None:
            raise RuntimeError("strict Inkling2 has no weights bound")
        cache = SGLangStrictCache(forward_batch, self.text_config)
        # forward_cached checks that positions are prefix_len + 0, 1, ... per request
        out = self.rlk_strict.forward_cached(input_ids, positions, cache)
        record_forward(forward_batch, cache, out, os.environ.get(RECORD_ENV))
        return self.llm.logits_processor(input_ids, out.hidden, self.llm.lm_head, forward_batch)


EntryClass = [Inkling2LoopForConditionalGeneration]
