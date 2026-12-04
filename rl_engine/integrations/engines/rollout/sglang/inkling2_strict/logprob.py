# SPDX-License-Identifier: Apache-2.0
"""Strict logits and returned logprobs for SGLang's Inkling2 logits path.

* ``StrictLogitsProcessor`` (class swapped onto the model's own
  ``Inkling2LogitsProcessor`` instance) computes logits with the strict head and
  replaces prefill ``input_token_logprobs`` with the strict selected-token values
  for exactly the rows and targets SGLang chose (``input_logprob_indices`` /
  ``extend_input_logprob_token_ids_gpu``).
* ``install_sampler_hook`` wraps ``Sampler.forward`` once per process: after
  SGLang samples, ``next_token_logprobs`` becomes the strict value of the token
  actually sampled. In eager mode the step's strict logits ride on the output
  object. A replayed decode CUDA graph returns a rebuilt output object, and graphs
  of different batch sizes share one logits buffer; there the hook copies the valid
  columns of the logits SGLang is about to sample from (the strict head's values,
  copied exactly into the padded buffer) before the sampler overwrites them.

Returned logprobs are the temperature-1 values (what the trainer recomputes);
a request with another temperature is rejected rather than reported differently.
"""

from collections.abc import Callable

import torch
from sglang.srt.layers.logits_processor import LogitsMetadata
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.inkling2 import Inkling2LogitsProcessor

HOOK = "rlk_strict_output_logprob"
_STRICT: dict = {}  # "head": the installed StrictHead, "replay_emit": readback for replays


class StrictHead:
    """The strict model's head, as the processor and the sampler hook use it.

    ``valid_logits(hidden)``: softcapped FP32 ``[T, valid vocab]``;
    ``selected(valid_logits, ids)``: FP32 ``[T]`` selected-token logprob at temperature 1,
    the function ``forward_full`` applies to the same logits; ``padded`` columns are what
    SGLang's sampler sees (``-inf`` past the valid vocabulary).
    """

    def __init__(
        self,
        valid_logits: Callable[[torch.Tensor], torch.Tensor],
        selected: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        padded: int,
        valid: int,
    ):
        self.valid_logits = valid_logits
        self.selected = selected
        self.padded = padded
        self.valid = valid

    def pad(self, valid: torch.Tensor) -> torch.Tensor:
        out = valid.new_full((valid.shape[0], self.padded), float("-inf"))
        out[:, : valid.shape[1]] = valid
        return out

    def selected_logprob(self, hidden: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        return self.selected(self.valid_logits(hidden), ids)


def _last_rows(forward_batch: ForwardBatch) -> torch.Tensor | None:
    mode = forward_batch.forward_mode
    if mode.is_decode():
        return None
    lens = torch.as_tensor(forward_batch.extend_seq_lens_cpu, dtype=torch.int64)
    return (torch.cumsum(lens, 0) - 1).to(forward_batch.input_ids.device)


class StrictLogitsProcessor(Inkling2LogitsProcessor):
    """The step's head runs once for the sampled rows: SGLang samples from these logits,
    and the sampler hook takes the returned logprob from the same logits. Only prefill
    requests that ask for input logprobs compute their extra rows separately."""

    rlk_head: StrictHead
    _rlk_sample: tuple[int, torch.Tensor] | None = None

    def _compute_lm_head(self, hidden_states, lm_head, embedding_bias=None, *, out=None):
        if embedding_bias is not None:
            raise RuntimeError("strict Inkling2 head has no embedding bias")
        sample = self._rlk_sample
        if sample is not None and sample[0] == hidden_states.shape[0]:
            logits = self.rlk_head.pad(sample[1])  # the sampled rows' logits, already computed
        else:
            logits = self.rlk_head.pad(self.rlk_head.valid_logits(hidden_states))
        if out is not None and out.shape == logits.shape and out.dtype == logits.dtype:
            out.copy_(logits)
            return out
        return logits

    def forward(
        self,
        input_ids,
        hidden_states,
        lm_head,
        logits_metadata,
        aux_hidden_states=None,
        hidden_states_before_norm=None,
    ):
        if not isinstance(logits_metadata, ForwardBatch):
            raise TypeError("strict Inkling2 expects the ForwardBatch")
        forward_batch = logits_metadata
        meta = LogitsMetadata.from_forward_batch(forward_batch)
        input_logprobs = meta.forward_mode.is_extend() and meta.extend_return_logprob
        last = _last_rows(forward_batch)
        sample_hidden = hidden_states if last is None else hidden_states[last]
        head = self.rlk_head
        valid = head.valid_logits(sample_hidden)
        # with input logprobs SGLang computes logits for other rows too: no reuse there
        self._rlk_sample = None if input_logprobs else (valid.shape[0], valid)
        try:
            output = super().forward(
                input_ids,
                hidden_states,
                lm_head,
                forward_batch,
                aux_hidden_states,
                hidden_states_before_norm,
            )
        finally:
            self._rlk_sample = None
        if input_logprobs:
            pruned, _, _, _, rows, _ = self._get_pruned_states(hidden_states, None, None, meta)
            targets = meta.extend_input_logprob_token_ids_gpu
            if rows is None or targets is None or rows.shape[0] != targets.shape[0]:
                raise RuntimeError("cannot align strict input logprobs with SGLang's rows")
            strict = head.selected_logprob(pruned[rows], targets)
            native = output.input_token_logprobs
            if native is not None and native.shape != strict.shape:
                raise RuntimeError("strict input logprobs disagree with SGLang's layout")
            output.input_token_logprobs = strict

        emit = getattr(self, "rlk_emit", None)

        def output_logprob(next_token_ids: torch.Tensor) -> torch.Tensor:
            ids = next_token_ids.to(torch.int64)
            # a replayed graph serves the first rows of the captured batch
            return head.selected(valid[: ids.shape[0]], ids)

        if emit is not None:  # captured: replays of this graph write their readback lines
            _STRICT["replay_emit"] = emit
        setattr(output, HOOK, output_logprob)
        return output


def swap_logits_processor(processor: Inkling2LogitsProcessor, head: StrictHead) -> None:
    if type(processor) is not Inkling2LogitsProcessor:
        raise TypeError(f"expected Inkling2LogitsProcessor, got {type(processor)}")
    if processor.do_tensor_parallel_all_gather or processor.do_tensor_parallel_all_gather_dp_attn:
        raise RuntimeError("strict Inkling2 head is TP1 only")
    processor.__class__ = StrictLogitsProcessor
    set_head(processor, head)


def set_head(processor: "StrictLogitsProcessor", head: StrictHead) -> None:
    processor.rlk_head = head
    _STRICT["head"] = head


_INSTALLED = False


def install_sampler_hook() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    from sglang.srt.layers.sampler import Sampler

    native_forward = Sampler.forward

    def forward(
        self,
        logits_output,
        sampling_info,
        return_logprob,
        top_logprobs_nums,
        token_ids_logprobs,
        positions,
        **kwargs,
    ):
        head = _STRICT.get("head")
        if head is None:  # no strict model in this process
            return native_forward(
                self,
                logits_output,
                sampling_info,
                return_logprob,
                top_logprobs_nums,
                token_ids_logprobs,
                positions,
                **kwargs,
            )
        if not sampling_info.is_all_greedy and bool((sampling_info.temperatures != 1).any()):
            raise RuntimeError("strict Inkling2 returns temperature-1 logprobs only")
        hook = getattr(logits_output, HOOK, None)
        replayed = None
        if hook is None:
            # a replayed graph: copy the strict logits before the sampler overwrites them
            if logits_output.next_token_logits is None:
                raise RuntimeError("strict Inkling2: no logits for this sampled step")
            replayed = logits_output.next_token_logits[:, : head.valid].clone()
        ids = native_forward(
            self,
            logits_output,
            sampling_info,
            return_logprob,
            top_logprobs_nums,
            token_ids_logprobs,
            positions,
            **kwargs,
        )
        if return_logprob:
            if hook is not None:
                logits_output.next_token_logprobs = hook(ids)
            else:
                logits_output.next_token_logprobs = head.selected(replayed, ids.to(torch.int64))
        if hook is None and _STRICT.get("replay_emit") is not None:
            _STRICT["replay_emit"](ids.shape[0])
        return ids

    Sampler.forward = forward
    _INSTALLED = True
