# SPDX-License-Identifier: Apache-2.0
"""Strict logits and returned logprobs for SGLang's Inkling2 logits path.

* ``StrictLogitsProcessor`` (class swapped onto the model's own
  ``Inkling2LogitsProcessor`` instance) computes logits with the strict head and
  replaces prefill ``input_token_logprobs`` with the strict selected-token values
  for exactly the rows and targets SGLang chose (``input_logprob_indices`` /
  ``extend_input_logprob_token_ids_gpu``).
* ``install_sampler_hook`` wraps ``Sampler.forward`` once per process: after
  SGLang samples, if the step's ``LogitsProcessorOutput`` carries a strict hook,
  ``next_token_logprobs`` becomes the strict value of the token actually sampled.
  Other models' outputs carry no hook and are untouched.

Returned logprobs are the temperature-1 values (what the trainer recomputes);
a request with another temperature is rejected rather than reported differently.
"""

from collections.abc import Callable

import torch
from sglang.srt.layers.logits_processor import LogitsMetadata
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.inkling2 import Inkling2LogitsProcessor

HOOK = "rlk_strict_output_logprob"


class StrictHead:
    """What the processor needs from the strict model's head."""

    def __init__(
        self,
        logits: Callable[[torch.Tensor], torch.Tensor],
        selected_logprob: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ):
        self.logits = logits  # hidden [T, H] bf16 -> fp32 [T, padded vocab], softcapped
        self.selected_logprob = selected_logprob  # (hidden [T, H], ids [T]) -> fp32 [T]


def _last_rows(forward_batch: ForwardBatch) -> torch.Tensor | None:
    mode = forward_batch.forward_mode
    if mode.is_decode():
        return None
    lens = torch.as_tensor(forward_batch.extend_seq_lens_cpu, dtype=torch.int64)
    return (torch.cumsum(lens, 0) - 1).to(forward_batch.input_ids.device)


class StrictLogitsProcessor(Inkling2LogitsProcessor):
    rlk_head: StrictHead

    def _compute_lm_head(self, hidden_states, lm_head, embedding_bias=None, *, out=None):
        if embedding_bias is not None:
            raise RuntimeError("strict Inkling2 head has no embedding bias")
        logits = self.rlk_head.logits(hidden_states)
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
        output = super().forward(
            input_ids,
            hidden_states,
            lm_head,
            forward_batch,
            aux_hidden_states,
            hidden_states_before_norm,
        )
        meta = LogitsMetadata.from_forward_batch(forward_batch)
        if meta.forward_mode.is_extend() and meta.extend_return_logprob:
            pruned, _, _, _, rows, _ = self._get_pruned_states(hidden_states, None, None, meta)
            targets = meta.extend_input_logprob_token_ids_gpu
            if rows is None or targets is None or rows.shape[0] != targets.shape[0]:
                raise RuntimeError("cannot align strict input logprobs with SGLang's rows")
            strict = self.rlk_head.selected_logprob(pruned[rows], targets)
            native = output.input_token_logprobs
            if native is not None and native.shape != strict.shape:
                raise RuntimeError("strict input logprobs disagree with SGLang's layout")
            output.input_token_logprobs = strict
        last = _last_rows(forward_batch)
        sample_hidden = hidden_states if last is None else hidden_states[last]
        head = self.rlk_head

        def output_logprob(next_token_ids: torch.Tensor) -> torch.Tensor:
            return head.selected_logprob(sample_hidden, next_token_ids.to(torch.int64))

        setattr(output, HOOK, output_logprob)
        return output


def swap_logits_processor(processor: Inkling2LogitsProcessor, head: StrictHead) -> None:
    if type(processor) is not Inkling2LogitsProcessor:
        raise TypeError(f"expected Inkling2LogitsProcessor, got {type(processor)}")
    if processor.do_tensor_parallel_all_gather or processor.do_tensor_parallel_all_gather_dp_attn:
        raise RuntimeError("strict Inkling2 head is TP1 only")
    processor.__class__ = StrictLogitsProcessor
    processor.rlk_head = head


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
        hook = getattr(logits_output, HOOK, None)
        if hook is not None:
            temps = sampling_info.temperatures
            if not sampling_info.is_all_greedy and bool((temps != 1).any()):
                raise RuntimeError("strict Inkling2 returns temperature-1 logprobs only")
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
        if hook is not None and return_logprob:
            logits_output.next_token_logprobs = hook(ids)
        return ids

    Sampler.forward = forward
    _INSTALLED = True
