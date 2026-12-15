# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""AReaL Megatron numerics backend for the #872 task 25 vLLM R3 handoff (H3).

Selected with ``actor.megatron.numerics_backend=t25_r3_backend:make`` (this directory on
``PYTHONPATH``). Same in both H3 arms except for the strict binding:

* ``configure``: records the router knobs Megatron got from the checkpoint, then sets
  ``moe_aux_loss_coeff = 0`` and ``moe_z_loss_coeff = None`` (the strict binding refuses aux
  losses; both arms train without them so they differ only in the MoE layer). With
  ``RL_KERNEL_MEGATRON_STRICT_MOE=1`` it installs the strict Megatron MoE layer
  (``patch_megatron_moe_strict``) before the model is built.
* ``on_model_built``: a forward pre-hook on every ``MoELayer``. When the layer's
  ``RouterReplay`` action is ``REPLAY_FORWARD`` (R3 set rollout routes for this micro-batch),
  the hook computes the layer's own route on the training hidden states (strict arm: the
  strict router, ``strict_router_logits`` + ``reference_route``; native arm: FP32 logits,
  top-k) and counts rows whose top-k id set equals the replayed one. The replay itself is not
  changed. This is a diagnostic: rollout and training run different attention and norms, so
  the layer inputs, and with them some routes, differ in both arms.
* writes ``$T25_R3_PROBE_DIR/megatron-rank<R>.json`` every 16 replayed layer calls, every
  256 MoE layer calls of any kind (so an R3-off run, which never replays, also records its calls)
  and at exit:
  per layer ``calls`` by RouterReplay action, ``replay_calls``, ``rows``, ``rows_equal`` and
  ``row_mismatch`` (target rows != hidden rows); the config record; and in the strict arm the
  operator's provenance (``bound_layers``, ``replayed_calls``, ``recorded_calls``).
"""

from __future__ import annotations

import atexit
import functools
import json
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import torch

KNOBS = (
    "num_moe_experts",
    "moe_router_topk",
    "moe_router_pre_softmax",
    "moe_router_score_function",
    "moe_router_dtype",
    "moe_router_load_balancing_type",
    "moe_aux_loss_coeff",
    "moe_z_loss_coeff",
    "moe_grouped_gemm",
    "moe_token_dispatcher_type",
    "moe_ffn_hidden_size",
    "hidden_size",
    "num_layers",
    "tensor_model_parallel_size",
    "pipeline_model_parallel_size",
    "expert_model_parallel_size",
    "expert_tensor_parallel_size",
    "untie_embeddings_and_output_weights",
    "share_embeddings_and_output_weights",
)
DUMP_EVERY = 16
FORWARD_DUMP_EVERY = 256


def _strict() -> bool:
    return os.environ.get("RL_KERNEL_MEGATRON_STRICT_MOE", "").strip() in {"1", "true", "True"}


def _rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return int(torch.distributed.get_rank())
    return int(os.environ.get("RANK", "0"))


class T25R3Backend:
    name = "t25_r3"

    def __init__(self, options: Mapping[str, Any] | None = None) -> None:
        self.options = dict(options or {})
        self.strict = _strict()
        self.probe_dir = os.environ.get("T25_R3_PROBE_DIR")
        self.operator: Any = None
        self.config_record: dict[str, Any] = {}
        self.layers: dict[int, dict[str, Any]] = {}
        self.replay_calls = 0
        self.forward_calls = 0
        atexit.register(self.dump)

    # AReaL hook 1
    def configure(self, engine: Any, tf_config: Any) -> Any:
        self.config_record = {k: getattr(tf_config, k, None) for k in KNOBS}
        tf_config.moe_aux_loss_coeff = 0.0
        tf_config.moe_z_loss_coeff = None
        if self.strict:
            from rl_engine.integrations.engines.train.megatron.moe import patch_megatron_moe_strict

            self.operator = patch_megatron_moe_strict()
        self.dump()
        return tf_config

    # AReaL hook 2
    def on_model_built(self, engine: Any, models: Sequence[Any]) -> None:
        from megatron.core.transformer.moe.moe_layer import MoELayer

        for chunk in models:
            for module in chunk.modules():
                if not isinstance(module, MoELayer):
                    continue
                key = int(getattr(module, "layer_number", 0) or len(self.layers) + 1)
                self.layers[key] = {
                    "experts": type(module.experts).__name__,
                    "calls": Counter(),
                    "replay_calls": 0,
                    "rows": 0,
                    "rows_equal": 0,
                    "row_mismatch": 0,
                }
                module.register_forward_pre_hook(
                    functools.partial(self._probe, key), with_kwargs=True
                )
        self.dump()

    # AReaL hook 3
    def lm_head_logprobs_fn(self, engine: Any, default_fn: Any) -> Any:
        return None

    def _own_route(self, layer: Any, hidden: torch.Tensor, top_k: int) -> torch.Tensor:
        weight = layer.router.weight
        if self.strict:
            from rl_engine.backends.cuda.moe.strict_moe import strict_router_logits
            from rl_engine.contracts.moe_hybrid import reference_route
            from rl_engine.integrations.engines.train.megatron.moe import spec_from_config

            logits = strict_router_logits(hidden, weight)
            return reference_route(logits, spec_from_config(layer.config))[0]
        logits = torch.nn.functional.linear(hidden.float(), weight.float())
        return torch.topk(logits, top_k, dim=-1).indices

    def _probe(self, key: int, layer: Any, args: tuple, kwargs: dict) -> None:
        stats = self.layers[key]
        replay = getattr(layer.router, "router_replay", None)
        action = getattr(getattr(replay, "router_replay_action", None), "value", None)
        stats["calls"][str(action)] += 1
        self.forward_calls += 1
        if self.forward_calls % FORWARD_DUMP_EVERY == 0:
            self.dump()
        target = getattr(replay, "target_topk_idx", None)
        if action != "replay_forward" or target is None:
            return
        hidden = args[0] if args else kwargs["hidden_states"]
        with torch.no_grad():
            flat = hidden.detach().reshape(-1, hidden.shape[-1])
            top_k = int(layer.config.moe_router_topk)
            if target.numel() != flat.shape[0] * top_k:
                stats["row_mismatch"] += 1
                return
            replayed = target.reshape(flat.shape[0], top_k).to(flat.device).long()
            own = self._own_route(layer, flat, top_k).long()
            equal = (own.sort(-1).values == replayed.sort(-1).values).all(-1)
            stats["rows"] += int(flat.shape[0])
            stats["rows_equal"] += int(equal.sum().item())
            stats["replay_calls"] += 1
        self.replay_calls += 1
        if self.replay_calls % DUMP_EVERY == 0:
            self.dump()

    def dump(self) -> None:
        if not self.probe_dir:
            return
        os.makedirs(self.probe_dir, exist_ok=True)
        record = {
            "rank": _rank(),
            "strict": self.strict,
            "config": self.config_record,
            "replay_calls": self.replay_calls,
            "forward_calls": self.forward_calls,
            "layers": {str(k): {**v, "calls": dict(v["calls"])} for k, v in self.layers.items()},
            "operator": dict(self.operator.provenance) if self.operator is not None else None,
        }
        path = os.path.join(self.probe_dir, f"megatron-rank{record['rank']}.json")
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as handle:
            json.dump(record, handle, indent=1, default=str)
        os.replace(tmp, path)


def make(options: Mapping[str, Any] | None = None) -> T25R3Backend:
    return T25R3Backend(options)
