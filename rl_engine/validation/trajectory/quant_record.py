# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Recorded activation scales of an FP8 denoising trajectory.

A rollout and its recompute see the same rows but rarely the same batch. A recipe whose scale
looks at the whole batch then quantizes the same row differently. Here the rollout writes the
scales it used, one per token and 128 channels, and the recompute quantizes with them, so the
scale is an input and no longer a decision. (Under the group scales of
:mod:`rl_engine.reference.gemm.fp8_dit_linear` the recompute matches without a record as well:
those look at one token only.)

:class:`QuantScaleStore` is the :class:`~rl_engine.layers.quantized_linear.OperandSource` of both
runs. Its tensors go to a sidecar file, one byte per scale. :meth:`QuantScaleStore.metadata` holds
digests and counts only and belongs into the artifact as ``metadata["quant"]``, which has to be
sealed again with :func:`rl_engine.contracts.trajectory.schema.seal_dict`.

A replay raises if a scale is missing, has another shape or does not match its digest, and if the
weight of a linear is not the one the rollout quantized. The bias is not quantized and not checked
here: the model identity of the artifact has to cover it.
"""

from __future__ import annotations

import hashlib
import json
import weakref
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from rl_engine.contracts.trajectory import digest as dg
from rl_engine.reference.gemm.fp8_dit_linear import BLOCK, check_ue8m0_scales

SIDECAR_FORMAT = "rl-kernel.quant-scales.v1"


def pack_ue8m0(scales: Tensor) -> Tensor:
    """FP32 powers of two ``[rows, groups]`` to their ``uint8`` exponent field."""

    check_ue8m0_scales(scales, (scales.shape[0], scales.shape[1]))
    return (scales.detach().cpu().contiguous().view(torch.int32) >> 23).to(torch.uint8)


def unpack_ue8m0(exponents: Tensor) -> Tensor:
    """The inverse of :func:`pack_ue8m0`."""

    if exponents.dtype != torch.uint8:
        raise TypeError(f"exponents must be uint8, got {exponents.dtype}")
    if bool(((exponents == 0) | (exponents == 255)).any()):
        raise ValueError("exponent 0 or 255 is not a positive finite power of two")
    return (exponents.to(torch.int32) << 23).view(torch.float32)


def _weight_digests(op: Any) -> dict[str, str]:
    """The FP8 bytes without dtype and shape, and the canonical digest of the weight scales."""

    raw = op.qw.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return {"weight": hashlib.sha256(raw).hexdigest(), "weight_scales": dg.tensor_digest(op.sw)}


class QuantScaleStore:
    """Scales by step and linear: ``record`` writes them, ``replay`` quantizes with them.

    Call :meth:`at_step` before every step. In a batch of several samples, :meth:`set_layout` says
    which one the trajectory follows; a call's rows are the samples in batch order, in equal blocks.
    The other samples keep fresh scales.
    """

    def __init__(self, mode: str = "record") -> None:
        if mode not in ("record", "replay"):
            raise ValueError(f"mode must be record or replay, got {mode!r}")
        self.mode = mode
        self.step: int | None = None
        self.batch, self.sample = 1, 0
        self.scales: dict[str, Tensor] = {}
        self.modules: dict[str, dict[str, Any]] = {}
        self.replays = 0
        self._weights: dict[str, tuple[weakref.ref, dict[str, str]]] = {}

    def at_step(self, step: int) -> QuantScaleStore:
        self.step = int(step)
        return self

    def set_layout(self, *, batch: int = 1, sample: int = 0) -> QuantScaleStore:
        if not 0 <= sample < batch:
            raise ValueError(f"sample {sample} outside batch {batch}")
        self.batch, self.sample = batch, sample
        return self

    # --- the hook of a quantized linear -------------------------------------------------------

    def quantize(self, name: str, op: Any, x: Tensor) -> Any:
        """Operand of ``x`` for the linear ``name``; ``op`` is an FP8 linear op."""

        if self.step is None:
            raise RuntimeError(f"{name} ran before the first at_step()")
        key = f"step{self.step:04d}.{name}"
        if x.shape[0] % self.batch:
            raise ValueError(f"{key}: {x.shape[0]} rows are not {self.batch} equal samples")
        size = x.shape[0] // self.batch
        rows = slice(self.sample * size, (self.sample + 1) * size)
        if self.mode == "record":
            operand = op.quantize(x)
            self._record(key, operand.scales[rows], self._weight(name, op))
            return operand
        recorded = self.scales.get(key)
        if recorded is None:
            raise ValueError(f"{key}: the rollout recorded no scales for this call")
        if tuple(recorded.shape) != (size, x.shape[1] // BLOCK):
            raise ValueError(
                f"{key}: recorded scales are {tuple(recorded.shape)}, "
                f"the call wants {(size, x.shape[1] // BLOCK)}"
            )
        for field, digest in self._weight(name, op).items():
            if digest != self.modules[key][field]:
                raise ValueError(f"{key}: {field} is not what the rollout quantized")
        scales = recorded.to(x.device)
        if self.batch > 1:
            mixed = op.quantize(x).scales.clone()
            mixed[rows] = scales
            scales = mixed
        self.replays += 1
        return op.quantize(x, scales)

    def _weight(self, name: str, op: Any) -> dict[str, str]:
        """Digests of the quantized weight, taken once per op: a new weight is a new op."""

        seen = self._weights.get(name)
        if seen is None or seen[0]() is not op:
            seen = self._weights[name] = (weakref.ref(op), _weight_digests(op))
        return seen[1]

    def _record(self, key: str, scales: Tensor, weight: Mapping[str, str]) -> None:
        if key in self.scales:
            raise ValueError(f"{key} recorded twice; give each linear its own name")
        kept = scales.detach().to("cpu", torch.float32).contiguous()
        check_ue8m0_scales(kept, (kept.shape[0], kept.shape[1]), f"{key} scales")
        self.scales[key] = kept
        self.modules[key] = {
            "rows": kept.shape[0],
            "groups": kept.shape[1],
            "scales": dg.tensor_digest(kept),
            **weight,
        }

    # --- artifact and sidecar -----------------------------------------------------------------

    def metadata(self) -> dict[str, Any]:
        """The ``metadata["quant"]`` body: digests and counts, no tensors."""

        modules = {key: dict(entry) for key, entry in sorted(self.modules.items())}
        return {
            "format": SIDECAR_FORMAT,
            "scheme": {
                "activation": f"e4m3/ue8m0 per token x {BLOCK}",
                "weight": f"e4m3/ue8m0 per {BLOCK}x{BLOCK}",
            },
            "block": BLOCK,
            "modules": modules,
            "index": dg.json_sha256(modules),
            "bytes": sum(entry["rows"] * entry["groups"] for entry in modules.values()),
        }

    def replay(self) -> QuantScaleStore:
        """A replay store of what this one recorded."""

        store = QuantScaleStore("replay")
        store.scales = {key: value.clone() for key, value in self.scales.items()}
        store.modules = {key: dict(entry) for key, entry in self.modules.items()}
        return store

    def save(self, path: str | Path) -> dict[str, Any]:
        """Write the sidecar (``safetensors`` of ``uint8`` exponents); return the metadata."""

        from safetensors.torch import save_file

        meta = self.metadata()
        tensors = {key: pack_ue8m0(value) for key, value in self.scales.items()}
        save_file(tensors, str(path), metadata={"quant": json.dumps(meta, sort_keys=True)})
        return meta

    @classmethod
    def load(cls, path: str | Path, metadata: Mapping[str, Any]) -> QuantScaleStore:
        """A replay store from a sidecar, checked against an artifact's ``metadata["quant"]``."""

        from safetensors.torch import load_file

        store = cls("replay")
        store.scales = {key: unpack_ue8m0(value) for key, value in load_file(str(path)).items()}
        if metadata.get("format") != SIDECAR_FORMAT:
            raise ValueError(f"unknown quant metadata format {metadata.get('format')!r}")
        modules = metadata.get("modules")
        if not isinstance(modules, Mapping) or dg.json_sha256(modules) != metadata.get("index"):
            raise ValueError("quant metadata index does not match its modules table")
        if odd := sorted(set(modules) ^ set(store.scales)):
            raise ValueError(f"sidecar and metadata do not name the same calls: {odd}")
        for key, entry in modules.items():
            if dg.tensor_digest(store.scales[key]) != entry["scales"]:
                raise ValueError(f"{key}: sidecar scales do not match their digest")
        store.modules = {key: dict(entry) for key, entry in modules.items()}
        return store


__all__ = ["SIDECAR_FORMAT", "QuantScaleStore", "pack_ue8m0", "unpack_ue8m0"]
