# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Recorded activation scales for a quantized denoising trajectory (N3, FP8 part).

A quantized rollout and the recompute that follows it see the same rows but rarely the
same batch. Block scales are row-local, so an FP8 recompute of the same row is already
bitwise equal to the rollout; a per-tensor recipe is not, and neither is any recipe whose
scale is chosen after looking at a neighbour. This module makes the scale an input rather
than a decision: the rollout writes one scale per token group and per linear into a
:class:`QuantScaleStore`, and the recompute quantizes under those scales, so FP8 rollout
equals FP8 recompute by construction and the comparison is no longer a question of what
the batch looked like.

What is stored, per ``(step, module)``:

* ``scales`` — the FP32 UE8M0 activation scales ``[rows, K / 128]`` of that call, kept as
  the ``uint8`` exponents they are (one byte per token per 128 channels);
* the digest of those scales, of the FP8 weight bytes and of the weight scales, so a
  replay cannot silently run against a different checkpoint or a damaged sidecar.

``metadata()`` returns the summary that belongs in the trajectory artifact's
``metadata["quant"]`` (digests and counts only, never the tensors). The tensors go to a
sidecar file next to the artifact: :meth:`save` / :meth:`load`. Writing the summary into a
sealed artifact means re-sealing it with
:func:`rl_engine.contracts.trajectory.schema.seal_dict`; this module never edits the
contract itself.

The store is a plain object, not a global: a rollout and its recompute each hold one, in
``"record"`` and ``"replay"`` mode. ``"off"`` is the control that quantizes freshly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Mapping

import torch
from torch import Tensor

from rl_engine.contracts.trajectory import digest as dg
from rl_engine.kernels.ops.pytorch.quant.fp8_dit_linear import BLOCK, check_ue8m0_scales

MODES = ("off", "record", "replay")
SIDECAR_FORMAT = "rl-kernel.quant-scales.v1"


def pack_ue8m0(scales: Tensor) -> Tensor:
    """FP32 powers of two ``[rows, groups]`` to their ``uint8`` exponent field."""

    check_ue8m0_scales(scales, tuple(scales.shape), "scales")  # type: ignore[arg-type]
    return (scales.detach().cpu().contiguous().view(torch.int32) >> 23).to(torch.uint8)


def unpack_ue8m0(exponents: Tensor) -> Tensor:
    """The inverse of :func:`pack_ue8m0`."""

    if exponents.dtype != torch.uint8:
        raise TypeError(f"exponents must be uint8, got {exponents.dtype}")
    if bool(((exponents == 0) | (exponents == 255)).any()):
        raise ValueError("exponent 0 or 255 is not a positive finite power of two")
    return (exponents.to(torch.int32) << 23).view(torch.float32)


@dataclass(frozen=True)
class ModuleRecord:
    """One linear at one step of the rollout."""

    step: int
    module: str
    rows: int
    groups: int
    scales_digest: str
    weight_digest: str
    weight_scale_digest: str

    def key(self) -> str:
        return f"step{self.step:04d}.{self.module}"

    def summary(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "groups": self.groups,
            "scales": self.scales_digest,
            "weight": self.weight_digest,
            "weight_scales": self.weight_scale_digest,
        }


@dataclass
class Layout:
    """How the rows of one call map to samples: ``batch`` samples of ``rows`` tokens.

    ``sample`` is the row block the trajectory follows — the one the rollout recorded and
    the recompute must reproduce whatever sits beside it.

    ``rows`` is the request's full token count, but not every module sees all of it: a text
    token refiner, for instance, is called with that request's text rows alone. What a module's
    rows have in common is that the samples are equal-sized blocks in batch order, so the
    sample's block is read from the row count of the call at hand; ``rows`` only has to divide
    it the same way (same batch, same order).
    """

    batch: int = 1
    rows: int = 0
    sample: int = 0

    def slice(self, total_rows: int) -> slice:
        if self.rows <= 0:
            return slice(0, total_rows)
        if not 0 <= self.sample < self.batch:
            raise ValueError(f"sample {self.sample} outside batch {self.batch}")
        if total_rows % self.batch:
            raise ValueError(f"{total_rows} rows do not divide into {self.batch} equal samples")
        per_sample = total_rows // self.batch
        start = self.sample * per_sample
        return slice(start, start + per_sample)


@dataclass
class QuantScaleStore:
    """Activation scales of a quantized trajectory, by ``(step, module)``."""

    mode: str = "off"
    layout: Layout = field(default_factory=Layout)
    step: int = 0
    records: dict[str, ModuleRecord] = field(default_factory=dict)
    scales: dict[str, Tensor] = field(default_factory=dict)
    replays: int = 0
    misses: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")

    # --- driving ------------------------------------------------------------------

    def at_step(self, step: int) -> "QuantScaleStore":
        """Point the store at a step of the trajectory (returns ``self``)."""

        self.step = int(step)
        return self

    def set_layout(self, *, batch: int, rows: int, sample: int = 0) -> "QuantScaleStore":
        self.layout = Layout(batch=batch, rows=rows, sample=sample)
        return self

    def _key(self, module: str) -> str:
        return f"step{self.step:04d}.{module}"

    # --- the two hooks a quantized linear calls -------------------------------------

    def resolve(self, module: str, fresh: Tensor) -> Tensor:
        """The scales to quantize with: ``fresh`` outside a replay, the record inside it.

        In ``"replay"`` mode the sample's rows come from the record and every other row
        keeps its own fresh scales, which is what makes the sample's bytes independent of
        its neighbours even under a per-tensor recipe.
        """

        if self.mode != "replay":
            return fresh
        key = self._key(module)
        recorded = self.scales.get(key)
        if recorded is None:
            self.misses.append(key)
            return fresh
        rows = self.layout.slice(fresh.shape[0])
        want = (rows.stop - rows.start, fresh.shape[1])
        if tuple(recorded.shape) != want:
            raise ValueError(
                f"{key}: recorded scales are {tuple(recorded.shape)}, replay wants {want}"
            )
        out = fresh.clone()
        out[rows] = recorded.to(device=fresh.device, dtype=fresh.dtype)
        self.replays += 1
        return out

    def observe(self, module: str, scales: Tensor, weight: tuple[Tensor, Tensor]) -> None:
        """Keep the sample's scales of this call (``"record"`` mode only)."""

        if self.mode != "record":
            return
        key = self._key(module)
        if key in self.records:
            raise ValueError(f"{key} recorded twice; give each linear a distinct name")
        rows = self.layout.slice(scales.shape[0])
        kept = scales[rows].detach().to(device="cpu", dtype=torch.float32).contiguous()
        check_ue8m0_scales(kept, tuple(kept.shape), f"{key} scales")  # type: ignore[arg-type]
        self.scales[key] = kept
        self.records[key] = ModuleRecord(
            step=self.step,
            module=module,
            rows=kept.shape[0],
            groups=kept.shape[1],
            scales_digest=dg.tensor_digest(kept),
            weight_digest=dg.raw_bytes_sha256(weight[0]),
            weight_scale_digest=dg.tensor_digest(weight[1]),
        )

    # --- artifact and sidecar --------------------------------------------------------

    def metadata(self) -> dict[str, Any]:
        """The ``metadata["quant"]`` body: digests and counts, no tensors."""

        modules = {key: record.summary() for key, record in sorted(self.records.items())}
        return {
            "format": SIDECAR_FORMAT,
            "scheme": {
                "activation": f"e4m3/ue8m0 per token x {BLOCK}",
                "weight": f"e4m3/ue8m0 per {BLOCK}x{BLOCK}",
            },
            "block": BLOCK,
            "modules": modules,
            "index": dg.json_sha256(modules),
            "bytes": sum(r.rows * r.groups for r in self.records.values()),
        }

    def save(self, path: Any) -> dict[str, Any]:
        """Write the sidecar (``safetensors`` of ``uint8`` exponents); return the metadata."""

        from safetensors.torch import save_file

        meta = self.metadata()
        tensors = {key: pack_ue8m0(value) for key, value in self.scales.items()}
        save_file(tensors, str(path), metadata={"quant": json.dumps(meta, sort_keys=True)})
        return meta

    @classmethod
    def load(cls, path: Any, metadata: Mapping[str, Any] | None = None) -> "QuantScaleStore":
        """Read a sidecar into a ``"replay"`` store, checking it against ``metadata``."""

        from safetensors.torch import load_file

        raw = load_file(str(path))
        store = cls(mode="replay")
        for key, exponents in raw.items():
            store.scales[key] = unpack_ue8m0(exponents)
        if metadata is not None:
            store.verify(metadata)
        return store

    def verify(self, metadata: Mapping[str, Any]) -> None:
        """Check the loaded scales against an artifact's ``metadata["quant"]``."""

        if metadata.get("format") != SIDECAR_FORMAT:
            raise ValueError(f"unknown quant metadata format {metadata.get('format')!r}")
        modules = metadata.get("modules")
        if not isinstance(modules, Mapping):
            raise ValueError("quant metadata has no modules table")
        if dg.json_sha256(dict(modules)) != metadata.get("index"):
            raise ValueError("quant metadata index does not match its modules table")
        if set(modules) != set(self.scales):
            missing = sorted(set(modules) - set(self.scales))
            extra = sorted(set(self.scales) - set(modules))
            raise ValueError(
                f"sidecar does not match the metadata (missing {missing}, extra {extra})"
            )
        for key, entry in modules.items():
            scales = self.scales[key]
            if tuple(scales.shape) != (entry["rows"], entry["groups"]):
                raise ValueError(f"{key}: sidecar shape {tuple(scales.shape)} != metadata")
            if dg.tensor_digest(scales) != entry["scales"]:
                raise ValueError(f"{key}: sidecar scales do not match their digest")

    def check_weights(
        self, metadata: Mapping[str, Any], weights: Mapping[str, tuple[Tensor, Tensor]]
    ) -> None:
        """Check the weights a replay is about to use against what the rollout recorded."""

        modules = metadata["modules"]
        for key, entry in modules.items():
            name = key.split(".", 1)[1]
            weight = weights.get(name)
            if weight is None:
                continue
            if dg.raw_bytes_sha256(weight[0]) != entry["weight"]:
                raise ValueError(f"{name}: FP8 weight bytes differ from the rollout's")
            if dg.tensor_digest(weight[1]) != entry["weight_scales"]:
                raise ValueError(f"{name}: weight scales differ from the rollout's")


__all__ = [
    "MODES",
    "SIDECAR_FORMAT",
    "Layout",
    "ModuleRecord",
    "QuantScaleStore",
    "pack_ue8m0",
    "unpack_ue8m0",
]
