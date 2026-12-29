# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Canonical tensor digests and exact scalar text for denoising trajectories.

One byte convention for every model: sha256 over ``"<dtype>|<shape>|"`` followed by the
tensor's contiguous raw bytes. Two digests are equal only when dtype, shape and every byte are
equal: ``+0.0`` and ``-0.0`` differ, and NaN payloads are compared bit for bit, which
``torch.equal`` does not do. Every record names the convention, so another one is refused.
"""

from __future__ import annotations

import hashlib
import json
import struct
from typing import Any

CANONICAL = "rlkernel.tensor.dtype_shape_bytes.v1"

GENESIS = "0" * 64


def tensor_digest(tensor: Any) -> str:
    """Canonical digest of a tensor on any device and with any strides."""

    import torch

    cpu = tensor.detach().contiguous().cpu()
    header = f"{cpu.dtype}|{tuple(cpu.shape)}|".encode()
    raw = cpu.reshape(-1).view(torch.uint8).numpy().tobytes() if cpu.numel() else b""
    return hashlib.sha256(header + raw).hexdigest()


def describe(tensor: Any) -> dict[str, Any]:
    """Digest, shape and dtype: how a record refers to a tensor it does not hold."""

    return {
        "sha256": tensor_digest(tensor),
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
    }


def f32_hex(value: float) -> str:
    """Exact text of a value rounded to FP32 (``float.hex`` of the FP32 value)."""

    return float(struct.unpack("<f", struct.pack("<f", float(value)))[0]).hex()


def f32_from_hex(text: str) -> float:
    return float.fromhex(text)


def json_sha256(payload: Any) -> str:
    """sha256 of canonical JSON (sorted keys, no whitespace)."""

    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def chain(previous: str, body: Any) -> str:
    return json_sha256({"previous": previous, "step": body})


__all__ = [
    "CANONICAL",
    "GENESIS",
    "chain",
    "describe",
    "f32_from_hex",
    "f32_hex",
    "json_sha256",
    "tensor_digest",
]
