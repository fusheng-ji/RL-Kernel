# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Canonical tensor digests and exact scalar text for denoising trajectories.

One byte convention for every model: sha256 over ``"<dtype>|<shape>|"`` followed by the
tensor's contiguous raw bytes. This is the convention of the H3 trajectory artifact
(``rlkernel.h3.trajectory.v1``), so H3 digests carry over unchanged. Two digests are
equal only when dtype, shape and every byte are equal: ``+0.0`` and ``-0.0`` differ, and
NaN payloads are compared bit for bit, which ``torch.equal`` does not do.

Other conventions met in existing per-model recorders are named here so a comparison can
refuse to mix them (see :data:`DIGEST_CONVENTIONS`).
"""

from __future__ import annotations

import hashlib
import json
import struct
from typing import Any

CANONICAL = "rlkernel.tensor.dtype_shape_bytes.v1"
# Vidu S3 ledger (RFC #1015) records dtype, shape and a raw-bytes-only sha256 side by side;
# this convention folds the three into one digest: json_sha256([dtype, shape, raw_sha256]).
LEDGER_WRAPPED = "rlkernel.tensor.ledger_wrapped.v1"
DIGEST_CONVENTIONS = (CANONICAL, LEDGER_WRAPPED)

GENESIS = "0" * 64


def tensor_digest(tensor: Any) -> str:
    """Canonical digest of a tensor on any device and with any strides."""

    import torch

    cpu = tensor.detach().contiguous().cpu()
    header = f"{cpu.dtype}|{tuple(cpu.shape)}|".encode()
    raw = cpu.reshape(-1).view(torch.uint8).numpy().tobytes() if cpu.numel() else b""
    return hashlib.sha256(header + raw).hexdigest()


def raw_bytes_sha256(tensor: Any) -> str:
    """sha256 of the contiguous raw bytes only (the Vidu S3 ledger's ``digest`` field)."""

    import torch

    cpu = tensor.detach().contiguous().cpu()
    raw = cpu.reshape(-1).view(torch.uint8).numpy().tobytes() if cpu.numel() else b""
    return hashlib.sha256(raw).hexdigest()


def wrap_ledger_digest(dtype: str, shape: Any, raw_sha256: str) -> str:
    return json_sha256([str(dtype), [int(d) for d in shape], raw_sha256])


def ledger_wrapped_digest(tensor: Any) -> str:
    """Digest in the :data:`LEDGER_WRAPPED` convention."""

    return wrap_ledger_digest(str(tensor.dtype), tensor.shape, raw_bytes_sha256(tensor))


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
    "DIGEST_CONVENTIONS",
    "GENESIS",
    "LEDGER_WRAPPED",
    "chain",
    "f32_from_hex",
    "f32_hex",
    "json_sha256",
    "ledger_wrapped_digest",
    "raw_bytes_sha256",
    "tensor_digest",
    "wrap_ledger_digest",
]
