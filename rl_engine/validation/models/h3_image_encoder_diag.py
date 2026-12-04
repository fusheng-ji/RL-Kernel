# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Diagnostic for H100 T14b: where vLLM-Omni's text encoder first differs between two processes.

On H100 the #895 gate found the TP 4 text encoder's ``prompt_embeds`` different between the
``observe`` and the ``strict`` process (each process repeats its own bits). :class:`EncoderDiag`
records, on every rank, for the encoder's first ``calls`` forwards:

* the SHA-256 of the input and output of every decoder layer, of the token embedding and of the
  final norm;
* for every submodule of the first decoder layer, its input and output; for a row-parallel
  linear also its local partial product (``F.linear`` on the same input and weight shard, before
  the all-reduce), so a difference can be placed at the GEMM or at the all-reduce;
* for each of the first all-reduces of the encoder's own tensor-parallel group (the group its
  row-parallel layers hold as ``.group``), the digest of the input and of the reduced output, so a
  difference can be placed at the reduce itself; and, if vLLM's TP device communicator is used,
  which of its paths it takes;
* the process state at install and at the encoder's first forward: matmul, cuDNN and SDPA
  flags, deterministic algorithms, the preferred BLAS library, free memory, the cuBLAS / cuDNN /
  NCCL / vLLM / torch environment variables, the NCCL version, vLLM's TP group communicators and
  the encoder group (class, size, backend).

Forwards are counted at the token embedding, where every encode starts: vLLM-Omni's pipeline calls
``text_encoder.encode_ids``, which bypasses the encoder module's own ``__call__``.

Nothing changes what the encoder computes: hooks only read tensors.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Any

import torch

_ENV_PREFIXES = ("CUBLAS", "CUBLASLT", "CUDNN", "NCCL", "VLLM_", "TORCH_", "PYTORCH_", "CUDA_")
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)$")


def digest(t: Any) -> str | None:
    """SHA-256 (first 16 hex digits) of a tensor's bytes, with its shape and dtype."""

    if isinstance(t, (tuple, list)):
        t = next((x for x in t if isinstance(x, torch.Tensor)), None)
    if not isinstance(t, torch.Tensor):
        return None
    flat = t.detach().reshape(-1).contiguous().cpu()
    h = hashlib.sha256(f"{tuple(t.shape)}{t.dtype}".encode())
    h.update(flat.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:16]


def _public(value: str) -> str:
    """An environment value as it may be published: a path is recorded only as ``<path>``."""

    return "<path>" if "/" in value else value


def process_state() -> dict[str, Any]:
    """The flags and environment that can change a GEMM's or an attention's kernel."""

    cuda, cudnn = torch.backends.cuda, torch.backends.cudnn
    state: dict[str, Any] = {
        "matmul_allow_tf32": cuda.matmul.allow_tf32,
        "matmul_allow_bf16_reduced_precision_reduction": (
            cuda.matmul.allow_bf16_reduced_precision_reduction
        ),
        "matmul_allow_fp16_reduced_precision_reduction": (
            cuda.matmul.allow_fp16_reduced_precision_reduction
        ),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cudnn_enabled": cudnn.enabled,
        "cudnn_deterministic": cudnn.deterministic,
        "cudnn_benchmark": cudnn.benchmark,
        "cudnn_allow_tf32": cudnn.allow_tf32,
        "cudnn_version": cudnn.version(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "sdpa": {
            "cudnn": cuda.cudnn_sdp_enabled(),
            "flash": cuda.flash_sdp_enabled(),
            "efficient": cuda.mem_efficient_sdp_enabled(),
            "math": cuda.math_sdp_enabled(),
        },
        "env": {
            k: _public(v) for k, v in sorted(os.environ.items()) if k.startswith(_ENV_PREFIXES)
        },
    }
    try:
        state["preferred_blas_library"] = str(cuda.preferred_blas_library())
    except Exception as exc:  # older torch
        state["preferred_blas_library"] = f"unknown ({type(exc).__name__})"
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        state["cuda_free_bytes"], state["cuda_total_bytes"] = int(free), int(total)
    try:
        state["nccl_version"] = list(torch.cuda.nccl.version())
    except Exception as exc:
        state["nccl_version"] = f"unknown ({type(exc).__name__})"
    state["tp_group"] = _tp_group_state()
    return state


def encoder_groups(encoder: torch.nn.Module) -> list[Any]:
    """The distinct collective groups the encoder's modules hold as ``.group`` (size > 1)."""

    seen: dict[int, Any] = {}
    for module in encoder.modules():
        group = getattr(module, "group", None)
        if (
            group is not None
            and callable(getattr(group, "all_reduce", None))
            and int(getattr(group, "world_size", 1) or 1) > 1
        ):
            seen.setdefault(id(group), group)
    return list(seen.values())


def _group_state(group: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "class": type(group).__name__,
        "world_size": getattr(group, "world_size", None),
        "rank_in_group": getattr(group, "rank_in_group", None),
    }
    device_group = getattr(group, "device_group", None)
    try:
        out["backend"] = str(torch.distributed.get_backend(device_group))
    except Exception as exc:
        out["backend"] = f"unknown ({type(exc).__name__})"
    return out


def _tp_group() -> Any:
    try:
        from vllm.distributed.parallel_state import get_tp_group

        return get_tp_group()
    except Exception:
        return None


def _tp_group_state() -> dict[str, Any]:
    group = _tp_group()
    if group is None:
        return {"available": False}
    comm = getattr(group, "device_communicator", None)
    out: dict[str, Any] = {
        "available": True,
        "world_size": getattr(group, "world_size", None),
        "device_communicator": type(comm).__name__ if comm is not None else None,
    }
    for name in ("ca_comm", "qr_comm", "symm_mem_comm", "pynccl_comm", "fi_ar_comm"):
        sub = getattr(comm, name, None)
        out[name] = (
            None
            if sub is None
            else {"class": type(sub).__name__, "disabled": getattr(sub, "disabled", None)}
        )
    return out


def _ar_path(comm: Any, x: torch.Tensor) -> dict[str, Any]:
    """Which of vLLM's all-reduce paths accepts ``x`` (the device communicator tries them in
    this order: quick, custom, symmetric memory, then PyNCCL)."""

    out: dict[str, Any] = {"numel": int(x.numel()), "dtype": str(x.dtype)}
    for name, test in (
        ("qr_comm", "should_quick_allreduce"),
        ("ca_comm", "should_custom_ar"),
        ("symm_mem_comm", "should_use_symm_mem"),
    ):
        sub = getattr(comm, name, None)
        if sub is None or getattr(sub, "disabled", False):
            out[name] = None
            continue
        try:
            out[name] = bool(getattr(sub, test)(x))
        except Exception as exc:
            out[name] = f"{type(exc).__name__}: {exc}"
    return out


class EncoderDiag:
    """Read-only hooks on ``pipeline.text_encoder`` (see the module docstring)."""

    def __init__(self, pipeline: Any, calls: int = 4, all_reduces: int = 16) -> None:
        encoder = getattr(pipeline, "text_encoder", None)
        if not isinstance(encoder, torch.nn.Module):
            raise RuntimeError("the pipeline has no text_encoder module")
        self.calls, self.all_reduces = int(calls), int(all_reduces)
        self.encoder = encoder
        self.state: dict[str, Any] = {"install": process_state(), "first_forward": None}
        self.records: list[dict[str, Any]] = []
        self.ar: list[dict[str, Any]] = []
        self._forward = 0
        self._handles: list[Any] = []
        layers = [
            (n, int(m.group(1))) for n, _ in encoder.named_modules() if (m := _LAYER.search(n))
        ]
        first = min((i for _, i in layers), default=None)
        first_prefix = next((n for n, i in layers if i == first), None)
        self.layer_count = len(layers)
        self.first_layer = first_prefix
        for name, module in encoder.named_modules():
            watch = (
                _LAYER.search(name) is not None
                or name.endswith(("embed_tokens", "norm"))
                and "layers." not in name
                or (first_prefix is not None and name.startswith(first_prefix + "."))
            )
            if watch:
                self._handles.append(module.register_forward_hook(self._hook(name)))
        # Count forwards where every encode starts: the token embedding. vLLM-Omni's pipeline calls
        # ``text_encoder.encode_ids``, which never enters the encoder's own ``__call__``.
        embed = next(
            (
                m
                for n, m in encoder.named_modules()
                if n.endswith("embed_tokens") and "layers." not in n
            ),
            None,
        )
        self.forward_hook_on = "embed_tokens" if embed is not None else "encoder"
        root = embed if embed is not None else encoder
        self._handles.append(root.register_forward_pre_hook(self._root_pre))
        self._wrap_all_reduce()
        self._wrap_encoder_groups()
        self.state["install"]["encoder_groups"] = [_group_state(g) for g in self._groups]

    def _root_pre(self, module: Any, args: Any) -> None:
        if self._forward == 0:
            self.state["first_forward"] = process_state()
        self._forward += 1

    def _hook(self, name: str):
        def hook(module: Any, args: Any, output: Any) -> None:
            call = self._forward - 1
            if call >= self.calls:
                return
            x = args[0] if args else None
            rec: dict[str, Any] = {
                "call": call,
                "module": name,
                "class": type(module).__name__,
                "in": digest(x),
                "out": digest(output),
            }
            weight = getattr(module, "weight", None)
            if (
                "RowParallel" in type(module).__name__
                and isinstance(x, torch.Tensor)
                and isinstance(weight, torch.Tensor)
            ):
                with torch.no_grad():
                    rec["partial"] = digest(torch.nn.functional.linear(x, weight))
            self.records.append(rec)

        return hook

    def _wrap_all_reduce(self) -> None:
        group = _tp_group()
        comm = getattr(group, "device_communicator", None)
        if comm is None or not hasattr(comm, "all_reduce"):
            return
        original = comm.all_reduce

        def all_reduce(x: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            if self._forward and len(self.ar) < self.all_reduces:
                self.ar.append({"call": self._forward - 1, "in": digest(x), **_ar_path(comm, x)})
            return original(x, *args, **kwargs)

        comm.all_reduce = all_reduce
        self._restore_ar = (comm, original)

    def _wrap_encoder_groups(self) -> None:
        self._groups = encoder_groups(self.encoder)
        for index, group in enumerate(self._groups):
            original = group.all_reduce

            def all_reduce(x: Any, *args: Any, _o=original, _i=index, **kwargs: Any) -> Any:
                record = self._forward and len(self.ar) < self.all_reduces
                before = digest(x) if record else None
                out = _o(x, *args, **kwargs)
                if record:
                    # the encoder reduces in place and may ignore the return value
                    self.ar.append(
                        {
                            "call": self._forward - 1,
                            "group": _i,
                            "numel": int(x.numel()),
                            "dtype": str(x.dtype),
                            "in": before,
                            "out": digest(x),
                            "returned_is_input": out is x,
                        }
                    )
                return out

            group.all_reduce = all_reduce

    def report(self) -> dict[str, Any]:
        return {
            "layers": self.layer_count,
            "first_layer": self.first_layer,
            "forwards": self._forward,
            "forwards_counted_at": self.forward_hook_on,
            "state": self.state,
            "records": list(self.records),
            "all_reduces": list(self.ar),
        }


__all__ = ["EncoderDiag", "digest", "process_state"]
