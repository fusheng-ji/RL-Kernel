# SPDX-License-Identifier: Apache-2.0
"""Strict arithmetic version: one switch for the trainer and the rollout engine.

``RL_KERNEL_INKLING2_ARITH`` selects the whole arithmetic contract at once, so a
trainer and an engine that read the same environment can never mix contracts:

* ``v1`` (default): FP32-FFMA ``det_gemm`` tile for every dense GEMM, PyTorch
  reference attention and MoE, eager short convolution and LM-head logprob.
  This is the contract the Miles and SGLang bindings validated first.
* ``v2``: row-independent BF16 tensor-core GEMM (ink56-moe-kernels
  ``fast_gemm_fp32``), the Triton relative attention (ink56-attention-kernel),
  the Triton MoE with the INK-28 FP32 slot-order merge, WS1's packed short
  convolution, Triton embedding and fused softcap logprob.

v1 and v2 give different bits; each is batch invariant on its own. The
per-operator variables ``RL_KERNEL_INKLING2_GEMM_BACKEND``,
``..._ATTENTION_BACKEND`` and ``..._MOE_BACKEND`` override one piece for
diagnostics only; ``VisitEvidence`` kernel ids show what actually ran.
"""

from __future__ import annotations

import os

ARITH_ENV = "RL_KERNEL_INKLING2_ARITH"
ATTENTION_BACKEND_ENV = "RL_KERNEL_INKLING2_ATTENTION_BACKEND"
MOE_BACKEND_ENV = "RL_KERNEL_INKLING2_MOE_BACKEND"
VERSIONS = ("v1", "v2")


def arith_version() -> str:
    """The selected arithmetic version; an unknown value raises (no fallback)."""
    version = os.environ.get(ARITH_ENV, "v1")
    if version not in VERSIONS:
        raise ValueError(f"{ARITH_ENV}={version!r}; expected one of {VERSIONS}")
    return version


def is_v2() -> bool:
    return arith_version() == "v2"


def default_backend(env: str, v1: str, v2: str) -> str:
    """Per-operator backend: an explicit override, else the arithmetic version's choice."""
    return os.environ.get(env) or (v2 if is_v2() else v1)
