# SPDX-License-Identifier: Apache-2.0
"""Environment of the SGLang side of the INK-56 strict worker.

Shared with the trainer binding (``rl_engine.integrations.common.inkling2_strict_env``
on the Miles-binding branch; same names, same values):

``RL_KERNEL_INKLING2_STRICT``
    ``1`` = strict, unset / ``0`` = native; anything else is an error.
``RL_KERNEL_INKLING2_READBACK_DIR``
    one JSON line per forward in ``<dir>/sglang-gpu<device>-<pid>.jsonl``
    (``t``, ``side``, ``logical_visits``, ``complete``, ``fallback_free``,
    ``fallbacks``), read per step by ``miles_run_report --readback``.
``RL_KERNEL_INKLING2_ATTENTION_BACKEND`` / ``RL_KERNEL_INKLING2_MOE_BACKEND``
    strict backend names (default ``reference``).

SGLang only (diagnostics):

``RL_KERNEL_INKLING2_SGLANG_MODE``
    ``passthrough`` loads this package but serves the native SGLang model;
    ``strict`` forces strict. Unset: follows ``RL_KERNEL_INKLING2_STRICT``.
``RL_KERNEL_INKLING2_SGLANG_VERIFY_WEIGHTS``
    checkpoint dir: after the first load every weight view is compared bitwise.
``RL_KERNEL_INKLING2_SGLANG_ROUTES_DIR``
    one file per forward with each request's ``[rows, 48, 8]`` routes.

SGLang loads this package through its own ``SGLANG_EXTERNAL_MODEL_PACKAGE``
(value :data:`PACKAGE`).
"""

import os

PREFIX = "RL_KERNEL_INKLING2_"
STRICT = PREFIX + "STRICT"
READBACK_DIR = PREFIX + "READBACK_DIR"
ATTENTION_BACKEND = PREFIX + "ATTENTION_BACKEND"
MOE_BACKEND = PREFIX + "MOE_BACKEND"
SGLANG_MODE = PREFIX + "SGLANG_MODE"
VERIFY_WEIGHTS = PREFIX + "SGLANG_VERIFY_WEIGHTS"
ROUTES_DIR = PREFIX + "SGLANG_ROUTES_DIR"
PACKAGE = "rl_engine.integrations.engines.rollout.sglang.inkling2_strict"
MODES = ("passthrough", "strict")


def strict_enabled(env=None) -> bool:
    value = (os.environ if env is None else env).get(STRICT, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{STRICT}={value!r}; expected 0 or 1")
    return value == "1"


def selected_mode(env=None) -> str:
    env = os.environ if env is None else env
    mode = env.get(SGLANG_MODE) or ("strict" if strict_enabled(env) else "passthrough")
    if mode not in MODES:
        raise ValueError(f"{SGLANG_MODE}={mode!r}; expected one of {MODES}")
    return mode


def backends(env=None) -> dict[str, str]:
    env = os.environ if env is None else env
    return {
        "attention_backend": env.get(ATTENTION_BACKEND) or "reference",
        "moe_backend": env.get(MOE_BACKEND) or "reference",
    }
