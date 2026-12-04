# SPDX-License-Identifier: Apache-2.0
"""Environment of the SGLang side of the INK-56 strict worker.

Shared with the trainer binding (``rl_engine.integrations.common.inkling2_strict_env``
on the Miles-binding branch; same names, same values):

``RL_KERNEL_INKLING2_STRICT``
    ``1`` = strict, unset / ``0`` = native; anything else is an error.
``RL_KERNEL_INKLING2_READBACK_DIR``
    one JSON line per forward in ``<dir>/sglang-gpu<device>-<pid>.jsonl``
    (``t``, ``side``, ``arith``, ``backends``, ``logical_visits``, ``complete``, ``fallback_free``,
    ``fallbacks``), read per step by ``miles_run_report --readback``.
``RL_KERNEL_INKLING2_ARITH``
    the strict arithmetic contract, ``v1`` (default) or ``v2``; it selects the
    GEMM, attention and MoE backends together (:data:`ARITH_BACKENDS`), so the
    trainer and SGLang cannot mix contracts.
``RL_KERNEL_INKLING2_GEMM_BACKEND`` / ``..._ATTENTION_BACKEND`` / ``..._MOE_BACKEND``
    diagnostic per-op overrides; a run with any of them is not a gate run, and
    its readback lines list them as fallbacks.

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
ARITH = PREFIX + "ARITH"
GEMM_BACKEND = PREFIX + "GEMM_BACKEND"
ATTENTION_BACKEND = PREFIX + "ATTENTION_BACKEND"
MOE_BACKEND = PREFIX + "MOE_BACKEND"
SGLANG_MODE = PREFIX + "SGLANG_MODE"
VERIFY_WEIGHTS = PREFIX + "SGLANG_VERIFY_WEIGHTS"
ROUTES_DIR = PREFIX + "SGLANG_ROUTES_DIR"
PACKAGE = "rl_engine.integrations.engines.rollout.sglang.inkling2_strict"
MODES = ("passthrough", "strict")
DEFAULT_ARITH = "v1"
# same table as rl_engine.integrations.common.inkling2_strict_env (trainer side)
ARITH_BACKENDS: dict[str, dict[str, str]] = {
    "v1": {"gemm": "det", "attention": "reference", "moe": "reference"},
    "v2": {"gemm": "tc", "attention": "triton", "moe": "triton"},
}
_OVERRIDES = {"gemm": GEMM_BACKEND, "attention": ATTENTION_BACKEND, "moe": MOE_BACKEND}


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


def arith(env=None) -> str:
    value = (os.environ if env is None else env).get(ARITH) or DEFAULT_ARITH
    if value not in ARITH_BACKENDS:
        raise ValueError(f"{ARITH}={value!r}; expected one of {tuple(ARITH_BACKENDS)}")
    return value


def backend_names(env=None) -> dict:
    """``{"arith", "gemm", "attention", "moe", "overrides"}`` for this process."""
    env = os.environ if env is None else env
    version = arith(env)
    names = dict(ARITH_BACKENDS[version])
    overrides = []
    for op, var in _OVERRIDES.items():
        value = env.get(var)
        if value and value != names[op]:
            names[op] = value
            overrides.append(f"{op}={value}")
    return {"arith": version, **names, "overrides": overrides}


def backends(env=None) -> dict[str, str]:
    """Strict model constructor arguments for the selected contract."""
    names = backend_names(env)
    return {"attention_backend": names["attention"], "moe_backend": names["moe"]}


def select_gemm_backend(env=None) -> str:
    """The strict model reads its dense-GEMM backend from ``GEMM_BACKEND`` at every call;
    pin it to the contract's choice for this process (an explicit value is an override)."""
    name = backend_names(env)["gemm"]
    os.environ[GEMM_BACKEND] = name
    return name
