# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""#872 task 25 vLLM R3 handoff, H1: routes through AReaL's vLLM server and client.

Starts AReaL's vLLM server (the command ``vLLMConfig.build_cmd`` renders, with the AReaL patch
applied) on ``--model`` and drives it with AReaL's client code. Run once with the native MoE
and once with ``RL_KERNEL_VLLM_STRICT_MOE=1`` (the strict layer, loaded through the ``t25_r3``
vLLM plugin; ``stage.sh`` sets the environment).

* S1 R3 off: no ``routed_experts`` in responses (unchanged behaviour);
* S2 R3 on, ``VLLMBackend`` request + parse: routes ``[prompt + gen - 1, L*K]``, ids valid;
* S3 the same request twice gives the same tokens and routes (greedy);
* S4 ``RemoteInfEngine.agenerate`` with ``return_routed_experts`` against the live server;
* S5 pause mid-generation (abort) and continue: ``agenerate`` resubmits; routes cover
  prompt + all generated - 1, one row per token;
* strict only, ``marks``: every server process that built the model bound all ``L`` MoE layers
  to the strict layer, and all ``L`` hand their route to vLLM's capturer.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
import traceback
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

L = K = E = 0  # set from the model's config.json in run()


def set_shape(model: Path) -> None:
    global L, K, E
    config = json.loads((model / "config.json").read_text())
    L, K, E = config["num_hidden_layers"], config["num_experts_per_tok"], config["num_experts"]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(model: Path, r3: bool, log: Path, marks: Path) -> tuple[subprocess.Popen, str]:
    from areal.api.cli_args import vLLMConfig

    port = free_port()
    cfg = vLLMConfig(
        model=str(model),
        gpu_memory_utilization=0.3,
        max_model_len=1024,
        enforce_eager=True,
        enable_return_routed_experts=r3,
    )
    cmd = list(vLLMConfig.build_cmd(cfg, tp_size=1, pp_size=1, host="127.0.0.1", port=port))
    cmd[0] = sys.executable  # build_cmd starts with "python3"
    log.write_text(" ".join(cmd) + "\n")
    env = dict(os.environ, T25_R3_MARKS=str(marks))
    proc = subprocess.Popen(cmd, stdout=open(log, "a"), stderr=subprocess.STDOUT, env=env)
    addr = f"127.0.0.1:{port}"
    for _ in range(900):
        if proc.poll() is not None:
            raise RuntimeError(f"server exited {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://{addr}/health", timeout=2):
                return proc, addr
        except Exception:
            time.sleep(1)
    raise RuntimeError("server not healthy after 900 s")


def stop_server(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()


def post(addr: str, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(
        f"http://{addr}{endpoint}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read())


def request(prompt: list[int], max_new: int):
    from areal.api.cli_args import GenerationHyperparameters
    from areal.api.io_struct import ModelRequest

    return ModelRequest(
        input_ids=list(prompt),
        gconfig=GenerationHyperparameters(
            max_new_tokens=max_new,
            max_tokens=max_new + len(prompt),
            greedy=True,
            ignore_eos=True,
        ),
    )


def generate(addr: str, prompt: list[int], max_new: int):
    from areal.engine.vllm_remote import VLLMBackend

    backend = VLLMBackend()
    http = backend.build_generation_request(request(prompt, max_new), False, 0)
    return backend.parse_generation_response(post(addr, http.endpoint, http.payload))


def routes_ok(routes: Any, rows: int) -> dict[str, Any]:
    if routes is None:
        return {"ok": False, "why": "no routes"}
    arr = np.asarray(routes)
    ids = arr.reshape(arr.shape[0], L, K)
    distinct = all(len(set(r)) == K for r in ids.reshape(-1, K).tolist())
    return {
        "ok": arr.shape == (rows, L * K) and ids.min() >= 0 and ids.max() < E and distinct,
        "shape": list(arr.shape),
        "expected_rows": rows,
    }


def prompts() -> list[list[int]]:
    rng = np.random.default_rng(7)
    return [rng.integers(100, 5000, size=20 + i).tolist() for i in range(3)]


async def agenerate(addr: str, prompt: list[int], max_new: int, pause_after: float | None):
    import aiohttp
    from areal.api.cli_args import InferenceEngineConfig
    from areal.engine.vllm_remote import VLLMBackend
    from areal.infra import remote_inf_engine
    from areal.infra.remote_inf_engine import RemoteInfEngine

    session = aiohttp.ClientSession()

    async def get_session():
        return session

    remote_inf_engine.workflow_context.get_aiohttp_session = get_session
    original_request = remote_inf_engine.arequest_with_retry
    stops: list[str] = []

    async def counting_request(**kwargs):
        result = await original_request(**kwargs)
        if kwargs.get("endpoint") == "/v1/completions":
            stops.append(result["choices"][0]["finish_reason"])
        return result

    remote_inf_engine.arequest_with_retry = counting_request
    engine = RemoteInfEngine(
        InferenceEngineConfig(backend="vllm:d1", return_routed_experts=True),
        VLLMBackend(),
    )
    engine.addresses = [addr]
    engine._workflow_executor = SimpleNamespace(is_paused=lambda: False)
    try:
        task = asyncio.create_task(engine.agenerate(request(prompt, max_new)))
        paused = False
        if pause_after is not None:
            await asyncio.sleep(pause_after)
            if not task.done():
                await asyncio.to_thread(post, addr, "/areal_pause_generation", {})
                paused = True
                await asyncio.sleep(1.0)
                await asyncio.to_thread(post, addr, "/areal_continue_generation", {})
        resp = await task
        return resp, {"paused": paused, "finish_reasons": stops}
    finally:
        remote_inf_engine.arequest_with_retry = original_request
        await session.close()


def run(args: argparse.Namespace) -> dict[str, Any]:
    import vllm

    strict = os.environ.get("RL_KERNEL_VLLM_STRICT_MOE", "") == "1"
    report: dict[str, Any] = {"vllm": vllm.__version__, "strict": strict}
    model = args.model
    set_shape(model)
    report["shape"] = {"layers": L, "top_k": K, "experts": E}
    ps = prompts()

    proc, addr = start_server(
        model, r3=False, log=args.out / "server-r3off.log", marks=args.out / "marks-r3off"
    )
    try:
        res = generate(addr, ps[0], 8)
        report["S1_r3_off"] = {"ok": res.routed_experts is None, "tokens": len(res.output_tokens)}
    finally:
        stop_server(proc)

    proc, addr = start_server(
        model, r3=True, log=args.out / "server-r3on.log", marks=args.out / "marks-r3on"
    )
    try:
        s2 = []
        for p in ps:
            res = generate(addr, p, 8)
            s2.append(routes_ok(res.routed_experts, len(p) + len(res.output_tokens) - 1))
        report["S2_routes"] = {"ok": all(r["ok"] for r in s2), "requests": s2}
        a, b = generate(addr, ps[1], 8), generate(addr, ps[1], 8)
        report["S3_repeat"] = {
            "ok": a.output_tokens == b.output_tokens
            and np.array_equal(a.routed_experts, b.routed_experts)
        }
        resp, _info = asyncio.run(agenerate(addr, ps[2], 8, None))
        s4 = routes_ok(resp.routed_experts, len(ps[2]) + len(resp.output_tokens) - 1)
        report["S4_agenerate"] = s4
        resp, info = asyncio.run(agenerate(addr, ps[0], 400, args.pause_after))
        s5 = routes_ok(resp.routed_experts, len(ps[0]) + len(resp.output_tokens) - 1)
        s5.update(info, generated=len(resp.output_tokens))
        # The pause must have aborted a request that agenerate then resubmitted.
        s5["ok"] = (
            s5["ok"]
            and info["paused"]
            and "abort" in info["finish_reasons"]
            and len(info["finish_reasons"]) >= 2
            and len(resp.output_tokens) == 400
        )
        report["S5_pause_resubmit"] = s5
    finally:
        stop_server(proc)
    keys = ["S1_r3_off", "S2_routes", "S3_repeat", "S4_agenerate", "S5_pause_resubmit"]
    if strict:
        report["marks"] = marks_ok([args.out / "marks-r3off", args.out / "marks-r3on"])
        keys.append("marks")
    report["pass"] = all(report[k]["ok"] for k in keys)
    return report


def marks_ok(dirs: list[Path]) -> dict[str, Any]:
    """Per server: the processes that bound layers bound all L, and all L capture."""

    servers = []
    for marks in dirs:
        binds = []
        for path in sorted(marks.glob("vllm-*.jsonl")):
            events = [json.loads(line) for line in path.read_text().splitlines() if line]
            last = [e for e in events if e["event"] == "bind"]
            if last:
                binds.append(
                    {"bound": last[-1]["bound_layers"], "capture": last[-1]["capture_layers"]}
                )
        servers.append({"bind_processes": binds})
    ok = all(
        s["bind_processes"]
        and all(b["bound"] == L and b["capture"] == L for b in s["bind_processes"])
        for s in servers
    )
    return {"ok": ok, "servers": servers}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--pause-after", type=float, default=0.2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        report = run(args)
    except Exception as exc:  # noqa: BLE001
        report = {
            "pass": False,
            "error": f"{type(exc).__name__}: {exc}",
            "tb": traceback.format_exc(),
        }
    (args.out / "smoke.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({"pass": report["pass"], "error": report.get("error")}))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
