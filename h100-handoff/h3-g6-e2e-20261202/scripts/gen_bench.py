"""Rollout generation benchmark: one H3 T2VA request at a time on 4 GPUs, the same prompts and
steps per engine.

Arms (each the engine's own lossless 4-GPU configuration; nothing that changes the model's math
on purpose):
  omni-stock   vLLM-Omni as verl-omni's stock rollout runs it (TP4, text encoder TP4, request
               mode)
  omni-recipe  vLLM-Omni's published 4-GPU best practice: Ulysses 4, ring 1, VAE patch
               parallel 4 (tile, tiling), regional torch.compile (its default when not eager)
  rlk          vLLM-Omni TP4 with RL-Kernel's H3 DiT bound (rlk_h3_install: FA4 attention,
               release of the stock DiT), as the R/R rollout runs it (eager)
  sglang       SGLang Diffusion's lossless 4-GPU path (Ulysses 4, encoder parallel auto,
               performance mode speed), served over HTTP on this node; the client polls
               every 50 ms. SGLANG_SERVE_ARGS (environment, split on spaces) replaces
               "--performance-mode speed" with other residency flags of SGLang's own
               (e.g. "--performance-mode auto": its default memory policy); they move
               weights between CPU and GPU, not the model's math

Shapes: g6 = 384 x 256, 5.0417 s (121 frames), the G6 workload (vLLM-Omni arms only: SGLang's
T2VA aspect ratios do not include 3:2); 768p = 1344 x 768, 5 s, the shape both engines publish.
Steps: 10 denoising forwards (both engines' num_inference_steps count forwards in these
versions). No LoRA.

Timing per request: from submission to the finished output in this process (vLLM-Omni) or to the
job's "completed" status (SGLang); startup, warmup and file download are outside. One warmup
request, then one timed request per prompt (G6's prompts, in order), each with its own seed.

usage: gen_bench.py --arm ARM --shape SHAPE --model <FL2VA dir> [--transformer <dir>]
                    --prompts <parquet> --out <dir> [--repeats 4] [--steps 10]
                    [--sglang-model MiniMaxAI/MiniMax-H3]
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SHAPES = {
    "g6": dict(width=384, height=256, duration=5.0417, short_edge=256, aspect_ratio=None),
    "768p": dict(width=1344, height=768, duration=5.0, short_edge=768, aspect_ratio="16:9"),
}
EXTENSION = "rl_engine.integrations.engines.rollout.vllm.h3_omni_worker.H3OmniWorkerExtension"


def prompts(path: Path) -> list[str]:
    import pyarrow.parquet as pq

    out = []
    for row in pq.read_table(path).to_pylist():
        p = row["prompt"]
        p = ast.literal_eval(p) if isinstance(p, str) else p
        out.append(p[-1]["content"])
    return out


def summary(times: list[float]) -> dict:
    return {
        "seconds": [round(t, 3) for t in times],
        "median_s": round(statistics.median(times), 3),
        "min_s": round(min(times), 3),
        "max_s": round(max(times), 3),
    }


# --- vLLM-Omni arms ----------------------------------------------------------------------------


def omni_engine(args):
    from vllm_omni.entrypoints.async_omni import AsyncOmni

    common = dict(
        model=str(args.model),
        trust_remote_code=True,
        num_gpus=4,
        data_parallel_size=1,
        step_execution=False,
        max_num_seqs=1,
        stage_init_timeout=3600,
        init_timeout=3600,
    )
    if args.arm == "omni-stock":
        kw = dict(
            tensor_parallel_size=4,
            text_encoder_tp_size=4,
            vae_patch_parallel_size=1,
            enforce_eager=False,
        )
    elif args.arm == "omni-recipe":
        kw = dict(
            tensor_parallel_size=1,
            ulysses_degree=4,
            ring_degree=1,
            vae_patch_parallel_size=4,
            vae_parallel_mode="tile",
            vae_use_tiling=True,
            enforce_eager=False,
        )
    else:  # rlk
        kw = dict(
            tensor_parallel_size=4,
            text_encoder_tp_size=4,
            vae_patch_parallel_size=1,
            enforce_eager=True,
            worker_extension_cls=EXTENSION,
        )
    return AsyncOmni(**common, **kw), kw


async def omni_request(engine, args, prompt: str, rid: str, seed: int) -> tuple[float, dict]:
    import copy

    shape = SHAPES[args.shape]
    p = copy.deepcopy(engine.default_sampling_params_list)
    d = p[0]
    d.width, d.height, d.fps = shape["width"], shape["height"], 24
    d.num_inference_steps, d.seed = args.steps, seed
    d.extra_args = {
        "task": "t2va",
        "duration": shape["duration"],
        "aspect_ratio": shape["aspect_ratio"]
        or "16:9",  # width / height decide the canvas (as the G6 rollout)
        "flow_shift": 12.0,
        "audio_flow_shift": 3.0,
    }
    t0 = time.perf_counter()
    last = None
    async for out in engine.generate(prompt=prompt, request_id=rid, sampling_params_list=p):
        if out.finished:
            last = out
    dt = time.perf_counter() - t0
    if last is None:
        raise RuntimeError(f"{rid} finished without an output")
    return dt, output_shapes(last)


def output_shapes(out) -> dict:
    """Shapes of the tensors / arrays the finished output carries (frames are read from them)."""

    found: dict = {}

    def walk(x, name, depth=0):
        if depth > 4 or len(found) > 8:
            return
        shape = getattr(x, "shape", None)
        if shape is not None and len(shape) >= 2:
            found[name] = list(shape)
            return
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, f"{name}.{k}", depth + 1)
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x[:4]):
                walk(v, f"{name}[{i}]", depth + 1)
        elif hasattr(x, "__dict__"):
            for k, v in vars(x).items():
                if not k.startswith("_"):
                    walk(v, f"{name}.{k}", depth + 1)

    walk(out, "out")
    return found


async def run_omni(args, texts: list[str]) -> dict:
    engine, kw = omni_engine(args)
    report: dict = {"engine_kwargs": {k: v for k, v in kw.items() if k != "worker_extension_cls"}}
    try:
        if args.arm == "rlk":
            from tools.validation.models.h3_omni_rollout_report import _rpc

            report["install"] = await _rpc(
                engine,
                "rlk_h3_install",
                kwargs=dict(
                    transformer_dir=str(args.transformer),
                    strict_boundaries=False,
                    attention="fa4",
                    release_weights=True,
                ),
            )
        dt, shapes = await omni_request(engine, args, texts[0], "warmup", 1000)
        report["warmup_s"] = round(dt, 3)
        times = []
        for i, text in enumerate(texts[: args.repeats]):
            dt, shapes = await omni_request(engine, args, text, f"r{i}", 1101 + i)
            times.append(dt)
        report.update(summary(times))
        report["output_shapes"] = shapes
        if args.arm == "rlk":
            report["readback"] = await _rpc(engine, "rlk_h3_report")
    finally:
        engine.shutdown()
    return report


# --- SGLang arm ----------------------------------------------------------------------------------


def http(method: str, url: str, body: dict | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read() or b"{}")


def sglang_request(base: str, args, prompt: str, seed: int) -> tuple[float, dict]:
    shape = SHAPES[args.shape]
    body = {
        "model": args.sglang_model,
        "prompt": prompt,
        "seconds": shape["duration"],
        "task": "t2va",
        "conditions": [],
        "target": {
            "short_edge": shape["short_edge"],
            "aspect_ratio": shape["aspect_ratio"],
            "duration_seconds": shape["duration"],
        },
        "num_outputs_per_prompt": 1,
        "num_inference_steps": args.steps,
        "flow_shift": 12.0,
        "audio_flow_shift": 3.0,
        "seed": seed,
    }
    t0 = time.perf_counter()
    job = http("POST", f"{base}/v1/videos", body)
    jid = job["id"]
    while True:
        st = http("GET", f"{base}/v1/videos/{jid}")
        if st.get("status") in ("completed", "failed", "cancelled", "error"):
            break
        time.sleep(0.05)
    dt = time.perf_counter() - t0
    if st.get("status") != "completed":
        raise RuntimeError(f"SGLang job {jid}: {st}")
    return dt, {
        k: st.get(k) for k in ("size", "seconds", "num_frames", "width", "height") if k in st
    }


def run_sglang(args, texts: list[str]) -> dict:
    if SHAPES[args.shape]["aspect_ratio"] is None:
        raise SystemExit(
            "SGLang's T2VA aspect ratios do not include 3:2: run the sglang arm at --shape 768p"
        )
    port = args.sglang_port
    cmd = [
        "sglang", "serve", "--model-path", args.sglang_model, "--model-variant", "fl2va",
        "--num-gpus", "4", "--ulysses-degree", "4", "--encoder-parallel", "auto",
        *os.environ.get("SGLANG_SERVE_ARGS", "--performance-mode speed").split(),
        "--port", str(port),
    ]  # fmt: skip
    log = open(args.out / "sglang_server.log", "w")
    server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    report: dict = {"server_cmd": " ".join(cmd)}
    try:
        t0 = time.time()
        while True:
            if server.poll() is not None:
                raise RuntimeError(
                    f"sglang serve exited {server.returncode} (see sglang_server.log)"
                )
            try:
                urllib.request.urlopen(f"{base}/health", timeout=5)
                break
            except Exception:
                if time.time() - t0 > 3600:
                    raise RuntimeError("sglang serve not healthy after 1 h")
                time.sleep(10)
        dt, info = sglang_request(base, args, texts[0], 1000)
        report["warmup_s"] = round(dt, 3)
        times = []
        for i, text in enumerate(texts[: args.repeats]):
            dt, info = sglang_request(base, args, text, 1101 + i)
            times.append(dt)
        report.update(summary(times))
        report["job_fields"] = info
    finally:
        server.terminate()
        try:
            server.wait(timeout=120)
        except subprocess.TimeoutExpired:
            server.kill()
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("omni-stock", "omni-recipe", "rlk", "sglang"), required=True)
    ap.add_argument("--shape", choices=tuple(SHAPES), required=True)
    ap.add_argument("--model", type=Path, help="vLLM-Omni arms: the FL2VA pipeline directory")
    ap.add_argument(
        "--transformer", type=Path, help="rlk: the Diffusers-layout transformer directory"
    )
    ap.add_argument("--sglang-model", default="MiniMaxAI/MiniMax-H3")
    ap.add_argument("--sglang-port", type=int, default=30010)
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    texts = prompts(args.prompts)
    if args.arm == "rlk" and args.transformer is None:
        ap.error("--arm rlk needs --transformer")
    report = {
        "arm": args.arm,
        "shape": {"name": args.shape, **SHAPES[args.shape]},
        "steps": args.steps,
        "repeats": args.repeats,
        "python": sys.version.split()[0],
        "host_arch": platform.machine(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    try:
        import torch

        report["gpu"] = torch.cuda.get_device_name(0)
        report["torch"] = torch.__version__
    except Exception as e:  # SGLang's environment may import torch lazily
        report["gpu"] = repr(e)
    if args.arm == "sglang":
        report.update(run_sglang(args, texts))
    else:
        report.update(asyncio.run(run_omni(args, texts)))
    (args.out / "gen_bench.json").write_text(json.dumps(report, indent=1, default=str))
    print(
        json.dumps(
            {k: report.get(k) for k in ("arm", "shape", "median_s", "warmup_s")}, default=str
        )
    )


if __name__ == "__main__":
    main()
