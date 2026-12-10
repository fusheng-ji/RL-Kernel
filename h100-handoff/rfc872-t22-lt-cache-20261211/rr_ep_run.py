"""One arm of the task-22 LT_CACHE run: the eager-step profile plus a bits phase and cache probes.

An offline vLLM engine, set up like AReaL's rollout server. This is the eager-profile runner of
``rfc872-t22-eager-profile-20261210`` (attempt 2) with three additions:
- a ``bits`` phase: 192 requests with a per-request sampling seed. Each request's generated
  tokens and the sampled tokens' logprobs go to ``bits.json``, so arms can be compared bit for bit;
- ``t22_lt_probe`` after engine init, after warm-up, after the timed phases and at the end: whether
  the cached cuBLASLt op is enabled in each worker, and its plan/heuristic/hit and handle/workspace
  counts;
- arm L (strict + ``RL_KERNEL_DET_GEMM_LT_CACHE=1``) is selected with ``--extra-env`` by
  ``rr_lt.sh``; this file does not special-case it.

The engine uses the server arguments AReaL passed in rounds 1-3: Qwen3-8B, TP4, mp executor,
bf16, seed 1, max_model_len 32768, block 16, no prefix caching, max_num_seqs 128,
gpu_memory_utilization 0.9, max LoRA rank 16 / 8 LoRAs (LoRA itself off),
``--optimization-level 0`` and FULL_DECODE_ONLY CUDA graphs at sizes 1..128.

``max_num_batched_tokens`` is set to 8192, the value the round-3 server logged. AReaL passes none,
and vLLM's API server defaults to 8192 on 80 GB GPUs, but the offline ``LLM`` class defaults to
16384 there. 16384 tokens x 4096 x bf16 = 128 MiB exceeds the strict all-reduce's 64 MiB staging
buffer, so the strict arm cannot start without it.

It runs under the arm environment that ``launch.arm_environment``
(rl_engine.integrations.orchestrators.areal) builds for AReaL: the same function, from the same
tree.

Workloads use synthetic prompts. Prompt and output lengths come from a fixed seed, and output
lengths are forced (``min_tokens == max_tokens``, ``ignore_eos``), so both arms do exactly the
same work.
- ``sync``: 128 requests at once (32 prompts x 4 samples). All are admitted in the first steps, so
  almost every step is a CUDA-graph decode step.
- ``async``: 384 requests at once with max_num_seqs 128. A waiting request is admitted whenever one
  finishes, so admissions make mixed prefill + decode steps, which run eagerly. This is the
  "Running: 128, Waiting: N" pattern of the AReaL async runs.
- ``prof``: the async workload again, with a torch.profiler window and then a cProfile window on
  rank 0, each over 24 steps starting at a mixed step. Its timings are not used.

usage: python rr_ep_run.py --arm {native,strict} --model DIR --out DIR
                           [--repeat N] [--tp 4] [--scale 1.0] [--no-prof] [--no-bits]
                           [--extra-env KEY=VALUE[,KEY=VALUE]]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHILD = "RR_EP_CHILD"
# Rounds 1-3: "Chunked prefill is enabled with max_num_batched_tokens=8192" (API-server default).
MAX_NUM_BATCHED_TOKENS = 8192


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=("native", "strict"), required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tp", type=int, default=4)
    p.add_argument(
        "--repeat", type=int, default=2, help="timed repeats of each workload in this engine"
    )
    p.add_argument("--scale", type=float, default=1.0, help="dry runs only: scales output lengths")
    p.add_argument("--no-prof", action="store_true")
    p.add_argument("--no-bits", action="store_true")
    p.add_argument(
        "--extra-env", default="", help="KEY=VALUE[,KEY=VALUE]: added after the arm environment"
    )
    return p.parse_args()


def arm_env(args: argparse.Namespace, out: Path) -> dict[str, str]:
    """Environment of the AReaL arm, from the tree on PYTHONPATH, after AReaL's scrubbing."""
    from rl_engine.integrations.orchestrators.areal import launch

    vocab, _ = launch.read_vocabulary(args.model)
    spec = launch.ExperimentSpec(
        model=args.model,
        mode=launch.MODE_SYNC,
        vllm_execution=launch.VLLM_GRAPH,
        real_vocab_size=vocab,
        padded_vocab_size=vocab,
    )
    arm = "rlkernel" if args.arm == "strict" else "native"
    env = launch.scrubbed_environment(os.environ)
    env.update(
        launch.arm_environment(
            spec, arm, readback_dir=out / "readback", stats_path=out / "unused-stats.jsonl"
        )
    )
    for item in filter(None, args.extra_env.split(",")):
        key, _, value = item.partition("=")
        env[key] = value
    server = json.loads(env.pop(launch.VLLM_SERVER_ARGS_ENV, "{}"))
    env["RR_EP_SERVER_ARGS"] = json.dumps(server)
    env["RR_EP_ARM_ENV"] = json.dumps(
        sorted(k for k in env if k.startswith(("RL_KERNEL_", "VLLM_", "CUBLAS", "VIME_")))
    )
    return env


def workload(kind: str, scale: float, seed: int) -> list[tuple[list[int], int]]:
    """(prompt token ids, output length) per request; the same for every arm."""
    rng = random.Random(seed)
    n = {"warm": 32, "sync": 128, "async": 384, "prof": 384, "bits": 192}[kind]
    max_new = max(32, int(1024 * scale))
    reqs = []
    for _ in range(n):
        prompt_len = rng.randint(80, 220)
        prompt = [rng.randint(1000, 150000) for _ in range(prompt_len)]
        if kind == "warm":
            out_len = rng.randint(16, 64)
        elif (
            kind == "sync"
        ):  # AReaL rounds 1-3: ~1000 of 1024 tokens per sequence, most at the limit
            out_len = max_new if rng.random() < 0.85 else rng.randint(max_new // 5, max_new)
        elif kind == "bits":  # more requests than max_num_seqs: mixed (eager) and graph steps
            out_len = rng.randint(max(8, max_new // 32), max(16, max_new // 4))
        else:  # spread lengths: requests finish one by one, so admissions are spread over the run
            out_len = rng.randint(max_new // 8, max_new)
        reqs.append((prompt, out_len))
    return reqs


def sampled_logprobs(completion) -> list[float]:
    """The sampled token's logprob at every position (``logprobs=0`` returns only that one)."""
    values = []
    for token, entry in zip(completion.token_ids, completion.logprobs or []):
        values.append(float(entry[token].logprob))
    return values


def bits_record(outs) -> dict:
    """Per-request tokens and logprobs (float.hex, exact) and a digest over all of them."""
    reqs = []
    h = hashlib.sha256()
    for i, o in enumerate(outs):
        c = o.outputs[0]
        tokens = [int(t) for t in c.token_ids]
        lps = [x.hex() for x in sampled_logprobs(c)]
        reqs.append({"i": i, "tokens": tokens, "logprobs": lps})
        h.update(json.dumps([i, tokens, lps]).encode())
    return {
        "requests": reqs,
        "digest": h.hexdigest(),
        "tokens": sum(len(r["tokens"]) for r in reqs),
    }


def child(args: argparse.Namespace, out: Path) -> int:
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    server = json.loads(os.environ["RR_EP_SERVER_ARGS"])
    kwargs = dict(
        model=args.model,
        tokenizer=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        seed=1,
        max_model_len=32768,
        disable_sliding_window=True,
        distributed_executor_backend="mp",
        tensor_parallel_size=args.tp,
        block_size=16,
        enable_prefix_caching=False,
        max_num_seqs=128,
        max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
        gpu_memory_utilization=0.9,
        max_lora_rank=16,
        max_loras=8,
        worker_extension_cls="rr_ep_ext.T22StepTimer",
    )
    if "optimization_level" in server:
        kwargs["optimization_level"] = server["optimization_level"]
    if "compilation_config" in server:
        kwargs["compilation_config"] = json.loads(server["compilation_config"])
    meta: dict = {
        "arm": args.arm,
        "tp": args.tp,
        "scale": args.scale,
        "server_args": server,
        "arm_env_keys": json.loads(os.environ["RR_EP_ARM_ENV"]),
        "env": {
            k: os.environ[k]
            for k in json.loads(os.environ["RR_EP_ARM_ENV"])
            if k not in ("RL_KERNEL_READBACK_DIR", "RL_KERNEL_AREAL_STATS_JSONL")
        },
    }
    t0 = time.perf_counter()
    llm = LLM(**kwargs)
    meta["init_s"] = time.perf_counter() - t0
    import torch
    import vllm

    meta["versions"] = {"vllm": vllm.__version__, "torch": torch.__version__}
    sched = llm.llm_engine.vllm_config.scheduler_config
    meta["scheduler"] = {
        "max_num_batched_tokens": sched.max_num_batched_tokens,
        "max_num_seqs": sched.max_num_seqs,
        "async_scheduling": sched.async_scheduling,
        "chunked_prefill": sched.enable_chunked_prefill,
    }
    print("scheduler", json.dumps(meta["scheduler"]), flush=True)
    if sched.max_num_batched_tokens != MAX_NUM_BATCHED_TOKENS:
        print("scheduler differs from rounds 1-3", flush=True)
        return 1
    print("install", llm.collective_rpc("t22_install", args=(str(out / "steps"),)), flush=True)
    meta["lt_probe"] = {}

    def probe(tag: str) -> None:
        meta["lt_probe"][tag] = llm.collective_rpc("t22_lt_probe", args=(tag,))
        print("lt_probe", tag, json.dumps(meta["lt_probe"][tag]), flush=True)

    probe("init")  # after engine init, which includes vLLM's CUDA-graph capture

    def run(kind: str, label: str, windows: dict | None = None) -> dict:
        seed = {"warm": 3, "bits": 11}.get(kind, 7)
        reqs = workload(kind, args.scale, seed=seed)
        llm.collective_rpc("t22_phase", args=(label, windows or {}))
        prompts = [TokensPrompt(prompt_token_ids=p) for p, _ in reqs]
        params = [
            SamplingParams(
                temperature=1.0,
                top_p=1.0,
                max_tokens=n,
                min_tokens=n,
                ignore_eos=True,
                logprobs=0,
                # bits only: a per-request seed makes sampling independent of batch composition
                seed=1000 + i if kind == "bits" else None,
            )
            for i, (_, n) in enumerate(reqs)
        ]
        t = time.perf_counter()
        outs = llm.generate(prompts, params, use_tqdm=False)
        wall = time.perf_counter() - t
        gen = sum(len(o.outputs[0].token_ids) for o in outs)
        dumps = llm.collective_rpc("t22_dump", args=(label,))
        rec = {
            "label": label,
            "kind": kind,
            "requests": len(reqs),
            "generated_tokens": gen,
            "expected_tokens": sum(n for _, n in reqs),
            "wall_s": wall,
            "prompt_tokens": sum(len(p) for p, _ in reqs),
            "dump": dumps,
        }
        if kind == "bits":
            bits = bits_record(outs)
            (out / "bits.json").write_text(json.dumps(bits), encoding="utf-8")
            rec["bits_digest"] = bits["digest"]
            rec["bits_logprob_tokens"] = sum(len(r["logprobs"]) for r in bits["requests"])
        print(json.dumps({k: v for k, v in rec.items() if k != "dump"}), flush=True)
        return rec

    phases = [run("warm", "warm-0"), run("warm", "warm-1")]
    probe("warm")
    for r in range(args.repeat):
        phases.append(run("sync", f"sync-{r}"))
        phases.append(run("async", f"async-{r}"))
    probe("timed")
    if not args.no_bits:
        phases.append(run("bits", "bits"))
    if not args.no_prof:
        start = max(16, int(150 * args.scale))
        phases.append(run("prof", "prof-torch", {"torch": {"start_at": start, "steps": 24}}))
        phases.append(run("prof", "prof-cprofile", {"cprofile": {"start_at": start, "steps": 24}}))
    probe("end")
    meta["phases"] = phases
    meta["total_s"] = time.perf_counter() - t0
    (out / "arm.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    bad = [p["label"] for p in phases if p["generated_tokens"] != p["expected_tokens"]]
    if bad:
        print("token count differs from the forced lengths in", bad, flush=True)
        return 1
    return 0


def main() -> int:
    args = parse()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if os.environ.get(CHILD) == "1":
        return child(args, out)
    env = arm_env(args, out)
    env[CHILD] = "1"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [os.environ.get("PYTHONPATH", ""), str(HERE)]))
    return subprocess.call([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], env=env)


if __name__ == "__main__":
    sys.exit(main())
