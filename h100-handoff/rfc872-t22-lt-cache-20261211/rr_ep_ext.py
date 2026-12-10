"""vLLM worker extension for the task-22 eager-step profile (loaded with ``worker_extension_cls``).

It wraps the model runner's ``execute_model`` and ``sample_tokens`` on each worker instance and
records one row per engine step:
- the batch: request count, scheduled tokens, and whether every request decodes one token;
- host time: wall time in ``execute_model`` and in ``sample_tokens``;
- GPU time: CUDA events from the start of ``execute_model`` to the end of ``sample_tokens`` on the
  current stream;
- the step period: the time between consecutive ``execute_model`` starts.

With ``cudagraph_mode=FULL_DECODE_ONLY`` and ``max_num_seqs`` <= the largest capture size, a
decode-only step replays a CUDA graph and every other step (anything with a prefill chunk) runs the
model eagerly.

On rank 0 it can also run one torch.profiler window and one cProfile window, each started at the
first mixed step at or after a given step index of a phase. It never changes what a step computes.

``t22_lt_probe`` reports, per rank, whether the strict GEMM's cached cuBLASLt op (#1070,
``RL_KERNEL_DET_GEMM_LT_CACHE=1``) is enabled in the worker and what it has done so far:
- plans cached, heuristic queries and cache hits (``det_gemm_cublaslt_cache_stats``);
- own handles and own workspaces per (device, stream) (``det_gemm_cublaslt_resources``).

Read right after engine init, these show whether vLLM's CUDA-graph capture went through the cached
op. Capture runs every decode batch size 1..128 on its own stream, so it adds a plan per size and
GEMM shape and a second workspace. A graph replay runs no host code, so it adds nothing.
"""

from __future__ import annotations

import cProfile
import gzip
import io
import json
import os
import pstats
import shutil
import time
from pathlib import Path
from typing import Any

import torch


class T22StepTimer:
    """Mixed into vLLM's GPU worker; every method is called through ``LLM.collective_rpc``."""

    def t22_install(self, out_dir: str) -> str:
        if getattr(self, "_t22", None) is not None:
            return "already installed"
        rank = int(getattr(self, "rank", 0))
        state: dict[str, Any] = {
            "rank": rank,
            "out": Path(out_dir),
            "phase": "init",
            "phase_index": 0,
            "rows": [],
            "events": [],
            # kind -> {"start_at": int, "steps": int, "started": int | None, "done": bool}
            "windows": {},
            "active": {},  # kind -> (profiler object, first step index, steps left)
            "open": None,  # row of the step between execute_model and sample_tokens
        }
        self._t22 = state
        runner = self.model_runner
        execute = runner.execute_model
        sample = runner.sample_tokens

        def execute_model(scheduler_output, *args, **kwargs):
            n_tok = int(scheduler_output.total_num_scheduled_tokens)
            if n_tok <= 0:
                return execute(scheduler_output, *args, **kwargs)
            per_req = scheduler_output.num_scheduled_tokens
            n_req = len(per_req)
            decode_only = n_tok == n_req
            index = state["phase_index"]
            state["phase_index"] += 1
            self._t22_maybe_start(index, decode_only)
            start_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            t0 = time.perf_counter()
            out = execute(scheduler_output, *args, **kwargs)
            t1 = time.perf_counter()
            row = {
                "phase": state["phase"],
                "i": index,
                "n_req": n_req,
                "n_tok": n_tok,
                "max_req_tok": int(max(per_req.values())) if per_req else 0,
                "decode_only": decode_only,
                "t0": t0,
                "exec_ms": (t1 - t0) * 1e3,
                "sample_ms": None,
                "profiled": sorted(state["active"]),
            }
            state["rows"].append(row)
            state["events"].append([start_event, None])
            if out is None:  # sampling happens in sample_tokens()
                state["open"] = len(state["rows"]) - 1
            else:
                self._t22_close(len(state["rows"]) - 1, 0.0)
            return out

        def sample_tokens(*args, **kwargs):
            k = state["open"]
            t0 = time.perf_counter()
            out = sample(*args, **kwargs)
            if k is not None:
                state["open"] = None
                self._t22_close(k, (time.perf_counter() - t0) * 1e3)
            return out

        runner.execute_model = execute_model
        runner.sample_tokens = sample_tokens
        return f"installed on rank {rank}"

    # -- internals ---------------------------------------------------------------------------------
    def _t22_close(self, k: int, sample_ms: float) -> None:
        state = self._t22
        end_event = torch.cuda.Event(enable_timing=True)
        end_event.record()
        state["events"][k][1] = end_event
        state["rows"][k]["sample_ms"] = sample_ms
        for kind in list(state["active"]):
            prof, first, left = state["active"][kind]
            left -= 1
            if left <= 0:
                self._t22_stop(kind, prof, first)
            else:
                state["active"][kind] = (prof, first, left)

    def _t22_maybe_start(self, index: int, decode_only: bool) -> None:
        state = self._t22
        if state["rank"] != 0:
            return
        for kind, window in state["windows"].items():
            if window["done"] or kind in state["active"]:
                continue
            if index < window["start_at"] or decode_only:
                continue
            if state["active"]:  # one profiler at a time
                continue
            if kind == "torch":
                prof = torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ],
                    record_shapes=False,
                    with_stack=False,
                )
                prof.__enter__()
            else:
                prof = cProfile.Profile()
                prof.enable()
            window["started"] = index
            state["active"][kind] = (prof, index, int(window["steps"]))

    def _t22_stop(self, kind: str, prof: Any, first: int) -> None:
        state = self._t22
        del state["active"][kind]
        state["windows"][kind]["done"] = True
        out = state["out"] / state["phase"]
        out.mkdir(parents=True, exist_ok=True)
        meta = {
            "phase": state["phase"],
            "kind": kind,
            "first_step": first,
            "steps": state["windows"][kind]["steps"],
        }
        if kind == "torch":
            torch.cuda.synchronize()
            prof.__exit__(None, None, None)
            averages = prof.key_averages()
            rows = []
            for e in averages:
                rows.append(
                    {
                        "name": e.key,
                        "count": e.count,
                        "self_cpu_us": e.self_cpu_time_total,
                        "cpu_total_us": e.cpu_time_total,
                        "self_device_us": getattr(
                            e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)
                        ),
                        "device_total_us": getattr(
                            e, "device_time_total", getattr(e, "cuda_time_total", 0)
                        ),
                    }
                )
            (out / "torch-ops.json").write_text(
                json.dumps({"meta": meta, "ops": rows}), encoding="utf-8"
            )
            for key in ("self_cpu_time_total", "cpu_time_total", "self_cuda_time_total"):
                try:
                    table = averages.table(sort_by=key, row_limit=80, max_name_column_width=90)
                except Exception as exc:  # sort keys differ between torch versions
                    table = f"unavailable: {exc!r}"
                (out / f"torch-top-{key}.txt").write_text(table, encoding="utf-8")
            trace = out / "torch-trace.json"
            prof.export_chrome_trace(str(trace))
            with open(trace, "rb") as src, gzip.open(str(trace) + ".gz", "wb") as dst:
                shutil.copyfileobj(src, dst)
            trace.unlink()
        else:
            prof.disable()
            prof.dump_stats(str(out / "cprofile.prof"))
            for key in ("tottime", "cumulative"):
                buffer = io.StringIO()
                pstats.Stats(prof, stream=buffer).sort_stats(key).print_stats(120)
                (out / f"cprofile-{key}.txt").write_text(buffer.getvalue(), encoding="utf-8")
        (out / f"{kind}-meta.json").write_text(json.dumps(meta), encoding="utf-8")

    # -- RPCs from the driver ----------------------------------------------------------------------
    def t22_lt_probe(self, tag: str) -> dict:
        rank = int(getattr(self, "rank", 0))
        out: dict[str, Any] = {"rank": rank, "tag": tag}
        try:
            from rl_engine import _C
            from rl_engine.backends.cuda.gemm import det_gemm
        except Exception as exc:  # native arm without the extension on the path
            out["error"] = repr(exc)
            return out
        out["backend"] = det_gemm.det_gemm_backend()
        enabled = getattr(det_gemm, "det_gemm_lt_cache_enabled", None)
        out["lt_cache_enabled"] = bool(enabled()) if callable(enabled) else None
        stats = getattr(_C, "det_gemm_cublaslt_cache_stats", None)
        res = getattr(_C, "det_gemm_cublaslt_resources", None)
        if callable(stats):
            plans, heuristic, hits = (int(x) for x in stats())
            out["plans"], out["heuristic_calls"], out["hits"] = plans, heuristic, hits
        if callable(res):
            handles, free, workspaces = (int(x) for x in res())
            out["handles"], out["free_handles"], out["workspaces"] = handles, free, workspaces
        return out

    def t22_phase(self, name: str, windows: dict | None = None) -> str:
        state = self._t22
        state["phase"] = name
        state["phase_index"] = 0
        state["windows"] = {
            kind: {
                "start_at": int(w["start_at"]),
                "steps": int(w["steps"]),
                "started": None,
                "done": False,
            }
            for kind, w in (windows or {}).items()
        }
        return f"rank {state['rank']} phase {name}"

    def t22_dump(self, name: str) -> dict:
        state = self._t22
        torch.cuda.synchronize()
        rows = state["rows"]
        for row, (start_event, end_event) in zip(rows, state["events"]):
            row["gpu_ms"] = start_event.elapsed_time(end_event) if end_event is not None else None
        out = state["out"]
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"steps-{name}-rank{state['rank']}.jsonl"
        with open(path, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        windows = {k: {kk: vv for kk, vv in w.items()} for k, w in state["windows"].items()}
        n = len(rows)
        state["rows"], state["events"] = [], []
        return {"rank": state["rank"], "rows": n, "windows": windows, "pid": os.getpid()}
