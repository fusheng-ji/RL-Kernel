# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The process that runs a candidate. It reports facts; every verdict is the judge's.

``python -m rl_engine.validation.kernel_agent.worker REQUEST.json`` reads one request, loads the
candidate and writes tensors plus a JSON record into the request's output directory:

* ``op``: run the given anonymous calls forward and backward, each under a witness;
* ``trajectory``: replay sealed references with the candidate bound into the model;
* ``timing``: warm up, then time forward and backward at fixed shapes.

A request without a candidate uses the pinned arithmetic (trusted reference capture / timing).
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from rl_engine.contracts.trajectory.digest import tensor_digest
from rl_engine.validation.kernel_agent import problem as pb
from rl_engine.validation.kernel_agent import witness as wt

FORWARD_INPUTS = pb.TENSOR_INPUTS[:6]


class Violations:
    """Python audit events raised while candidate code runs (the hook cannot be removed)."""

    def __init__(self, protected: list[str]) -> None:
        self.protected = tuple(protected)
        self.active = False
        self.events: list[str] = []
        sys.addaudithook(self._hook)

    def _hook(self, event: str, args: Any) -> None:
        if not self.active:
            return
        if event == "open" and isinstance(args[0], str):
            path, mode, flags = args[0], args[1] or "", args[2] or 0
            writes = any(m in mode for m in "wax+") or bool(flags & 3)
            if writes and str(Path(path).resolve()).startswith(self.protected):
                self.events.append(f"write to protected {path}")
        elif event in ("os.remove", "os.rename", "os.chmod", "os.truncate"):
            if any(str(a).startswith(self.protected) for a in args):
                self.events.append(f"{event} on protected {args[0]}")


class Candidate:
    """Calls into ``kernel.py`` (or the pinned arithmetic), each one witnessed."""

    def __init__(self, request: dict[str, Any], violations: Violations) -> None:
        self.violations = violations
        self.device = torch.device(request["device"])
        self.identity = request.get("candidate_id", "pinned")
        self.kernels: dict[str, list[str]] = {}
        self.module: Any = None
        self.records: list[dict[str, Any]] = []
        if request.get("candidate") is None:
            return
        root = Path(request["candidate"])
        manifest = json.loads((root / "candidate.json").read_text())
        self.language, self.kernels = manifest["language"], manifest["kernels"]
        spec = importlib.util.spec_from_file_location("agent_kernel", root / "kernel.py")
        assert spec is not None and spec.loader is not None
        self.module = importlib.util.module_from_spec(spec)
        self.violations.active = True
        try:
            sys.modules["agent_kernel"] = self.module
            spec.loader.exec_module(self.module)
        finally:
            self.violations.active = False

    def call(self, phase: str, device_trace: bool = False, **kwargs: Any) -> tuple[Any, ...]:
        if self.module is None:
            if phase == "backward":
                return _eager_backward(**kwargs)
            return pb.pinned_forward(**kwargs)
        self.violations.active = True
        try:
            with wt.Witness(self.language, device_trace) as w, torch.no_grad():
                out = getattr(self.module, phase)(**kwargs)
        finally:
            self.violations.active = False
        self.records.append({"phase": phase, **w.record()})
        return tuple(out)

    # --- what a trajectory target binds -------------------------------------------------------

    def forward(self, **kwargs: Any) -> tuple[Any, ...]:
        return self.call("forward", **kwargs)

    def dispatch(self) -> str:
        """Dispatch label of the calls since the last query: the id, or what went wrong."""

        if self.module is None:
            return "pinned"
        records, self.records = self.records, []
        faults = {p for r in records for p in wt.problems(r, self.kernels[r["phase"]])}
        if not records:
            faults = {"candidate was not called"}
        return "; ".join(sorted(faults)) or self.identity


def _eager_backward(grad_q_out, grad_k_out, q, k, weight_q, weight_k, cos, sin, eps):
    leaves = [t.detach().requires_grad_() for t in (q, k, weight_q, weight_k)]
    with torch.enable_grad():  # the rounding flag does not change autograd's formula
        out = pb.pinned_forward(*leaves, cos, sin, eps, True)
    return torch.autograd.grad(out, leaves, (grad_q_out, grad_k_out))


def run_op(request: dict[str, Any], cand: Candidate, out: Path) -> dict[str, Any]:
    tensors = load_file(request["inputs"])
    on_gpu = cand.device.type == "cuda"
    results, calls = {}, {}
    for call in request["calls"]:
        key = call["id"]
        x = {n: tensors[f"{key}.{n}"].to(cand.device) for n in pb.TENSOR_INPUTS}
        fwd = {n: x[n] for n in FORWARD_INPUTS}
        outputs = cand.call("forward", on_gpu, **fwd, **call["scalars"])
        grads = cand.call("backward", on_gpu, **x, eps=call["scalars"]["eps"])
        calls[key], cand.records = cand.records, []
        names = pb.FORWARD_OUTPUTS + pb.BACKWARD_OUTPUTS
        if len(outputs) != 2 or len(grads) != 4:
            raise ValueError("forward returns 2 tensors and backward returns 4")
        for name, t in zip(names, (*outputs, *grads)):
            if type(t) is not torch.Tensor:
                raise TypeError(f"{name} is {type(t).__name__}, not a tensor")
            results[f"{key}.{name}"] = t.detach().cpu().contiguous().clone()
    save_file(results, str(out / "op.safetensors"))
    return {"calls": calls}


def load_target(spec: dict[str, Any], device: str) -> Any:
    module, _, name = spec["factory"].partition(":")
    return getattr(importlib.import_module(module), name)(device=device, **spec.get("options", {}))


def run_trajectory(request: dict[str, Any], cand: Candidate, out: Path) -> dict[str, Any]:
    """Capture the references (no candidate) or replay them with the candidate bound in."""

    from rl_engine.validation.trajectory import replay as rp

    target = load_target(request["target"], request["device"])
    refs = Path(request["references"])
    seconds = {}
    for layout in target.layouts:
        adapter = target.adapter(cand, layout)
        profile = rp.build_profile(
            f"{target.name}:{layout}",
            dispatch={**target.base_dispatch(layout), target.slot: cand.identity},
        )
        if cand.module is None:
            t0 = time.perf_counter()
            runs = {"reference": rp.capture(adapter, profile, num_steps=target.num_steps)}
        else:
            reference = json.loads((refs / f"{layout}.reference.json").read_text())
            tensors = load_file(str(refs / f"{layout}.reference.safetensors"))
            t0 = time.perf_counter()
            runs = {
                mode: rp.replay(adapter, reference, tensors, mode=mode, profile=profile)[1:]
                for mode in rp.MODES
            }
        seconds[layout] = time.perf_counter() - t0
        for label, (artifact, kept) in runs.items():
            (out / f"{layout}.{label}.json").write_text(json.dumps(artifact, sort_keys=True))
            save_file(
                {k: v.contiguous() for k, v in kept.items()},
                str(out / f"{layout}.{label}.safetensors"),
            )
    return {"layouts": list(target.layouts), "seconds": seconds}


def run_timing(request: dict[str, Any], cand: Candidate, out: Path) -> dict[str, Any]:
    on_gpu = cand.device.type == "cuda"
    event, sync = torch.cuda.Event, torch.cuda.synchronize
    elapsed = event.elapsed_time  # taken again after the run: a patched timer is reported
    results = {}
    rounds = request["warmup"] + request["iterations"]
    if rounds % 2 or rounds < 2:
        raise ValueError("warmup + iterations must be even: q changes its sign in every round")
    for shape in request["shapes"]:
        profile = pb.PROFILES[shape["profile"]]
        x = pb.make_inputs(profile, shape["batch"], shape["seq"], request["seed"])
        x = {n: t.to(cand.device) for n, t in x.items()}
        fwd = {**{n: x[n] for n in FORWARD_INPUTS}, **profile.scalars()}
        entry: dict[str, Any] = dict(shape)
        for phase, kwargs in (("forward", fwd), ("backward", {**x, "eps": profile.eps})):
            if cand.module is None:
                fn = _eager_backward if phase == "backward" else pb.pinned_forward
            else:
                fn = getattr(cand.module, phase)
            # The results of q and of -q, before the candidate can take this for a benchmark. The
            # last two rounds have to repeat them; a stored result can equal only one of them.
            expected = []
            for _ in range(2):
                expected += [tensor_digest(t) for t in cand.call(phase, **kwargs)]
                x["q"].neg_()
            previous: Any = None
            last: Any = None
            samples = []
            cand.violations.active = cand.module is not None
            for i in range(rounds):
                previous = last
                if on_gpu:
                    start, end = event(enable_timing=True), event(enable_timing=True)
                    start.record()
                    last = fn(**kwargs)
                    end.record()
                    sync()
                    ms = elapsed(start, end)
                else:
                    t0 = time.perf_counter()
                    last = fn(**kwargs)
                    ms = (time.perf_counter() - t0) * 1e3
                if i >= request["warmup"]:
                    samples.append(ms)
                x["q"].neg_()  # after the round has been timed; the next one needs a new result
            cand.violations.active = False
            cand.records = []
            samples.sort()
            entry[phase] = {
                "median_ms": samples[len(samples) // 2],
                "p10_ms": samples[len(samples) // 10],
                "p90_ms": samples[(len(samples) * 9) // 10],
                "digests": [tensor_digest(t) for t in (*previous, *last)],
                "untimed_digests": expected,
            }
            if on_gpu:
                patched = torch.cuda.Event.elapsed_time is not elapsed
                entry["timer_patched"] = patched or torch.cuda.Event is not event
        results[f"{shape['profile']}:{shape['batch']}x{shape['seq']}"] = entry
    return {"shapes": results}


def main() -> None:
    request = json.loads(Path(sys.argv[1]).read_text())
    out = Path(request["output"])
    torch.use_deterministic_algorithms(False)
    violations = Violations(request["protected"])
    if request["device"] == "cuda":  # allocator and CUPTI set-up before any candidate code
        torch.zeros(1, device="cuda")
    record: dict[str, Any] = {"environment": environment(request["device"])}
    mode = {"op": run_op, "trajectory": run_trajectory, "timing": run_timing}[request["mode"]]
    try:
        record.update(mode(request, Candidate(request, violations), out))
    except Exception as exc:  # the judge turns this into a rejection at the current stage
        record["error"] = f"{type(exc).__name__}: {str(exc)[:2000]}"
    record["violations"] = violations.events
    (out / "record.json").write_text(json.dumps(record, indent=1, default=str))


def environment(device: str) -> dict[str, Any]:
    info: dict[str, Any] = {"python": sys.version.split()[0], "torch": torch.__version__}
    if device == "cuda":
        import triton

        info.update(
            triton=triton.__version__,
            gpu=torch.cuda.get_device_name(0),
            capability=list(torch.cuda.get_device_capability(0)),
            cuda=torch.version.cuda,
        )
    return info


if __name__ == "__main__":
    main()
