# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Localise the single-vs-batched layout drift of the H3 step-0 forward.

The trajectory contract found that the ``provider`` and ``candidate`` arms differ between
the request alone and the request as row 1 of a batch of two from step 0, while
``candidate_strict`` is bitwise equal. This probe runs the step-0 forward of the contract
tool (same inputs, seed, sigma grids) and reports, per configuration:

* whether the row-1 velocity of each batched layout equals the single-layout velocity;
* the first captured module (boundary rows, refiner blocks, transformer blocks, in forward
  order) whose output differs, with rel-L2 and max-abs per module;
* on SM90: ``candidate_strict`` with one boundary row left native (``leave_one_native``)
  and with only one boundary row strict (``only_one_strict``);
* the CUDA kernel names of the single and batched forwards (``torch.profiler``) and the
  names that appear in only one layout.

Layouts: ``single``; ``batched`` (an unrelated request in row 0, exactly as the adapter);
``batched_dup`` (the request itself in row 0, separating batch size from row content).

    probe_layout.py <CKPT> <OUT.json>
"""

from __future__ import annotations

import json
import sys
import time

import torch
from diffusers import MiniMaxH3Transformer3DModel

from rl_engine.validation.models import h3_full_model as fm
from rl_engine.validation.models.h3_full_model import (
    STRICT_BOUNDARY_ROWS,
    FullModelTrace,
    full_model_execution,
)
from rl_engine.validation.trajectory.adapters.h3_live import H3LiveAdapter, h3_sigma_grids
from tools.validation.models.h3_full_model import packed_inputs

SEED, STEPS, SHIFTS = 420539, 30, {"video": 12.0, "audio": 3.0}
LAYOUTS = ("single", "batched", "batched_dup")


def main() -> None:
    ckpt, out_path = sys.argv[1], sys.argv[2]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = time.perf_counter()
    model = (
        MiniMaxH3Transformer3DModel.from_pretrained(
            f"{ckpt}/transformer",
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
        .to("cuda")
        .eval()
    )
    base = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in packed_inputs("cuda").items()}
    gen = torch.Generator().manual_seed(SEED)
    noise = {
        "video": torch.randn(base["hidden_states"].shape, generator=gen).cuda(),
        "audio": torch.randn(base["audio_hidden_states"].shape, generator=gen).cuda(),
    }
    grids = h3_sigma_grids(STEPS, SHIFTS)
    other = {  # the adapter's unrelated row-0 request
        k: torch.randn(v.shape, generator=torch.Generator().manual_seed(77 + i)).to(v.device)
        for i, (k, v) in enumerate(noise.items())
    }
    capability = torch.cuda.get_device_capability(0)
    ops = fm.h3_block.CandidateOps(device=torch.device("cuda"))

    enc = base["encoder_hidden_states"]
    indices = base["timestep_indices"].clone()
    indices[base["token_tags"] == 2] = 2
    sig_v, sig_a = grids["video"][0], grids["audio"][0]
    timestep = torch.tensor([0.0, 1.0 - sig_v, 1.0 - sig_a], device="cuda")
    v, a = noise["video"].bfloat16(), noise["audio"].bfloat16()
    layout_inputs = {
        "single": (v, a, enc, 0),
        "batched": (
            torch.cat([other["video"].bfloat16(), v]),
            torch.cat([other["audio"].bfloat16(), a]),
            torch.cat([enc * 0.5, enc]),
            1,
        ),
        "batched_dup": (torch.cat([v, v]), torch.cat([a, a]), torch.cat([enc, enc]), 1),
    }

    def forward(layout, *, candidate, strict=False, native=(), profile=False):
        hs, ahs, es, row = layout_inputs[layout]
        inputs = {
            **base,
            "hidden_states": hs,
            "audio_hidden_states": ahs,
            "encoder_hidden_states": es,
            "timestep": timestep,
            "timestep_indices": indices,
        }
        trace = FullModelTrace()
        trace.capture = True
        ctx = full_model_execution(
            model,
            candidate=candidate,
            trace=trace,
            ops=ops if candidate else None,
            strict_boundaries=strict,
            native_boundaries=native,
        )
        kernels = None
        with torch.no_grad(), ctx:
            if profile:
                acts = [torch.profiler.ProfilerActivity.CUDA]
                with torch.profiler.profile(activities=acts) as prof:
                    vv, va = model(**inputs)
                    torch.cuda.synchronize()
                kernels = sorted(
                    {e.key for e in prof.key_averages() if e.device_type.name == "CUDA"}
                )
            else:
                vv, va = model(**inputs)
        vel = (vv[row : row + 1].float().cpu(), va[row : row + 1].float().cpu())
        snaps = {n: trace.snapshots[n] for n in trace.forward_order if n in trace.snapshots}
        return vel, snaps, row, kernels

    def rel(x, y):
        return float((x - y).norm() / y.norm().clamp_min(1e-12))

    def row_of(t, row, single_shape):
        if t.shape == single_shape:
            return t
        if t.dim() and t.shape[0] == 2 and t.shape[1:] == single_shape[1:]:
            return t[row : row + 1]
        return None

    def compare(single, other_run):
        (sv, ss, _, _), (bv, bs, row, _) = single, other_run
        modules, first = [], None
        for name, ref in ss.items():
            got = bs.get(name)
            got = None if got is None else row_of(got, row, ref.shape)
            if got is None:
                modules.append({"name": name, "comparable": False})
                continue
            eq = torch.equal(ref, got)
            r, g = ref.float(), got.float()
            modules.append(
                {
                    "name": name,
                    "equal": eq,
                    "rel_l2": rel(g, r),
                    "max_abs": float((g - r).abs().max()),
                    "shape": list(ref.shape),
                }
            )
            if not eq and first is None:
                first = name
        return {
            "velocity_equal": {s: torch.equal(x, y) for s, x, y in zip(("video", "audio"), sv, bv)},
            "velocity_rel_l2": {s: rel(y, x) for s, x, y in zip(("video", "audio"), sv, bv)},
            "first_differing_module": first,
            "modules": modules,
        }

    configs: dict = {
        "provider": dict(candidate=False),
        "candidate": dict(candidate=True),
    }
    not_run = []
    if capability == (9, 0):
        rows = sorted(STRICT_BOUNDARY_ROWS)
        configs["candidate_strict"] = dict(candidate=True, strict=True)
        for r in rows:
            configs[f"leave_one_native:{r}"] = dict(candidate=True, strict=True, native=(r,))
            rest = tuple(x for x in rows if x != r)
            configs[f"only_one_strict:{r}"] = dict(candidate=True, strict=True, native=rest)
    else:
        not_run.append("strict configurations: strict boundary rows are SM90-only")

    result: dict = {
        "device": {"name": torch.cuda.get_device_name(0), "capability": list(capability)},
        "torch": torch.__version__,
        "load_seconds": time.perf_counter() - started,
        "configs": {},
        "not_run": not_run,
    }

    # sanity: the probe's step-0 forward is the contract adapter's step 0
    sanity = {}
    for name, execution in (("provider", "provider"), ("candidate", "candidate")):
        for layout in ("single", "batched"):
            ad = H3LiveAdapter(
                model,
                base,
                noise,
                model_identity={},
                sigma_grids=grids,
                layout=layout,
                execution=execution,
            )
            outs, _ = ad.step(0, ad.initial_state(), {}, {})
            mine = forward(layout, **configs[name])[0]
            sanity[f"{name}:{layout}"] = all(
                torch.equal(outs["velocity"][s].cpu(), m) for s, m in zip(("video", "audio"), mine)
            )
    result["adapter_equivalence"] = sanity
    print("adapter equivalence", sanity, flush=True)

    for name, kw in configs.items():
        entry: dict = {}
        try:
            runs = {layout: forward(layout, **kw) for layout in LAYOUTS}
            repeat = forward("single", **kw)
            entry["repeat_equal"] = all(
                torch.equal(x, y) for x, y in zip(runs["single"][0], repeat[0])
            )
            for layout in LAYOUTS[1:]:
                entry[layout] = compare(runs["single"], runs[layout])
            if name in ("provider", "candidate", "candidate_strict"):
                ks = forward("single", profile=True, **kw)[3]
                kb = forward("batched", profile=True, **kw)[3]
                entry["kernels"] = {
                    "single": ks,
                    "batched": kb,
                    "only_single": sorted(set(ks) - set(kb)),
                    "only_batched": sorted(set(kb) - set(ks)),
                }
        except Exception as exc:  # keep the other configurations; a failure is a result
            entry["error"] = f"{type(exc).__name__}: {exc}"
        result["configs"][name] = entry
        short = {
            k: (e["velocity_equal"], e["first_differing_module"])
            for k, e in entry.items()
            if isinstance(e, dict) and "velocity_equal" in e
        }
        print(name, entry.get("repeat_equal"), short, entry.get("error", ""), flush=True)
    result["seconds"] = time.perf_counter() - started
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=1)


if __name__ == "__main__":
    main()
