"""T14b part A: one strict step 0 with a per-node trace, in this process's torch build.

Run from the worktree root with PYTHONPATH=<worktree>:
    python op_trace.py --root <IMG> --arm <dir>/arms/t2i_upscaled.R-R.r0 --pin on|off --out x.json

Loads the stack's strict transformer (``load_strict``) on one GPU and runs step 0 of the arm's
own start rows and prompt embeds, with ``StepTrace`` recording the digest of every node: the
stream before block 0, every block's output, and every node of blocks 0 and 1. ``--pin off``
turns the interim GEMM's TF32 pin off (``_bf16_tf32_mma_applies`` returns False), ``--pin on``
leaves it as the tree has it. Also records the PTX instruction mix of each interim GEMM
compilation. Compare two of these files with ``t14b_compare.py``.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--arm", required=True, help="arm path without suffix, e.g. .../t2i_upscaled.R-R.r0")
    p.add_argument("--pin", choices=("on", "off"), required=True)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()

    from safetensors.torch import load_file

    from rl_engine.backends.shared.triton.gemm import det_gemm
    from rl_engine.integrations.engines.rollout.vllm import h3_image_omni_worker as wk
    from rl_engine.models.minimax_h3_image import packed_layout as pl
    from rl_engine.models.minimax_h3_image import pdd_schedule as ps
    from rl_engine.models.minimax_h3_image import trajectory as tj
    from rl_engine.validation.models import h3_image_step as hs

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.pin == "off":
        det_gemm._bf16_tf32_mma_applies = lambda a, b: False
    ptx: dict[str, dict] = {}
    kernel = det_gemm._det_gemm_fp32_kernel

    class Observed:
        def __getitem__(self, grid):
            def launch(*a, **k):
                handle = kernel[grid](*a, **k)
                key = f"TF32_MMA={k.get('TF32_MMA')} PROMOTE={k.get('PROMOTE_INPUTS')}"
                if key not in ptx:
                    text = handle.asm["ptx"]
                    ptx[key] = {
                        "wgmma": sorted(set(re.findall(r"wgmma\.mma_async\S*", text))),
                        "tcgen05": sorted(set(re.findall(r"tcgen05\.mma\S*", text))),
                        "mma_sync": sorted(set(re.findall(r"mma\.sync\S*", text))),
                        "fma_rn_f32": len(re.findall(r"fma\.rn\.f32", text)),
                    }
                return handle

            return launch

    det_gemm._det_gemm_fp32_kernel = Observed()

    device = torch.device("cuda")
    record = json.loads(Path(args.arm + ".json").read_text())
    start = load_file(args.arm + ".start.safetensors")
    layout = pl.build_layout(
        start["text_token_tags"].cpu().long(),
        [(int(h), int(w)) for h, w in record["inputs"]["reference_grids"]],
        tuple(int(x) for x in record["inputs"]["target_grid"]),
    )
    strict, _ = wk.load_strict(str(args.root / "transformer_diffusers"), device)
    unique, indices = ps.row_timestep_plan(layout)[0]
    inputs = hs.StepInputs(
        start["start_rows"][None].float().to(device),
        start["prompt_embeds"][None].to(device),
        layout,
        unique,
        indices,
        0,
    )
    trace = hs.StepTrace(label="step0", detail_blocks=frozenset({0, 1}))
    t0 = time.perf_counter()
    with torch.no_grad():
        velocity = strict(inputs, trace=trace)
    torch.cuda.synchronize()
    out = {
        "arm": Path(args.arm).name,
        "pin": args.pin,
        "torch": torch.__version__,
        "triton": __import__("triton").__version__,
        "capability": list(torch.cuda.get_device_capability()),
        "gpu": torch.cuda.get_device_name(),
        "seconds": round(time.perf_counter() - t0, 1),
        "velocity": tj.tensor_digest(velocity),
        "recorded_step0_velocity": record["step_records"][0].get("velocity_sha256"),
        "order": trace.order,
        "digests": trace.digests,
        "bindings": trace.bindings,
        "interim_gemm_ptx": ptx,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, sort_keys=True, default=str) + "\n")
    print(args.out.name, "pin", args.pin, "velocity", out["velocity"], "nodes", len(trace.order))
    return 0


if __name__ == "__main__":
    sys.exit(main())
