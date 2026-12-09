"""T21: wall time of the 269-row image grid forward and old_log_prob, and where the host time goes.

One GPU, Grid(1, 1), from the tree under test (cwd and PYTHONPATH = the tree). Median and min wall
over 20 calls after 3 warm-up calls, then cProfile over --calls calls. Writes one text file.
"""

import argparse
import cProfile
import io
import pstats
import statistics
import time
from pathlib import Path

import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--capture", required=True, type=Path)
    ap.add_argument("--attention", default="fa4")
    ap.add_argument("--calls", type=int, default=10)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    from rl_engine.integrations.engines.rollout.vllm import h3_image_omni_worker as wk
    from rl_engine.validation.models import h3_image_lora_gate as gate
    from rl_engine.validation.models import h3_image_parallel as hp
    from tools.validation.models import h3_image_profile as ip

    device = torch.device("cuda", 0)
    strict, _heads = wk.load_strict(str(args.root / "transformer_diffusers"), device)
    spec = gate.TrainSpec(lora=True, lora_rank=64, lora_alpha=128, checkpoint_blocks=True)
    held = gate.shard_lora(gate.make_lora(spec, strict.num_layers, device=device), spec, 1, 0)
    inputs = ip._rl_inputs(args.capture, device)
    out = io.StringIO()

    def run(name, model, training):
        def call():
            with torch.no_grad():
                model(inputs, training=training)
            torch.cuda.synchronize()

        for _ in range(3):
            call()
        walls = []
        for _ in range(20):
            t0 = time.perf_counter()
            call()
            walls.append(time.perf_counter() - t0)
        out.write(
            f"\n=== {name}: wall median {statistics.median(walls) * 1e3:.1f} ms, "
            f"min {min(walls) * 1e3:.1f} ms; memo {model.adaln_memo.readback()}\n"
        )
        prof = cProfile.Profile()
        prof.enable()
        for _ in range(args.calls):
            call()
        prof.disable()
        for sort in ("tottime", "cumulative"):
            s = io.StringIO()
            pstats.Stats(prof, stream=s).strip_dirs().sort_stats(sort).print_stats(45)
            out.write(f"--- {name} by {sort} ({args.calls} calls)\n")
            out.write("\n".join(s.getvalue().splitlines()[4:]) + "\n")

    for gemm in ("ieee", "fast"):
        model = hp.ParallelImageTransformer(strict, hp.canonical_grid(args.attention, gemm))
        if gemm == "ieee":
            run("forward (no LoRA)", model, None)
            off = hp.ParallelImageTransformer(strict, hp.canonical_grid(args.attention, gemm))
            off.adaln_memo.tables = lambda inputs, temb: None
            run("forward (no LoRA), memo off", off, None)
        run(f"old_log_prob (LoRA {gemm})", model, hp.GridTraining(lora=held))
    args.out.write_text(out.getvalue())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
