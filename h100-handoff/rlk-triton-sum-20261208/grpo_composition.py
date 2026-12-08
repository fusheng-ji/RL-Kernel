"""Does a group's GRPO advantage change bytes with the rest of the batch?

    PYTHONPATH=<tree> python grpo_composition.py --out <file.json>

For each first-group size g, the first group's advantages alone (batch of two groups of g) are
compared with the same group next to one other group of size o, so that the kernel's block
(next_pow2 of the largest group) runs from next_pow2(g) up to 1024, the kernel's limit. Rewards span
four decades, so that the order and the rounding of the additions show in the bytes.

--no-fusion launches the group kernel with enable_fp_fusion=False (for a tree whose launch does not
already pass it).
"""

import argparse
import json

import torch

from rl_engine.backends.shared.triton.loss.grpo_loss import TritonGRPOLossOp

FIRST = (3, 5, 8, 13, 24, 37, 64, 100, 250, 1000)
OTHER = (1, 3, 9, 17, 33, 65, 129, 257, 513, 1000)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-fusion", action="store_true", help="launch with enable_fp_fusion=False")
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    if args.no_fusion:
        import rl_engine.backends.shared.triton.loss.grpo_loss as m

        kernel = m._group_norm_kernel

        class NoFusion:
            def __getitem__(self, grid):
                return lambda *a, **kw: kernel[grid](*a, enable_fp_fusion=False, **kw)

        m._group_norm_kernel = NoFusion()
    op = TritonGRPOLossOp()
    res: dict = {
        "cases": 0,
        "differ": [],
        "triton": __import__("triton").__version__,
        "no_fusion": args.no_fusion,
    }
    for seed in range(args.seeds):
        g = torch.Generator().manual_seed(seed)
        for n in FIRST:
            first = torch.randn(n, generator=g) * torch.logspace(-2, 2, n)
            alone = op.group_advantages(
                torch.cat([first, torch.randn(n, generator=g)]).cuda(), samples_per_prompt=n
            )[:n]
            for o in OTHER:
                rewards = torch.cat([first, torch.randn(o, generator=g) * 10]).cuda()
                mixed = op.group_advantages(rewards, group_boundaries=[0, n, n + o])[:n]
                res["cases"] += 1
                if not torch.equal(mixed, alone):
                    res["differ"].append(
                        {
                            "seed": seed,
                            "group": n,
                            "other": o,
                            "max_abs": float((mixed - alone).abs().max()),
                        }
                    )
    res["n_differ"] = len(res["differ"])
    print(json.dumps({k: v for k, v in res.items() if k != "differ"}), res["differ"][:10])
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
