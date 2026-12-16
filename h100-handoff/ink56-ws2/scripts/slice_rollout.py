#!/usr/bin/env python3
"""Slice a Miles rollout_data file. usage: slice_rollout.py src dst N [--mixed]

Without --mixed: the first N samples. With --mixed: the first N / 8 prompt groups whose
8 rewards are not all equal (a uniform group has zero GRPO advantage, hence zero gradient),
renumbered as groups 0, 1, ... and samples 0 .. N-1.
"""
import sys

import torch

src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
mixed = "--mixed" in sys.argv[4:]
data = torch.load(src, weights_only=False)
samples = data["samples"]
if mixed:
    groups: dict = {}
    for sample in samples:
        groups.setdefault(sample["group_index"], []).append(sample)
    chosen = [g for _, g in sorted(groups.items()) if len({s["reward"] for s in g}) > 1][: n // 8]
    if len(chosen) * 8 != n:
        raise SystemExit(f"only {len(chosen)} mixed-reward groups of 8")
    picked = []
    for new_group, group in enumerate(chosen):
        for sample in group:
            sample = dict(sample, group_index=new_group, index=len(picked))
            picked.append(sample)
    print("source groups", [g[0]["group_index"] for g in chosen])
    data["samples"] = picked
else:
    data["samples"] = samples[:n]
torch.save(data, dst)
print(f"{len(data['samples'])} samples -> {dst}; rewards {[s['reward'] for s in data['samples']]}")
