#!/usr/bin/env python3
"""First N samples of a Miles rollout_data file (args: src dst N)."""
import sys

import torch

src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
data = torch.load(src, weights_only=False)
data["samples"] = data["samples"][:n]
torch.save(data, dst)
print(f"{len(data['samples'])} samples -> {dst}")
