#!/usr/bin/env python3
"""Compare two policy_loss_debug dumps field by field: bit mismatches, value stats, NaNs.
args: dumpA dumpB [out.json]"""
import glob
import json
import os
import sys

import torch

A, B = sys.argv[1:3]
fa = {os.path.basename(f): f for f in glob.glob(A + "/policy_loss_debug/*.pt")}
fb = {os.path.basename(f): f for f in glob.glob(B + "/policy_loss_debug/*.pt")}
common = sorted(set(fa) & set(fb))
out = {"files_a": len(fa), "files_b": len(fb), "common": len(common), "fields": {}}
for n in common:
    x = torch.load(fa[n], weights_only=False, map_location="cpu")
    y = torch.load(fb[n], weights_only=False, map_location="cpu")
    for s, t in zip(x["samples"], y["samples"], strict=True):
        mask = s["local_loss_mask"].bool().flatten()
        for k in ("old_log_probs", "train_log_probs", "rollout_log_probs", "advantages"):
            if s.get(k) is None or t.get(k) is None:
                continue
            a, b = s[k].flatten()[mask].float(), t[k].flatten()[mask].float()
            d = out["fields"].setdefault(
                k, dict(tokens=0, bit=0, value=0, nan_a=0, nan_b=0, sum_abs=0.0, max_abs=0.0)
            )
            d["tokens"] += a.numel()
            d["bit"] += int((a.view(torch.int32) != b.view(torch.int32)).sum())
            d["value"] += int((a != b).sum())
            d["nan_a"] += int(a.isnan().sum())
            d["nan_b"] += int(b.isnan().sum())
            diff = (a - b).abs().nan_to_num(0)
            d["sum_abs"] += float(diff.sum())
            d["max_abs"] = max(d["max_abs"], float(diff.max()) if diff.numel() else 0.0)
for d in out["fields"].values():
    d["mean_abs"] = d["sum_abs"] / max(d["tokens"], 1)
text = json.dumps(out, indent=1)
print(text)
if len(sys.argv) > 3:
    open(sys.argv[3], "w").write(text + "\n")
