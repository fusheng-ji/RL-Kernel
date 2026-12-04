"""Run an H3 validation tool and dump the absolute digests of what it computes, per rank.

PR A's gate is byte equality against #889's head, which the tools' reports (grid vs canonical
within one build) do not show. This wrapper records, for every run the tool makes:

* ``h3_parallel_full_model``: video, audio, the input gradients, every block snapshot and every
  weight-shard gradient digest (``_run``);
* ``h3_grid_train_step``: per optimizer step the losses, the norm, and the gradient and parameter
  digests (``_schedule``).

Usage (from the eval tree): python digest_wrap.py <tool name> <out json prefix> <tool args...>
"""

import hashlib
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.getcwd(), "tools", "validation", "models"))


def _digest(t):
    if isinstance(t, torch.Tensor):
        t = t.detach().contiguous().cpu()
        h = hashlib.sha256()
        h.update(f"{t.dtype}{tuple(t.shape)}".encode())
        h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
        return h.hexdigest()
    if isinstance(t, dict):
        return {k: _digest(v) for k, v in t.items()}
    if isinstance(t, (list, tuple)):
        return [_digest(v) for v in t]
    return t


def main():
    tool, prefix, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
    mod = __import__(tool)
    runs = []
    if tool == "h3_parallel_full_model":
        orig = mod._run

        def wrapped(*a, **k):
            out = orig(*a, **k)
            runs.append(
                {
                    "video": _digest(out["video"]),
                    "audio": _digest(out["audio"]),
                    "input_grads": _digest(out["input_grads"]),
                    "snapshots": _digest(out["snapshots"]),
                    "leaf_digests": _digest(out["leaf_digests"]),
                }
            )
            return out

        mod._run = wrapped
    elif tool == "h3_grid_train_step":
        orig = mod._schedule

        def wrapped(*a, **k):
            steps = orig(*a, **k)
            runs.append(
                [
                    {
                        "losses": s["losses"],
                        "norm": s["norm"],
                        "grads": s["grads"],
                        "digests": s["digests"],
                    }
                    for s in steps
                ]
            )
            return steps

        mod._schedule = wrapped
    else:
        raise SystemExit(f"unknown tool {tool}")
    sys.argv = [tool + ".py", *rest]
    try:
        mod.main()
    finally:
        rank = os.environ.get("SLURM_PROCID", os.environ.get("RANK", "0"))
        with open(f"{prefix}-rank{rank}.json", "w") as f:
            json.dump(runs, f)


if __name__ == "__main__":
    main()
