"""Ray readiness and tree probe for one run of the task-23 heterogeneous-TP probe.

Prints one JSON object: the cluster's GPU count and, for every alive node, which RL-Kernel tree a
Ray worker process on that node imports (RLK_TREE_ID next to the package), whether that tree has the
round 1 fast path, and whether rl_engine._C loads. Run with RAY_ADDRESS set, from the driver step.

usage: python rr_probe.py EXPECTED_TREE_ID
"""

from __future__ import annotations

import json
import sys

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy


@ray.remote(num_cpus=0)
def _tree_report() -> dict:
    import hashlib
    import importlib
    import os
    import socket
    from pathlib import Path

    out: dict = {"host": hashlib.md5(socket.gethostname().split(".")[0].encode()).hexdigest()[:6]}
    try:
        import rl_engine

        root = Path(rl_engine.__file__).resolve().parents[1]
        tree_id = root / "RLK_TREE_ID"
        out["tree_id"] = tree_id.read_text().strip() if tree_id.exists() else None
        runtime = root / "rl_engine/backends/cuda/attention/strict_runtime.py"
        out["round1_fast_path"] = "def forward_packed_with_lse" in runtime.read_text()
        # The Ray base environment must not carry a canonical layout: only `verify run --env`
        # sets it, for the RL-Kernel arm's processes on both nodes.
        out["canonical_env"] = {
            k: os.environ.get(k)
            for k in ("RL_KERNEL_STRICT_CANONICAL_TP", "RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE")
        }
        out["pythonpath_first"] = (os.environ.get("PYTHONPATH", "").split(":") or [""])[0] == str(
            root
        )
    except Exception as exc:  # report, do not hide
        out["import_error"] = repr(exc)
    try:
        c_ext = importlib.import_module("rl_engine._C")
        out["c_ext"] = bool(c_ext)
    except Exception as exc:
        out["c_ext"] = repr(exc)
    return out


def main() -> int:
    expected = sys.argv[1]
    ray.init()
    gpus = ray.cluster_resources().get("GPU", 0)
    nodes = [n for n in ray.nodes() if n.get("Alive")]
    refs = [
        _tree_report.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=n["NodeID"], soft=False)
        ).remote()
        for n in nodes
    ]
    reports = ray.get(refs, timeout=300)
    ok = (
        gpus == 8
        and len(reports) == 2
        and all(r.get("tree_id") == expected and r.get("c_ext") is True for r in reports)
        and all(not any((r.get("canonical_env") or {}).values()) for r in reports)
    )
    print(json.dumps({"ok": ok, "gpus": gpus, "expected_tree_id": expected, "nodes": reports}))
    ray.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
