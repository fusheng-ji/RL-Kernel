"""Ray readiness and tree probe for one run of the task-22 A/B.

Prints one JSON object: the cluster's GPU count and, for every alive node, which RL-Kernel tree a
Ray worker process on that node imports (RLK_TREE_ID next to the package), whether that tree has the
round 1 fast path, and whether rl_engine._C loads (round 3: whether the tree has the #907 review fix
and whether this node's vLLM parameter classes pass its registration check). Run with RAY_ADDRESS
set, from the driver step.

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
        collectives = root / "rl_engine/distributed/algorithms/collectives.py"
        out["task22_python"] = "TWO_SHOT_MIN_BYTES_ENV" in collectives.read_text()
        out["two_shot_env"] = os.environ.get("RL_KERNEL_DET_ALL_REDUCE_TWO_SHOT_MIN_BYTES")
        eager = root / "rl_engine/utils/eager_dispatch.py"
        out["review_fix"] = "def register_dispatch_transparent_type" in eager.read_text()
        out["pythonpath_first"] = (os.environ.get("PYTHONPATH", "").split(":") or [""])[0] == str(
            root
        )
    except Exception as exc:  # report, do not hide
        out["import_error"] = repr(exc)
    try:
        c_ext = importlib.import_module("rl_engine._C")
        out["c_ext"] = True
        out["task22_c_ext"] = hasattr(c_ext, "deterministic_collective_two_shot_min_bytes")
    except Exception as exc:
        out["c_ext"] = repr(exc)
    if out.get("review_fix"):
        # Round 3: the check the vLLM integration runs before letting vLLM's weights take the
        # eager fast path, against this node's vLLM.
        try:
            from vllm.model_executor.parameter import BasevLLMParameter

            from rl_engine.utils.eager_dispatch import register_dispatch_transparent_type

            out["vllm_params_transparent"] = register_dispatch_transparent_type(BasevLLMParameter)
        except Exception as exc:
            out["vllm_params_transparent"] = repr(exc)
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
    )
    print(json.dumps({"ok": ok, "gpus": gpus, "expected_tree_id": expected, "nodes": reports}))
    ray.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
