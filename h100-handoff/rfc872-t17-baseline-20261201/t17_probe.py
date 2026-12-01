"""Ray readiness and tree probe for one t17 run (adapted from the joint re-run's rr_probe.py).

Prints one JSON object: the cluster's GPU count and, per alive node, the RL-Kernel tree a Ray worker
imports (RLK_TREE_ID), whether _C loads, and whether the tree is first on PYTHONPATH. Nodes are
labelled by role (head = the node whose IP is HEAD_IP), never by host name.

usage: RAY_ADDRESS=... python t17_probe.py EXPECTED_TREE_ID HEAD_IP
"""

from __future__ import annotations

import json
import sys

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy


@ray.remote(num_cpus=0)
def _tree_report() -> dict:
    import importlib
    import os
    from pathlib import Path

    out: dict = {}
    try:
        import rl_engine

        root = Path(rl_engine.__file__).resolve().parents[1]
        tree_id = root / "RLK_TREE_ID"
        out["tree_id"] = tree_id.read_text().strip() if tree_id.exists() else None
        out["outcome_package"] = (
            root / "rl_engine/integrations/orchestrators/areal/experiments/outcome"
        ).is_dir()
        first = (os.environ.get("PYTHONPATH", "").split(":") or [""])[0]
        out["pythonpath_first"] = first == str(root)
    except Exception as exc:  # report, do not hide
        out["import_error"] = repr(exc)
    try:
        importlib.import_module("rl_engine._C")
        out["c_ext"] = True
    except Exception as exc:
        out["c_ext"] = repr(exc)
    return out


def main() -> int:
    expected, head_ip = sys.argv[1], sys.argv[2]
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
    for node, report in zip(nodes, reports):
        report["role"] = "head" if node.get("NodeManagerAddress") == head_ip else "worker"
    ok = (
        gpus == 8
        and len(reports) == 2
        and sorted(r["role"] for r in reports) == ["head", "worker"]
        and all(
            r.get("tree_id") == expected and r.get("c_ext") is True and r.get("outcome_package")
            for r in reports
        )
    )
    print(json.dumps({"ok": ok, "gpus": gpus, "expected_tree_id": expected, "nodes": reports}))
    ray.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
