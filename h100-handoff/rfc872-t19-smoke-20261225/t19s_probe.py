"""Ray readiness for one run: 8 GPUs, and on both nodes the imports t19s_imports.py asks for.

Nodes are labelled by role (head = the node whose IP is HEAD_IP), never by host name.

usage: RAY_ADDRESS=... python t19s_probe.py EXPECTED_TREE_ID HEAD_IP
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

IMPORTS = Path(__file__).resolve().parent / "t19s_imports.py"


@ray.remote(num_cpus=0)
def _imports(script: str, tree_id: str) -> dict:
    # A fresh process with the Ray worker's environment, as AReaL starts its own workers.
    done = subprocess.run(
        [sys.executable, script, tree_id], capture_output=True, text=True, check=False
    )
    lines = done.stdout.strip().splitlines()
    try:
        return json.loads(lines[-1])
    except (IndexError, ValueError):
        return {"ok": False, "problems": ["no report"], "error": done.stderr[-500:]}


def main() -> int:
    tree_id, head_ip = sys.argv[1], sys.argv[2]
    ray.init()
    gpus = ray.cluster_resources().get("GPU", 0)
    nodes = [node for node in ray.nodes() if node.get("Alive")]
    refs = [
        _imports.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node["NodeID"], soft=False)
        ).remote(str(IMPORTS), tree_id)
        for node in nodes
    ]
    reports = ray.get(refs, timeout=300)
    for node, report in zip(nodes, reports):
        report["role"] = "head" if node.get("NodeManagerAddress") == head_ip else "worker"
    roles = sorted(report["role"] for report in reports)
    ok = gpus == 8 and roles == ["head", "worker"] and all(report["ok"] for report in reports)
    print(json.dumps({"ok": ok, "gpus": gpus, "nodes": reports}, sort_keys=True))
    ray.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
